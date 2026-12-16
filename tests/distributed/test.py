import os
import socket
import subprocess
import sys

import pytest
import torch
import torch._inductor.config
import torch.nn as nn
from torch.distributed.tensor import Shard

from trainstation.accelerator import Accelerator
from trainstation.distributed import (
    _enable_communication_bucketing_and_overlap,
    _get_sharding_function,
    _schedule_overlap_bucketing,
)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.parametrize(
    "shape,world_size,expected_dim",
    [
        ((8, 4), 2, 0),  # dim 0 is larger than the world size
        ((5,), 8, 0),  # 1D parameters are always sharded on dim 0
        ((2, 16), 4, 1),  # dim 0 is too small, dim 1 is divisible
        ((2, 3), 4, 0),  # no dim is suitable, falls back to dim 0
    ],
)
def test_sharding_function(shape: tuple[int, ...], world_size: int, expected_dim: int) -> None:
    sharding_function = _get_sharding_function(world_size)
    assert sharding_function(nn.Parameter(torch.empty(shape))) == Shard(expected_dim)


def test_torch_compile_backend() -> None:
    expected = "neuron" if Accelerator.get_accelerator() == Accelerator.trainium else "inductor"
    assert Accelerator.get_torch_compile_backend() == expected


@pytest.mark.parametrize("bucket_cap_mb", [None, 25.0])
def test_communication_bucketing_and_overlap(monkeypatch: pytest.MonkeyPatch, bucket_cap_mb: float | None) -> None:
    config = torch._inductor.config
    distributed_config = config.aten_distributed_optimizations

    # restored after the test (inductor's config is global)
    for module, name in [
        (distributed_config, "pre_bucketing_fsdp_collectives_bucket_cap_mb"),
        (distributed_config, "collective_bucketing"),
        (distributed_config, "insert_overlap_deps"),
        (config, "allow_buffer_reuse"),
        (config, "reorder_for_peak_memory"),
        (config, "reorder_for_compute_comm_overlap"),
        (config, "post_grad_custom_post_pass"),
    ]:
        monkeypatch.setattr(module, name, getattr(module, name))

    _enable_communication_bucketing_and_overlap(bucket_cap_mb)

    # None lets inductor pick the bucket size
    assert distributed_config.pre_bucketing_fsdp_collectives_bucket_cap_mb == bucket_cap_mb
    assert distributed_config.collective_bucketing
    # the ordering dependencies cost memory, inductor keeps the scheduled order without them
    assert not distributed_config.insert_overlap_deps

    # the overlap scheduling pass replaces inductor's reordering
    assert not config.allow_buffer_reuse and not config.reorder_for_peak_memory
    assert not config.reorder_for_compute_comm_overlap
    assert config.post_grad_custom_post_pass is _schedule_overlap_bucketing


@pytest.mark.parametrize("tie_lm_head", [True, False])
@pytest.mark.parametrize("zero_stage", [0, 3])
def test_gradients_match_a_single_process_with_unequal_tokens_per_rank(zero_stage: int, tie_lm_head: bool) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(port),
        "--nproc_per_node",
        "2",
        "-m",
        "tests.distributed.worker",
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "ZERO_STAGE": str(zero_stage),
        "TIE_LM_HEAD": str(int(tie_lm_head)),
    }
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mlp_type", ["MLP", "MoE"])
@pytest.mark.parametrize("zero_stage", [0, 3])
def test_dtensor_training_matches_a_single_process(zero_stage: int, mlp_type: str) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(port),
        "--nproc_per_node",
        "2",
        "-m",
        "tests.distributed.dtensor_worker",
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "ZERO_STAGE": str(zero_stage), "MLP_TYPE": mlp_type}
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stdout + result.stderr
