import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import Shard

from trainstation.accelerator import Accelerator
from trainstation.distributed import _get_sharding_function
from trainstation.packages import is_triton_available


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


def _run_two_workers(module: str, env: dict[str, str]) -> None:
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
        module,
    ]
    result = subprocess.run(
        command, cwd=REPO_ROOT, env={**os.environ, **env}, capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("tie_lm_head", [True, False])
@pytest.mark.parametrize("zero_stage", [0, 3])
def test_gradients_match_a_single_process_with_unequal_tokens_per_rank(zero_stage: int, tie_lm_head: bool) -> None:
    # hide GPUs so every worker runs the CPU (gloo) path
    _run_two_workers(
        "tests.distributed.worker",
        {"CUDA_VISIBLE_DEVICES": "", "ZERO_STAGE": str(zero_stage), "TIE_LM_HEAD": str(int(tie_lm_head))},
    )


@pytest.mark.parametrize("tie_lm_head", [True, False])
@pytest.mark.parametrize("zero_stage", [0, 3])
def test_evaluation_leaves_the_parameters_sharded(zero_stage: int, tie_lm_head: bool) -> None:
    _run_two_workers(
        "tests.distributed.eval_worker",
        {"CUDA_VISIBLE_DEVICES": "", "ZERO_STAGE": str(zero_stage), "TIE_LM_HEAD": str(int(tie_lm_head))},
    )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not is_triton_available(), reason="ScatterMoE with NCCL needs 2 GPUs and triton"
)
# TODO run on ROCm once ProcessGroupManager creates an RCCL backend
@pytest.mark.skipif(torch.version.hip is not None, reason="ProcessGroupManager has no GPU backend on ROCm")
@pytest.mark.parametrize("zero_stage", [0, 3])
def test_scattermoe_gradients_match_a_single_process_on_two_gpus(zero_stage: int) -> None:
    _run_two_workers("tests.distributed.scattermoe_worker", {"ZERO_STAGE": str(zero_stage)})
