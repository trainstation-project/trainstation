import os
import socket
import subprocess
import sys

import pytest

from trainstation import parallel
from trainstation.parallel import ProcessGroupManager, is_tracking_rank, run_rank_n


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


DUMMY_SETTERS = [
    ("set_dummy_tensor_parallel_rank", "get_tensor_parallel_rank"),
    ("set_dummy_tensor_parallel_world_size", "get_tensor_parallel_world_size"),
    ("set_dummy_tensor_parallel_first_rank", "get_tensor_parallel_first_rank"),
    ("set_dummy_pipeline_parallel_rank", "get_pipeline_parallel_rank"),
    ("set_dummy_pipeline_parallel_world_size", "get_pipeline_parallel_world_size"),
    ("set_dummy_data_parallel_rank", "get_data_parallel_rank"),
    ("set_dummy_data_parallel_world_size", "get_data_parallel_world_size"),
]


@pytest.mark.parametrize("setter, getter", DUMMY_SETTERS, ids=[setter for setter, _ in DUMMY_SETTERS])
def test_dummy_setter_overrides_and_restores(setter: str, getter: str) -> None:
    with getattr(ProcessGroupManager, setter)(3):
        assert getattr(ProcessGroupManager, getter)() == 3

        with getattr(ProcessGroupManager, setter)(5):
            assert getattr(ProcessGroupManager, getter)() == 5

        assert getattr(ProcessGroupManager, getter)() == 3


def test_not_initialized_by_default() -> None:
    assert not ProcessGroupManager.is_initialized()
    assert not ProcessGroupManager.is_tensor_parallel_enabled()


def test_run_rank_n_without_distributed_runs_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "_GLOBAL_RANK", None)
    assert run_rank_n(lambda x: x + 1, rank=3)(1) == 2


@pytest.mark.parametrize("global_rank, expected", [(0, None), (2, "ran"), (3, None)])
def test_run_rank_n_only_runs_on_target_rank(monkeypatch: pytest.MonkeyPatch, global_rank: int, expected) -> None:
    monkeypatch.setattr(parallel, "_GLOBAL_RANK", global_rank)
    calls = []

    def func() -> str:
        calls.append(global_rank)
        return "ran"

    assert run_rank_n(func, rank=2)() == expected
    assert calls == ([global_rank] if expected else [])


@pytest.mark.parametrize(
    "tp_rank, dp_rank, pp_rank, expected",
    [
        (0, 0, 1, True),
        (1, 0, 1, False),
        (0, 1, 1, False),
        (0, 0, 0, False),
    ],
)
def test_is_tracking_rank(tp_rank: int, dp_rank: int, pp_rank: int, expected: bool) -> None:
    with (
        ProcessGroupManager.set_dummy_tensor_parallel_rank(tp_rank),
        ProcessGroupManager.set_dummy_data_parallel_rank(dp_rank),
        ProcessGroupManager.set_dummy_pipeline_parallel_rank(pp_rank),
        ProcessGroupManager.set_dummy_pipeline_parallel_world_size(2),
    ):
        assert is_tracking_rank() == expected


@pytest.mark.parametrize(
    "worker_args",
    [
        [],
        ["--tensor-parallel-world-size", "2"],
        ["--pipeline-parallel-world-size", "2"],
        ["--tensor-parallel-world-size", "2", "--pipeline-parallel-world-size", "2"],
        ["--data-parallel-replication-world-size", "2", "--data-parallel-sharding-world-size", "2"],
        ["--zero-stage", "0", "--tensor-parallel-world-size", "2"],
    ],
    ids=["dp4", "tp2-dp2", "pp2-dp2", "tp2-pp2", "ddp2-fsdp2", "zero0-tp2-dp2"],
)
def test_process_group_manager_on_cpu(worker_args: list[str]) -> None:
    # bind rendezvous to loopback explicitly: --standalone resolves the machine's hostname, which hangs on
    # hosts (e.g. macOS laptops) whose hostname doesn't resolve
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
        "4",
        "-m",
        "tests.parallel.worker",
        *worker_args,
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
