import os
import socket
import subprocess
import sys

import pytest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
        "tests.dtensor.worker",
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "ZERO_STAGE": str(zero_stage), "MLP_TYPE": mlp_type}
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stdout + result.stderr
