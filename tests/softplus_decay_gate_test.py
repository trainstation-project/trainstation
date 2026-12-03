import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.softplus_decay_gate import SoftplusDecayGate


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_decay_gate_initialization() -> None:
    config = SoftplusDecayGate.Config(output_size=1000, A_init_min=1, A_init_max=4, dt_init_min=0.01, dt_init_max=0.1)
    gate = config()

    A = gate.A_log.exp()
    assert ((A >= 1) & (A <= 4)).all()

    # dt_bias is the inverse softplus of dt, sampled log-uniformly in [dt_init_min, dt_init_max]
    dt = F.softplus(gate.dt_bias)
    assert ((dt >= 0.01 - 1e-6) & (dt <= 0.1 + 1e-6)).all()

    # dt is floored at dt_init_floor
    gate = SoftplusDecayGate.Config(output_size=100, dt_init_min=1e-6, dt_init_max=1e-5, dt_init_floor=1e-3)()
    assert torch.allclose(F.softplus(gate.dt_bias), torch.full((100,), 1e-3))


@pytest.mark.parametrize("final_exponential", [False, True])
def test_decay_gate_forward(final_exponential: bool) -> None:
    gate = SoftplusDecayGate.Config(output_size=4)()
    x = torch.randn(2, 3, 4)

    output, dt = gate(x, final_exponential=final_exponential)

    expected_dt = F.softplus(x + gate.dt_bias)
    expected = -gate.A_log.exp() * expected_dt
    if final_exponential:
        expected = expected.exp()

    assert torch.allclose(dt, expected_dt)
    assert torch.allclose(output, expected)

    # dt is clamped to [dt_min, dt_max]
    _, dt = gate(x, final_exponential=final_exponential, dt_min=0.5, dt_max=0.6)
    assert torch.allclose(dt, expected_dt.clamp(0.5, 0.6))


def test_decay_gate_projection() -> None:
    gate = SoftplusDecayGate.Config(
        output_size=4, projection=ParameterizedLinear.Config(in_features=8, out_features=4)
    )()
    x = torch.randn(2, 3, 8)

    assert isinstance(gate.proj, ParameterizedLinear)
    assert torch.allclose(gate.get_dt(x), F.softplus(gate.proj(x) + gate.dt_bias))

    with pytest.raises(ValidationError, match="output_size"):
        SoftplusDecayGate.Config(output_size=4, projection=ParameterizedLinear.Config(in_features=8, out_features=5))


def test_decay_gate_requires_output_size() -> None:
    with pytest.raises(ValidationError, match="output_size"):
        SoftplusDecayGate.Config(A_init_min=1, A_init_max=2)


@pytest.mark.parametrize(
    "kwargs", [{"A_init_min": -1}, {"A_init_min": 2, "A_init_max": 1}, {"dt_init_min": 0}, {"dt_init_max": 1e-4}]
)
def test_decay_gate_rejects_invalid_ranges(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        SoftplusDecayGate.Config(output_size=4, **kwargs)


def test_decay_gate_efficient_initialization() -> None:
    config = SoftplusDecayGate.Config(output_size=8, A_init_min=math.e, A_init_max=math.e)

    with torch.device("meta"):
        gate = config()

    gate = gate.to_empty(device="cpu")
    gate.reset_parameters()

    assert torch.allclose(gate.A_log, torch.ones(8))
    assert torch.isfinite(gate.dt_bias).all()


def test_decay_gate_efficient_initialization_with_fsdp() -> None:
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
        "tests.softplus_decay_gate_worker",
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
