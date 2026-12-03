from functools import partial

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ValidationError

from trainstation.arguments.base import BaseArgs
from trainstation.modeling_utils.activations import (
    CELU,
    ELU,
    GELU,
    GLU,
    SELU,
    Activation,
    Hardshrink,
    Hardsigmoid,
    Hardswish,
    Hardtanh,
    Identity,
    LeakyReLU,
    LogSigmoid,
    Mish,
    PReLU,
    ReLU,
    ReLU6,
    ReLUSquared,
    RReLU,
    Sigmoid,
    SiLU,
    Softplus,
    Softshrink,
    Softsign,
    Tanh,
    Tanhshrink,
    clip_gradients,
)


def _skip_test_if_device_unavailable(device: torch.device) -> None:
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("cuda is not available")


class _Block(BaseArgs):
    activation: Activation.Config


@pytest.mark.parametrize(
    "config,expected",
    [
        (Identity.Config(), lambda x: x),
        (GELU.Config(), F.gelu),
        (GELU.Config(approximate="tanh"), lambda x: F.gelu(x, approximate="tanh")),
        (Mish.Config(), F.mish),
        (ReLU.Config(), F.relu),
        (ReLUSquared.Config(), lambda x: F.relu(x) ** 2),
        (Sigmoid.Config(), torch.sigmoid),
        (SiLU.Config(), F.silu),
        (Softplus.Config(), F.softplus),
        (Tanh.Config(), torch.tanh),
        (CELU.Config(alpha=0.5), lambda x: F.celu(x, alpha=0.5)),
        (ELU.Config(alpha=0.5), lambda x: F.elu(x, alpha=0.5)),
        (Hardshrink.Config(lambd=0.3), lambda x: F.hardshrink(x, lambd=0.3)),
        (Hardsigmoid.Config(), F.hardsigmoid),
        (Hardswish.Config(), F.hardswish),
        (Hardtanh.Config(min_val=-2, max_val=0.5), lambda x: F.hardtanh(x, min_val=-2, max_val=0.5)),
        (LeakyReLU.Config(negative_slope=0.2), lambda x: F.leaky_relu(x, negative_slope=0.2)),
        (LogSigmoid.Config(), F.logsigmoid),
        (ReLU6.Config(), F.relu6),
        (SELU.Config(), F.selu),
        (Softplus.Config(beta=2, threshold=10), lambda x: F.softplus(x, beta=2, threshold=10)),
        (Softshrink.Config(lambd=0.3), lambda x: F.softshrink(x, lambd=0.3)),
        (Softsign.Config(), F.softsign),
        (Tanhshrink.Config(), F.tanhshrink),
    ],
)
def test_activation(config: Activation.Config, expected) -> None:
    x = torch.randn(4, 8) * 3
    assert torch.allclose(config()(x), expected(x))


def test_prelu() -> None:
    prelu = PReLU.Config(num_parameters=8)()
    x = torch.randn(4, 8)

    # PyTorch's initialization of the learned slopes by default
    assert torch.equal(prelu.weight, torch.full((8,), 0.25))
    assert torch.allclose(prelu(x), F.prelu(x, prelu.weight))
    assert [name for name, _ in prelu.named_parameters()] == ["weight"]

    prelu = PReLU.Config(weight_initializer=partial(nn.init.constant_, val=0.1))()
    assert torch.equal(prelu.weight, torch.full((1,), 0.1))

    # meta-device initialization re-runs the initializer
    with torch.device("meta"):
        prelu = PReLU.Config(num_parameters=8)()

    prelu = prelu.to_empty(device="cpu")
    prelu.reset_parameters()
    assert torch.equal(prelu.weight, torch.full((8,), 0.25))


def test_rrelu() -> None:
    rrelu = RReLU.Config(lower=0.1, upper=0.3)()
    x = torch.randn(4, 8)

    # the negative slope is random in training and the mean of [lower, upper] in eval
    rrelu.eval()
    assert torch.allclose(rrelu(x), F.leaky_relu(x, negative_slope=0.2))

    rrelu.train()
    y = rrelu(x)
    slope = y[x < 0] / x[x < 0]
    assert ((slope >= 0.1 - 1e-6) & (slope <= 0.3 + 1e-6)).all()


def test_hardtanh_rejects_invalid_range() -> None:
    with pytest.raises(ValidationError):
        Hardtanh.Config(min_val=1, max_val=-1)


@pytest.mark.parametrize("device", [torch.device("cpu"), torch.device("cuda")])
def test_sigmoid_glu(device: torch.device) -> None:
    _skip_test_if_device_unavailable(device)

    glu = GLU.Config(activation=Sigmoid.Config())()

    x = torch.randn(10, 10, device=device)

    # the GLU takes the gate and up projections interleaved (gate at even, up at odd positions) while PyTorch's GLU
    # takes them concatenated (up first)
    assert torch.equal(glu(x), F.glu(torch.cat([x[..., 1::2], x[..., ::2]], dim=-1)))


def test_glu_with_separate_up_and_gate() -> None:
    glu = GLU.Config(activation=SiLU.Config())()
    u, g = torch.randn(2, 4, 3)

    assert torch.allclose(glu(x=None, u=u, g=g), u * F.silu(g))


def test_activation_config_picked_by_type() -> None:
    # SwiGLU: a GLU with SiLU on the gate
    block = _Block(activation={"type": "GLU", "activation": {"type": "SiLU"}})

    assert type(block.activation) is GLU.Config
    assert type(block.activation.activation) is SiLU.Config
    assert isinstance(block.activation(), GLU)
    assert _Block(**block.model_dump()) == block

    assert type(_Block(activation={"type": "GELU", "approximate": "tanh"}).activation()) is GELU


@pytest.mark.parametrize(
    "activation,match",
    [
        ({}, "`type` is needed"),
        ({"type": "Swish"}, "unexpected type"),
        ({"type": "GLU", "activation": {"type": "GLU", "activation": {"type": "SiLU"}}}, "can't be a GLU"),
    ],
)
def test_activation_config_rejects_invalid(activation: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _Block(activation=activation)


def test_clip_gradients() -> None:
    x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)

    y = clip_gradients(x, gradient_clipping=1)
    (y * torch.tensor([5.0, -5.0, 0.5])).sum().backward()

    assert torch.equal(y, x)
    assert torch.equal(x.grad, torch.tensor([1.0, -1.0, 0.5]))


def test_activations_have_no_parameters() -> None:
    for config in [GELU.Config(), GLU.Config(activation=SiLU.Config()), ReLUSquared.Config(), RReLU.Config()]:
        module = config()
        assert isinstance(module, nn.Module) and list(module.parameters()) == []
