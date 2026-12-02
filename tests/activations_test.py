import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.modeling_utils.activations import clip_gradients, get_activation_function, get_base_activation
from trainstation.modeling_utils.activations.glu import GLUActivation


def _skip_test_if_device_unavailable(device: torch.device) -> None:
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("cuda is not available")


@pytest.mark.parametrize("device", [torch.device("cpu"), torch.device("cuda")])
def test_sigmoid_glu(device: torch.device) -> None:
    _skip_test_if_device_unavailable(device)

    base_sigmoid = get_base_activation("sigmoid")
    sigmoid_glu = GLUActivation(base_sigmoid)

    x = torch.randn(10, 10, device=device)
    sigmoid_glu_output = sigmoid_glu(x)

    # the GLU takes the gate and up projections interleaved (gate at even, up at odd positions) while PyTorch's GLU
    # takes them concatenated (up first)
    pytorch_glu_output = F.glu(torch.cat([x[..., 1::2], x[..., ::2]], dim=-1))

    assert torch.equal(sigmoid_glu_output, pytorch_glu_output)
    assert torch.equal(get_activation_function("glu")(x), pytorch_glu_output)


@pytest.mark.parametrize("name,base_activation", [("swiglu", nn.SiLU), ("geglu", nn.GELU), ("tanh_glu", nn.Tanh)])
def test_glu_names(name: str, base_activation: type[nn.Module]) -> None:
    activation = get_activation_function(name)

    assert isinstance(activation, GLUActivation)
    # `_glu` is removed as a suffix, not as a set of characters (`rstrip` turned `tanh_glu` into `tanh` by chance but
    # `relu_glu` into `re`)
    assert type(activation.base_activation) is base_activation

    u, g = torch.randn(2, 4, 3)
    assert torch.allclose(activation(x=None, u=u, g=g), u * base_activation()(g))


def test_clip_gradients() -> None:
    x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)

    y = clip_gradients(x, gradient_clipping=1)
    (y * torch.tensor([5.0, -5.0, 0.5])).sum().backward()

    assert torch.equal(y, x)
    assert torch.equal(x.grad, torch.tensor([1.0, -1.0, 0.5]))
