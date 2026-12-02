from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.modeling_utils.linear import ParameterizedLinear


def test_linear_initializers() -> None:
    linear = ParameterizedLinear(
        ParameterizedLinear.Config(
            in_features=64,
            out_features=256,
            weight_initializer=partial(nn.init.normal_, std=0.02),
            bias_initializer=nn.init.zeros_,
        )
    )

    assert torch.equal(linear.bias, torch.zeros(256))
    assert abs(linear.weight.std().item() - 0.02) < 0.002

    # the default initializers are PyTorch's initialization of nn.Linear
    torch.manual_seed(0)
    default = nn.Linear(64, 256)
    torch.manual_seed(0)
    linear = ParameterizedLinear(ParameterizedLinear.Config(in_features=64, out_features=256))

    assert torch.equal(linear.weight, default.weight)
    assert torch.equal(linear.bias, default.bias)

    # the bias initializer is unused without a bias
    linear = ParameterizedLinear(
        ParameterizedLinear.Config(in_features=4, out_features=4, bias=False, bias_initializer=nn.init.zeros_)
    )
    assert linear.bias is None


def test_linear_forward() -> None:
    linear = ParameterizedLinear(ParameterizedLinear.Config(in_features=8, out_features=4))
    x = torch.randn(2, 3, 8)

    assert torch.equal(linear(x), F.linear(x, linear.weight, linear.bias))


def test_linear_config_builds_the_layer() -> None:
    config = ParameterizedLinear.Config(in_features=8, out_features=4, bias=False)
    linear = config.build()

    assert isinstance(linear, ParameterizedLinear)
    assert linear.config is config
    assert linear.weight.size() == (4, 8)
    assert linear.bias is None


def test_linear_efficient_initialization() -> None:
    config = ParameterizedLinear.Config(
        in_features=8,
        out_features=4,
        weight_initializer=partial(nn.init.constant_, val=0.5),
        bias_initializer=nn.init.ones_,
    )

    # built on the meta device, the parameters are materialized and initialized after (like FSDP-2's efficient init)
    with torch.device("meta"):
        linear = config.build()

    linear = linear.to_empty(device="cpu")
    linear.reset_parameters()

    assert torch.equal(linear.weight, torch.full((4, 8), 0.5))
    assert torch.equal(linear.bias, torch.ones(4))
