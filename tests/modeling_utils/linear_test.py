import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.modeling_utils import ConstantInit, Linear, NormalInit, OnesInit, ZerosInit


def test_linear_initializers() -> None:
    linear = Linear.Config(
        in_features=64,
        out_features=256,
        weight_initializer=NormalInit.Config(std=0.02),
        bias_initializer=ZerosInit.Config(),
    )()

    assert torch.equal(linear.bias, torch.zeros(256))
    assert abs(linear.weight.std().item() - 0.02) < 0.002

    # the default initializers are PyTorch's initialization of nn.Linear
    torch.manual_seed(0)
    default = nn.Linear(64, 256)
    torch.manual_seed(0)
    linear = Linear.Config(in_features=64, out_features=256)()

    assert torch.equal(linear.weight, default.weight)
    assert torch.equal(linear.bias, default.bias)

    # the bias initializer is unused without a bias
    linear = Linear.Config(in_features=4, out_features=4, bias=False, bias_initializer=ZerosInit.Config())()
    assert linear.bias is None


def test_linear_forward() -> None:
    linear = Linear.Config(in_features=8, out_features=4)()
    x = torch.randn(2, 3, 8)

    assert torch.equal(linear(x), F.linear(x, linear.weight, linear.bias))


def test_linear_config_builds_the_layer() -> None:
    config = Linear.Config(in_features=8, out_features=4, bias=False)
    linear = config()

    assert isinstance(linear, Linear)
    assert linear.config is config
    assert linear.weight.size() == (4, 8)
    assert linear.bias is None


def test_linear_efficient_initialization() -> None:
    config = Linear.Config(
        in_features=8,
        out_features=4,
        weight_initializer=ConstantInit.Config(value=0.5),
        bias_initializer=OnesInit.Config(),
    )

    # built on the meta device, the parameters are materialized and initialized after (like FSDP-2's efficient init)
    with torch.device("meta"):
        linear = config()

    linear = linear.to_empty(device="cpu")
    linear.reset_parameters()

    assert torch.equal(linear.weight, torch.full((4, 8), 0.5))
    assert torch.equal(linear.bias, torch.ones(4))


def test_linear_flops() -> None:
    # a multiply-add per weight in forward, twice that in backward, the bias is an addition
    for bias in [False, True]:
        config = Linear.Config(in_features=8, out_features=4, bias=bias)
        assert config.get_num_flops(16, backward=False) == 2 * 16 * 8 * 4
        assert config.get_num_flops(16, backward=True) == 4 * 16 * 8 * 4
