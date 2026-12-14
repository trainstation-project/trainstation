from typing import Callable

import pytest
import torch

from trainstation.kernels import Kernel, enable_kernels
from trainstation.metrics import reset_extra_metrics
from trainstation.modeling_utils import GLU, MoE, NormalInit, ParameterizedExperts, ParameterizedLinear, SiLU
from trainstation.packages import is_cute_dsl_available


if is_cute_dsl_available():
    from trainstation.modeling_utils.mlp_blocks.continuous_count import continuous_count


_MAX_EXPERTS = 72
_HIDDEN_SIZE = 64
_NUM_EXPERTS = 8

_needs_hopper = pytest.mark.skipif(
    not is_cute_dsl_available() or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="continuous_count needs the CuTe DSL and a Hopper or newer GPU",
)


@_needs_hopper
@pytest.mark.parametrize("size", [1, 7, 128, 1000, 4096, 65537])
@pytest.mark.parametrize("dtype", [torch.int32, torch.long])
@pytest.mark.parametrize("compile", [False, True])
@torch._dynamo.config.patch(recompile_limit=1024)
def test_continuous_count_matches_bincount(size: int, dtype: torch.dtype, compile: bool) -> None:
    function: Callable = torch.compile(continuous_count, fullgraph=True) if compile else continuous_count

    torch.manual_seed(0)
    x = torch.randint(0, _MAX_EXPERTS, (size,), device="cuda", dtype=dtype)

    y = function(x, bins=_MAX_EXPERTS)

    assert y.dtype == torch.uint32
    assert torch.equal(y.long(), x.bincount(minlength=_MAX_EXPERTS))


@_needs_hopper
def test_continuous_count_with_one_bin() -> None:
    x = torch.zeros(10, device="cuda", dtype=torch.long)
    assert continuous_count(x, bins=1).tolist() == [10]


@_needs_hopper
def test_moe_expert_frequency_with_continuous_count() -> None:
    normal = NormalInit.Config(std=0.1)
    moe = (
        MoE.Config(
            router=ParameterizedLinear.Config(
                in_features=_HIDDEN_SIZE, out_features=_NUM_EXPERTS, bias=False, weight_initializer=normal
            ),
            up_projection=ParameterizedExperts.Config(
                num_experts=_NUM_EXPERTS,
                in_features=_HIDDEN_SIZE,
                out_features=2 * _HIDDEN_SIZE,
                bias=False,
                weight_initializer=normal,
            ),
            down_projection=ParameterizedExperts.Config(
                num_experts=_NUM_EXPERTS,
                in_features=_HIDDEN_SIZE,
                out_features=_HIDDEN_SIZE,
                bias=False,
                weight_initializer=normal,
            ),
            activation=GLU.Config(activation=SiLU.Config()),
            num_experts_per_tok=2,
        )
        .with_inferred(layer_idx=0)()
        .cuda()
    )

    torch.manual_seed(0)
    x = torch.randn(2, 32, _HIDDEN_SIZE, device="cuda")

    reset_extra_metrics()
    y = moe(x)

    with enable_kernels([Kernel.continuous_count]):
        reset_extra_metrics()
        y_continuous_count = moe(x)

    torch.testing.assert_close(y_continuous_count, y)


@pytest.mark.skipif(is_cute_dsl_available(), reason="checks the error without the CuTe DSL")
def test_continuous_count_needs_the_cute_dsl() -> None:
    moe = MoE.Config(
        router=ParameterizedLinear.Config(in_features=_HIDDEN_SIZE, out_features=_NUM_EXPERTS, bias=False),
        up_projection=ParameterizedExperts.Config(
            num_experts=_NUM_EXPERTS, in_features=_HIDDEN_SIZE, out_features=2 * _HIDDEN_SIZE, bias=False
        ),
        down_projection=ParameterizedExperts.Config(
            num_experts=_NUM_EXPERTS, in_features=_HIDDEN_SIZE, out_features=_HIDDEN_SIZE, bias=False
        ),
        activation=GLU.Config(activation=SiLU.Config()),
        num_experts_per_tok=2,
    ).with_inferred(layer_idx=0)()

    with enable_kernels([Kernel.continuous_count]):
        with pytest.raises(AssertionError, match="CuTe DSL"):
            moe(torch.randn(2, 8, _HIDDEN_SIZE))
