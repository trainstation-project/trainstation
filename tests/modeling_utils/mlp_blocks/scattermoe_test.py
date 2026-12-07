import pytest
import torch

from trainstation.enums import Kernel
from trainstation.kernels import enable_kernels
from trainstation.metrics import reset_extra_metrics
from trainstation.modeling_utils import GLU, MoE, NormalInit, ParameterizedExperts, ParameterizedLinear, SiLU
from trainstation.packages import is_triton_available


_HIDDEN_SIZE = 128
_NUM_EXPERTS = 8
_INTERMEDIATE_SIZE = 64

_needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_triton_available(), reason="ScatterMoE needs a GPU and triton"
)


def _moe(bias: bool = False, normalized_topk: bool = True) -> MoE:
    normal = NormalInit.Config(std=0.1)

    return MoE.Config(
        router=ParameterizedLinear.Config(
            in_features=_HIDDEN_SIZE, out_features=_NUM_EXPERTS, bias=False, weight_initializer=normal
        ),
        up_projection=ParameterizedExperts.Config(
            num_experts=_NUM_EXPERTS,
            in_features=_HIDDEN_SIZE,
            out_features=2 * _INTERMEDIATE_SIZE,
            bias=bias,
            weight_initializer=normal,
        ),
        down_projection=ParameterizedExperts.Config(
            num_experts=_NUM_EXPERTS,
            in_features=_INTERMEDIATE_SIZE,
            out_features=_HIDDEN_SIZE,
            bias=bias,
            weight_initializer=normal,
        ),
        activation=GLU.Config(activation=SiLU.Config()),
        num_experts_per_tok=2,
        normalized_topk=normalized_topk,
    ).with_inferred(layer_idx=0)()


def _forward_backward(moe: MoE, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """output of the MoE and the gradients of its input and parameters"""

    reset_extra_metrics()
    moe.zero_grad()

    x = x.detach().requires_grad_()
    y = moe(x)
    y.square().sum().backward()

    gradients = {name: parameter.grad.clone() for name, parameter in moe.named_parameters()}
    gradients["input"] = x.grad.clone()

    return y.detach(), gradients


@_needs_gpu
@pytest.mark.parametrize("normalized_topk", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scattermoe_matches_the_experts_loop(
    dtype: torch.dtype, normalized_topk: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the kernels and the loop compute in full fp32
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    torch.manual_seed(0)
    moe = _moe(normalized_topk=normalized_topk).to(device="cuda", dtype=dtype)
    x = torch.randn(4, 96, _HIDDEN_SIZE, device="cuda", dtype=dtype)

    y, gradients = _forward_backward(moe, x)

    with enable_kernels([Kernel.scattermoe]):
        y_scattermoe, gradients_scattermoe = _forward_backward(moe, x)

    tolerance = dict(atol=1e-4, rtol=1e-4) if dtype == torch.float32 else dict(atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(y_scattermoe, y, **tolerance)

    assert gradients_scattermoe.keys() == gradients.keys()
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradients_scattermoe[name], gradient, **tolerance, msg=name)


@_needs_gpu
def test_scattermoe_rejects_the_biases_of_the_experts() -> None:
    moe = _moe(bias=True).cuda()

    with enable_kernels([Kernel.scattermoe]):
        with pytest.raises(AssertionError, match="biases of the experts"):
            moe(torch.randn(2, 8, _HIDDEN_SIZE, device="cuda"))


@pytest.mark.skipif(is_triton_available(), reason="checks the error without triton")
def test_scattermoe_needs_triton() -> None:
    moe = _moe()

    with enable_kernels([Kernel.scattermoe]):
        with pytest.raises(AssertionError, match="needs triton"):
            moe(torch.randn(2, 8, _HIDDEN_SIZE))
