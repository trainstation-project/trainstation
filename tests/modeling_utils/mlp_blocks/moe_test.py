import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from trainstation.kernels import Kernel, enable_kernels
from trainstation.metrics import get_extra_metrics, reset_extra_metrics
from trainstation.modeling_utils import GLU, MLP, MoE, NormalInit, ParameterizedExperts, ParameterizedLinear, SiLU
from trainstation.packages import is_sonicmoe_available


_HIDDEN_SIZE = 16
_NUM_EXPERTS = 4
_INTERMEDIATE_SIZE = 6
_SHARED_INTERMEDIATE_SIZE = 4


def _moe_config(bias: bool = False, normalized_topk: bool = True, shared_expert: bool = True) -> dict:
    normal = NormalInit.Config(std=0.1)

    return dict(
        router=ParameterizedLinear.Config(
            in_features=_HIDDEN_SIZE, out_features=_NUM_EXPERTS, bias=False, weight_initializer=normal
        ),
        up_projection=ParameterizedExperts.Config(
            num_experts=_NUM_EXPERTS, in_features=_HIDDEN_SIZE, out_features=2 * _INTERMEDIATE_SIZE, bias=bias
        ),
        down_projection=ParameterizedExperts.Config(
            num_experts=_NUM_EXPERTS, in_features=_INTERMEDIATE_SIZE, out_features=_HIDDEN_SIZE, bias=bias
        ),
        shared_expert=(
            MLP.Config(
                up_projection=ParameterizedLinear.Config(
                    in_features=_HIDDEN_SIZE, out_features=2 * _SHARED_INTERMEDIATE_SIZE, bias=bias
                ),
                down_projection=ParameterizedLinear.Config(
                    in_features=_SHARED_INTERMEDIATE_SIZE, out_features=_HIDDEN_SIZE, bias=bias
                ),
                activation=GLU.Config(activation=SiLU.Config()),
            )
            if shared_expert
            else None
        ),
        shared_expert_gate=(
            ParameterizedLinear.Config(in_features=_HIDDEN_SIZE, out_features=1, bias=False) if shared_expert else None
        ),
        activation=GLU.Config(activation=SiLU.Config()),
        num_experts_per_tok=2,
        normalized_topk=normalized_topk,
    )


@pytest.mark.parametrize("bias,normalized_topk", [(False, True), (True, False)])
def test_moe_matches_dense_computation(bias: bool, normalized_topk: bool) -> None:
    torch.manual_seed(0)
    reset_extra_metrics()

    config = MoE.Config(**_moe_config(bias=bias, normalized_topk=normalized_topk)).with_inferred(layer_idx=3)
    moe = config()

    x = torch.randn(2, 5, _HIDDEN_SIZE)
    y = moe(x)

    # every token separately through its top-k experts
    activation = GLU.Config(activation=SiLU.Config())()
    tokens = x.view(-1, _HIDDEN_SIZE)
    expected = torch.zeros_like(tokens)

    up, down = moe.up_projection, moe.down_projection

    for t, token in enumerate(tokens):
        logits = moe.router(token)
        if normalized_topk:
            weights, experts = logits.topk(2)
            weights = weights.softmax(-1)
        else:
            weights, experts = logits.softmax(-1).topk(2)

        for weight, e in zip(weights, experts):
            h = activation(F.linear(token, up.weight[e], up.bias[e] if bias else None))
            h = F.linear(h, down.weight[e], down.bias[e] if bias else None)
            expected[t] += weight * h

        expected[t] += moe.shared_expert(token) * torch.sigmoid(moe.shared_expert_gate(token))

    assert torch.allclose(y.view(-1, _HIDDEN_SIZE), expected, atol=1e-5)

    y.sum().backward()
    assert all(parameter.grad is not None for parameter in moe.parameters())

    metrics = get_extra_metrics()
    assert set(metrics.get_dict()) == {"moe_router_aux_loss/3", "moe_z_loss/3", "moe_expert_frequency/3"}
    assert metrics["moe_expert_frequency/3"].sum() == 2 * tokens.size(0)
    assert metrics["moe_router_aux_loss/3"][1] == config.router_aux_loss_coefficient


def test_moe_without_shared_expert() -> None:
    moe = MoE.Config(**_moe_config(shared_expert=False)).with_inferred(layer_idx=0)()

    assert not hasattr(moe, "shared_expert") and not hasattr(moe, "shared_expert_gate")
    assert moe(torch.randn(2, 5, _HIDDEN_SIZE)).size() == (2, 5, _HIDDEN_SIZE)


@pytest.mark.parametrize(
    "update,match",
    [
        ({"num_experts_per_tok": 5}, None),
        ({"up_projection": {"num_experts": 3}}, None),
        ({"up_projection": {"out_features": 2 * _INTERMEDIATE_SIZE + 2}}, "input size of down_projection"),
        ({"down_projection": {"out_features": _HIDDEN_SIZE + 1}}, "the MoE should output its input size"),
        ({"shared_expert": None}, "shared_expert_gate needs a shared_expert"),
    ],
)
def test_moe_config_checks_the_sizes(update: dict, match: str | None) -> None:
    config = MoE.Config(**_moe_config()).model_dump()

    for key, value in update.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value

    with pytest.raises(ValidationError, match=match):
        MoE.Config(**config)


def test_experts_default_initialization_matches_linear() -> None:
    experts = ParameterizedExperts.Config(num_experts=64, in_features=100, out_features=50)()

    # every expert is initialized like PyTorch's nn.Linear: U(-1 / sqrt(in_features), 1 / sqrt(in_features))
    bound = 1 / 100**0.5
    assert experts.weight.abs().max() <= bound and experts.weight.abs().max() > 0.9 * bound
    assert experts.bias.abs().max() <= bound


@pytest.mark.parametrize("bias,shared_expert", [(False, False), (True, True)])
def test_moe_active_parameters(bias: bool, shared_expert: bool) -> None:
    config = MoE.Config(**_moe_config(bias=bias, shared_expert=shared_expert)).with_inferred(layer_idx=0)
    moe = config()

    expert_parameters = sum(p.numel() for p in [*moe.up_projection.parameters(), *moe.down_projection.parameters()])
    other_parameters = sum(p.numel() for p in moe.parameters()) - expert_parameters

    # 2 of the 4 experts are used by every token
    assert config.get_num_active_parameters() == other_parameters + expert_parameters // 2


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


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sonicmoe_available(), reason="SonicMoE needs a GPU and sonicmoe"
)
def test_sonicmoe_matches_the_experts_loop() -> None:
    torch.manual_seed(0)
    # SonicMoE's routing is a softmax over the top-k router logits
    moe = (
        MoE.Config(**_moe_config(normalized_topk=True))
        .with_inferred(layer_idx=0)()
        .to(device="cuda", dtype=torch.bfloat16)
    )
    x = torch.randn(4, 96, _HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)

    y, gradients = _forward_backward(moe, x)

    with enable_kernels([Kernel.sonicmoe]):
        y_sonicmoe, gradients_sonicmoe = _forward_backward(moe, x)

    torch.testing.assert_close(y_sonicmoe, y, atol=3e-2, rtol=3e-2)

    assert gradients_sonicmoe.keys() == gradients.keys()
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradients_sonicmoe[name], gradient, atol=3e-2, rtol=3e-2, msg=name)


@pytest.mark.skipif(is_sonicmoe_available(), reason="checks the error without sonicmoe")
def test_sonicmoe_needs_sonicmoe() -> None:
    moe = MoE.Config(**_moe_config()).with_inferred(layer_idx=0)()

    with enable_kernels([Kernel.sonicmoe]):
        with pytest.raises(AssertionError, match="needs sonicmoe"):
            moe(torch.randn(2, 5, _HIDDEN_SIZE))
