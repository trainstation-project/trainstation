import pytest
import torch
from pydantic import ValidationError

from trainstation.metrics import get_extra_metrics, reset_extra_metrics
from trainstation.modeling_utils import (
    AuxLossFreeLoadBalancer,
    LoadBalancer,
    QBLoadBalancer,
    SMEBULoadBalancer,
    SwitchLossLoadBalancer,
    update_load_balancers,
)


_NUM_EXPERTS = 4


def _build(config: LoadBalancer.Config, num_experts: int = _NUM_EXPERTS, top_k: int = 2) -> LoadBalancer:
    return config.with_inferred(layer_idx=3, num_experts=num_experts, top_k=top_k)()


def test_load_balancer_is_picked_by_type() -> None:
    config = LoadBalancer.Config.model_validate({"type": "AuxLossFreeLoadBalancer", "update_rate": 0.01})
    assert config == AuxLossFreeLoadBalancer.Config(update_rate=0.01)
    assert LoadBalancer.Config.model_validate(config.model_dump()) == config

    with pytest.raises(ValidationError, match="update_rate should be positive"):
        AuxLossFreeLoadBalancer.Config(update_rate=0)


def test_switch_loss_is_one_for_a_uniform_routing() -> None:
    reset_extra_metrics()
    load_balancer = _build(SwitchLossLoadBalancer.Config(coefficient=0.5))

    # every expert has the same probability and the same number of tokens (8 tokens * top 2 / 4 experts)
    loss = load_balancer(torch.zeros(8, _NUM_EXPERTS), torch.full((_NUM_EXPERTS,), 4, dtype=torch.int32))

    assert loss.item() == pytest.approx(1)
    assert get_extra_metrics()["moe_router_aux_loss/3"] == (loss, 0.5)


def test_switch_loss_grows_with_the_imbalance() -> None:
    load_balancer = _build(SwitchLossLoadBalancer.Config())

    # the router prefers expert 0, which gets every token (top 2 of 8 tokens: expert 0 and 1)
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0]]).expand(8, -1)
    probs = logits.softmax(-1)[0]
    loss = load_balancer(logits, torch.tensor([8, 8, 0, 0]))

    assert loss.item() == pytest.approx(_NUM_EXPERTS * (probs[0] * 0.5 + probs[1] * 0.5).item())
    assert loss.item() > 1


def test_aux_loss_free_bias_moves_towards_the_mean_load() -> None:
    load_balancer = _build(AuxLossFreeLoadBalancer.Config(update_rate=0.01))

    assert torch.equal(load_balancer.expert_bias, torch.zeros(_NUM_EXPERTS))

    # the loads of two forwards add up until the update
    load_balancer(torch.zeros(4, _NUM_EXPERTS), torch.tensor([5, 1, 1, 1], dtype=torch.int32))
    load_balancer(torch.zeros(4, _NUM_EXPERTS), torch.tensor([5, 1, 2, 4], dtype=torch.int32))
    assert torch.equal(load_balancer.expert_load, torch.tensor([10, 2, 3, 5]))

    # mean load 5: the busy expert down, the idle ones up, the one at the mean stays
    update_load_balancers(load_balancer)

    assert torch.allclose(load_balancer.expert_bias, torch.tensor([-0.01, 0.01, 0.01, 0.0]))
    assert torch.equal(load_balancer.expert_load, torch.zeros(_NUM_EXPERTS, dtype=torch.int64))


def test_aux_loss_free_bias_is_saved_but_not_the_load() -> None:
    state_dict = _build(AuxLossFreeLoadBalancer.Config()).state_dict()

    assert list(state_dict) == ["expert_bias"]
    assert state_dict["expert_bias"].dtype == torch.float32
    assert _build(SwitchLossLoadBalancer.Config()).state_dict() == {}


def test_qb_beta_is_the_bias_giving_every_expert_its_share() -> None:
    torch.manual_seed(0)
    load_balancer = _build(QBLoadBalancer.Config())
    logits = torch.randn(16, _NUM_EXPERTS)

    load_balancer(logits, None)

    # the 3rd largest logit of every token (top 2 + 1), every expert's 16 * 2 / 4 = 8th largest margin over it
    alpha = logits.sort(-1, descending=True).values[:, 2:3]
    expected = (logits - alpha).sort(0, descending=True).values[7]
    assert torch.equal(load_balancer.beta_sum, expected)
    assert load_balancer.num_betas == 1


def test_qb_balances_a_skewed_router() -> None:
    torch.manual_seed(0)
    num_experts, top_k = 16, 2
    load_balancer = _build(QBLoadBalancer.Config(), num_experts=num_experts, top_k=top_k)

    # a router preferring the first experts
    logits = torch.randn(4096, num_experts) + torch.linspace(3, 0, num_experts)

    def _loads() -> torch.Tensor:
        experts = (logits + load_balancer.expert_bias).topk(top_k, dim=-1).indices
        return experts.flatten().bincount(minlength=num_experts)

    share = 4096 * top_k // num_experts
    assert _loads().max() > 3 * share

    for _ in range(5):
        load_balancer(logits, None)
        update_load_balancers(load_balancer)

    # every expert gets its share up to 10%
    assert (_loads() - share).abs().max() <= 0.1 * share
    # the bias is centered
    assert load_balancer.expert_bias.mean().abs() < 1e-6


def test_qb_bias_is_the_mean_of_the_forwards_and_stays_without_one() -> None:
    load_balancer = _build(QBLoadBalancer.Config())

    load_balancer.beta_sum.copy_(torch.tensor([1.0, 3.0, 5.0, 7.0]))
    load_balancer.num_betas.fill_(2)
    update_load_balancers(load_balancer)

    # -(mean beta), centered
    assert torch.equal(load_balancer.expert_bias, torch.tensor([1.5, 0.5, -0.5, -1.5]))
    assert load_balancer.beta_sum.sum() == 0 and load_balancer.num_betas == 0

    update_load_balancers(load_balancer)
    assert torch.equal(load_balancer.expert_bias, torch.tensor([1.5, 0.5, -0.5, -1.5]))

    assert list(load_balancer.state_dict()) == ["expert_bias"]

    with pytest.raises(AssertionError, match="more experts than the experts of a token"):
        _build(QBLoadBalancer.Config(), top_k=_NUM_EXPERTS)


def test_smebu_config_is_checked() -> None:
    assert LoadBalancer.Config.model_validate({"type": "SMEBULoadBalancer"}) == SMEBULoadBalancer.Config()

    with pytest.raises(ValidationError, match="momentum should be in"):
        SMEBULoadBalancer.Config(momentum=1)
    with pytest.raises(ValidationError, match="tanh_scale should be positive"):
        SMEBULoadBalancer.Config(tanh_scale=0)


def test_smebu_bias_moves_by_the_momentum_of_the_soft_clamped_steps() -> None:
    config = SMEBULoadBalancer.Config(update_rate=0.01, momentum=0.5, tanh_scale=2)
    load_balancer = _build(config)

    # mean load 5: v = (5 - load) / 5
    load = torch.tensor([10.0, 2, 3, 5])
    step = 0.01 * torch.tanh(2 * (5 - load) / 5)
    step -= step.mean()

    # the loads of two forwards add up until the update
    load_balancer(torch.zeros(4, _NUM_EXPERTS), torch.tensor([5, 1, 1, 1], dtype=torch.int32))
    load_balancer(torch.zeros(4, _NUM_EXPERTS), torch.tensor([5, 1, 2, 4], dtype=torch.int32))
    update_load_balancers(load_balancer)

    assert torch.allclose(load_balancer.bias_momentum, 0.5 * step)
    assert torch.allclose(load_balancer.expert_bias, 0.5 * step)
    assert torch.equal(load_balancer.expert_load, torch.zeros(_NUM_EXPERTS, dtype=torch.int64))
    # the busy expert down, the idle ones up
    assert load_balancer.expert_bias[0] < 0 < load_balancer.expert_bias[1]

    # the activation checkpointing's doubled loads give the same step
    load_balancer(torch.zeros(4, _NUM_EXPERTS), (2 * load).int())
    update_load_balancers(load_balancer)

    assert torch.allclose(load_balancer.bias_momentum, 0.75 * step)
    assert torch.allclose(load_balancer.expert_bias, 1.25 * step)


def test_smebu_stays_without_a_forward_and_saves_its_momentum() -> None:
    load_balancer = _build(SMEBULoadBalancer.Config())
    load_balancer(torch.zeros(4, _NUM_EXPERTS), torch.tensor([5, 1, 1, 1], dtype=torch.int32))
    update_load_balancers(load_balancer)

    bias, momentum = load_balancer.expert_bias.clone(), load_balancer.bias_momentum.clone()
    update_load_balancers(load_balancer)

    assert torch.equal(load_balancer.expert_bias, bias)
    assert torch.equal(load_balancer.bias_momentum, momentum)
    assert list(load_balancer.state_dict()) == ["expert_bias", "bias_momentum"]


def test_smebu_balances_a_skewed_router() -> None:
    torch.manual_seed(0)
    num_experts, top_k, num_tokens = 8, 2, 4096
    load_balancer = _build(SMEBULoadBalancer.Config(update_rate=0.01), num_experts=num_experts, top_k=top_k)

    skew = torch.linspace(1, -1, num_experts)
    share = num_tokens * top_k / num_experts

    def route() -> torch.Tensor:
        probs = (torch.randn(num_tokens, num_experts) + skew).softmax(-1)
        selected = (probs + load_balancer.expert_bias).topk(top_k, dim=-1).indices
        load = selected.flatten().bincount(minlength=num_experts)
        load_balancer(probs, load)
        return load

    assert route().max() > 1.5 * share

    for _ in range(200):
        load = route()
        update_load_balancers(load_balancer)

    assert (load - share).abs().max() < 0.15 * share
