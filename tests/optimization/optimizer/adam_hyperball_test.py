import copy

import pytest
import torch
import torch.nn as nn

from trainstation.optimization.optimizer import AdamHyperball
from trainstation.optimization.state_dict import get_flat_optimizer_state_dict, load_flat_optimizer_state_dict


_LR = 0.01
_BETAS = (0.9, 0.95)
_EPS = 1e-10


def _optimizer(params: list[torch.Tensor], hyperball: bool = True, **kwargs) -> AdamHyperball:
    # the optimizer has state only for the trainable parameters
    for param in params:
        param.requires_grad_()

    return AdamHyperball.Config(lr=_LR, betas=_BETAS, eps=_EPS, **kwargs)(
        params=[{"params": params, "hyperball": hyperball, "param_names": [f"p{i}" for i in range(len(params))]}]
    )


@pytest.mark.parametrize(
    "param,gradients",
    [
        ([3.0, 4.0], [[0.1, -0.2]]),
        ([3.0, 4.0], [[0.1 * i, -0.2 * i] for i in range(1, 6)]),
        ([[3.0, 4.0], [0.0, 5.0]], [[[0.1, -0.2], [0.3, -0.1]] for _ in range(3)]),
    ],
)
def test_adam_hyperball_moves_along_the_normalized_adam_update(param: list, gradients: list) -> None:
    # lm-engine's reference: the step of AdamW (without weight decay) normalized, scaled by lr * R and projected back on
    # the sphere of radius R
    W = torch.tensor(param)
    optimizer = _optimizer([W])

    W_reference = W.detach().clone()
    reference = torch.optim.AdamW([W_reference], lr=_LR, betas=_BETAS, eps=_EPS, weight_decay=0)
    R = W.norm()

    for gradient in gradients:
        W.grad = torch.tensor(gradient)
        optimizer.step()

        W_before = W_reference.clone()
        W_reference.grad = torch.tensor(gradient)
        reference.step()

        u = (W_before - W_reference) / _LR
        W_candidate = W_before - _LR * R * u / u.norm()
        W_reference.copy_(R * W_candidate / W_candidate.norm())

        torch.testing.assert_close(W, W_reference)


def test_adam_hyperball_keeps_the_norm_the_parameter_had_when_the_optimizer_was_created() -> None:
    torch.manual_seed(0)
    W = 3 * torch.randn(8, 4)
    R = W.norm()
    optimizer = _optimizer([W])

    for _ in range(20):
        W.grad = torch.randn_like(W)
        optimizer.step()

        torch.testing.assert_close(W.norm(), R)

    assert optimizer.state[W]["radius"] == R
    assert optimizer.state[W]["step"] == 20


def test_param_groups_without_hyperball_are_trained_with_adamw() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 8)
    torch_model = copy.deepcopy(model)

    optimizer = AdamHyperball.Config(lr=_LR, betas=_BETAS, eps=_EPS, weight_decay=0.1, hyperball=False)(
        params=model.parameters()
    )
    torch_optimizer = torch.optim.AdamW(
        torch_model.parameters(), lr=_LR, betas=_BETAS, eps=_EPS, weight_decay=0.1, foreach=True
    )

    for _ in range(5):
        x = torch.randn(16, 4)
        for m, o in [(model, optimizer), (torch_model, torch_optimizer)]:
            m(x).square().mean().backward()
            o.step()
            o.zero_grad()

    for param, torch_param in zip(model.parameters(), torch_model.parameters()):
        assert torch.equal(param, torch_param)
        assert "radius" not in optimizer.state[param]


def test_zero_learning_rate_leaves_the_parameters_unchanged() -> None:
    # like the zero lr step of `init_optimizer_state`
    W = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    expected = W.clone()
    optimizer = _optimizer([W])
    optimizer.param_groups[0]["lr"] = 0

    W.grad = torch.ones_like(W)
    optimizer.step()

    assert torch.equal(W, expected)


def test_maximize_moves_against_the_gradient() -> None:
    W = torch.tensor([3.0, 4.0])
    W_maximized = W.clone()
    gradient = torch.tensor([0.1, -0.2])

    for param, maximize in [(W, False), (W_maximized, True)]:
        optimizer = _optimizer([param], maximize=maximize)
        param.grad = gradient if not maximize else -gradient
        optimizer.step()

    torch.testing.assert_close(W, W_maximized)


def test_reset_parameters_takes_the_radius_from_the_current_parameters() -> None:
    # like a model loaded without the optimizer's state
    W = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    optimizer = _optimizer([W])
    W.grad = torch.ones_like(W)
    optimizer.step()

    with torch.no_grad():
        W.mul_(2)

    optimizer.reset_parameters()
    state = optimizer.state[W]

    assert state["radius"] == W.norm()
    assert state["step"] == 0
    assert torch.equal(state["exp_avg"], torch.zeros_like(W))
    assert torch.equal(state["exp_avg_sq"], torch.zeros_like(W))


def test_adam_hyperball_state_round_trips_through_the_flat_state_dict() -> None:
    W = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    optimizer = _optimizer([W])
    W.grad = torch.ones_like(W)
    optimizer.step()

    state_dict = copy.deepcopy(get_flat_optimizer_state_dict(optimizer))
    assert torch.equal(state_dict["state.p0.radius"], W.norm())

    new_W = torch.zeros(2, 2, requires_grad=True)
    new_optimizer = _optimizer([new_W])
    load_flat_optimizer_state_dict(new_optimizer, state_dict)

    for key in ["step", "exp_avg", "exp_avg_sq", "radius"]:
        assert torch.equal(new_optimizer.state[new_W][key], optimizer.state[W][key]), key


def test_hyperball_is_set_per_param_group() -> None:
    model = nn.Linear(4, 8)
    optimizer = AdamHyperball.Config(lr=_LR)(
        params=[{"params": [model.weight]}, {"params": [model.bias], "hyperball": False}]
    )

    assert [group["hyperball"] for group in optimizer.param_groups] == [True, False]
    assert "radius" in optimizer.state[model.weight]
    assert "radius" not in optimizer.state[model.bias]
