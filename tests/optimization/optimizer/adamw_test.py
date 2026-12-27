import copy

import pytest
import torch
import torch.nn as nn

from tests.helpers import get_optimizer
from trainstation.optimization.optimizer import AdamW, adamw


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 1))


def _train(model: nn.Module, optimizer, num_steps: int) -> None:
    generator = torch.Generator().manual_seed(1)
    for _ in range(num_steps):
        x = torch.randn(16, 4, generator=generator)
        model(x).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad()


@pytest.mark.parametrize(
    "class_args",
    [
        {},
        {"betas": (0.9, 0.95), "eps": 1e-10, "weight_decay": 0.1},
        {"weight_decay": 0},
        {"maximize": True},
    ],
)
def test_adamw_matches_torch_adamw(class_args: dict) -> None:
    model = _model()
    torch_model = copy.deepcopy(model)

    optimizer = get_optimizer(AdamW.Config(lr=0.01, **class_args), model)
    torch_optimizer = torch.optim.AdamW(torch_model.parameters(), lr=0.01, foreach=True, **class_args)

    _train(model, optimizer, num_steps=5)
    _train(torch_model, torch_optimizer, num_steps=5)

    for param, torch_param in zip(model.parameters(), torch_model.parameters()):
        # the same ops as torch's foreach AdamW
        assert torch.equal(param, torch_param)

        state = optimizer.state[param]
        torch_state = torch_optimizer.state[torch_param]
        assert state.keys() == torch_state.keys()
        for key in state:
            assert torch.equal(state[key], torch_state[key]), key


def test_adamw_state_exists_before_the_first_step() -> None:
    model = _model()
    optimizer = get_optimizer(AdamW.Config(lr=0.01), model)

    for param in model.parameters():
        state = optimizer.state[param]
        assert state["step"] == 0
        assert state["step"].device == torch.device("cpu")
        for key in ["exp_avg", "exp_avg_sq"]:
            assert torch.equal(state[key], torch.zeros_like(param)), key


def test_adamw_leaves_the_gradients_unchanged() -> None:
    model = _model()
    optimizer = get_optimizer(AdamW.Config(lr=0.01, maximize=True), model)

    model(torch.ones(2, 4)).sum().backward()
    gradients = [param.grad.clone() for param in model.parameters()]
    optimizer.step()

    for param, gradient in zip(model.parameters(), gradients):
        assert torch.equal(param.grad, gradient)


def test_adamw_creates_the_state_with_the_optimizer() -> None:
    model = _model()
    optimizer = get_optimizer(AdamW.Config(lr=0.01), model)

    assert optimizer.state[model[0].bias]["step"] == 0
    assert torch.equal(optimizer.state[model[0].weight]["exp_avg"], torch.zeros_like(model[0].weight))
    assert optimizer.state_dict()["lr.0.weight"] == 0.01


def test_adamw_function_updates_the_state_in_place() -> None:
    param = torch.ones(2)
    gradient = torch.full((2,), 0.5)
    step, exp_avg, exp_avg_sq = torch.tensor(0.0), torch.zeros(2), torch.zeros(2)

    adamw(
        params=[param],
        gradients=[gradient],
        steps=[step],
        exp_avgs=[exp_avg],
        exp_avg_sqs=[exp_avg_sq],
        lr=0.1,
        beta1=0.9,
        beta2=0.999,
        eps=0,
        weight_decay=0,
        maximize=False,
    )

    # the first step moves every parameter by lr (the bias corrected moments are g and g^2)
    assert step == 1
    torch.testing.assert_close(exp_avg, torch.full((2,), 0.05))
    torch.testing.assert_close(exp_avg_sq, torch.full((2,), 0.00025))
    torch.testing.assert_close(param, torch.full((2,), 0.9))


def test_invalid_betas_are_rejected() -> None:
    with pytest.raises(ValueError, match="invalid betas"):
        AdamW.Config(lr=0.01, betas=(0.9, 1.0))


# with hyperball

_LR = 0.01
_BETAS = (0.9, 0.95)
_EPS = 1e-10


def _hyperball_optimizer(params: list[torch.Tensor], **kwargs) -> AdamW:
    for param in params:
        param.requires_grad_()

    return AdamW.Config(lr=_LR, betas=_BETAS, eps=_EPS, hyperball=True, **kwargs)(
        params=params, param_names=[f"p{i}" for i in range(len(params))]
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
    optimizer = _hyperball_optimizer([W])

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
    optimizer = _hyperball_optimizer([W])

    for _ in range(20):
        W.grad = torch.randn_like(W)
        optimizer.step()

        torch.testing.assert_close(W.norm(), R)

    assert optimizer.state[W]["radius"] == R
    assert optimizer.state[W]["step"] == 20


def test_zero_learning_rate_leaves_the_parameters_unchanged() -> None:
    # like the first step of a warmup
    W = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    expected = W.clone()
    optimizer = _hyperball_optimizer([W])
    optimizer.lr = 0

    W.grad = torch.ones_like(W)
    optimizer.step()

    assert torch.equal(W, expected)


def test_maximize_moves_against_the_gradient() -> None:
    W = torch.tensor([3.0, 4.0])
    W_maximized = W.clone()
    gradient = torch.tensor([0.1, -0.2])

    for param, maximize in [(W, False), (W_maximized, True)]:
        optimizer = _hyperball_optimizer([param], maximize=maximize)
        param.grad = gradient if not maximize else -gradient
        optimizer.step()

    torch.testing.assert_close(W, W_maximized)


def test_reset_parameters_takes_the_radius_from_the_current_parameters() -> None:
    # like a model loaded without the optimizer's state
    W = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    optimizer = _hyperball_optimizer([W])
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
    optimizer = _hyperball_optimizer([W])
    W.grad = torch.ones_like(W)
    optimizer.step()

    state_dict = copy.deepcopy(optimizer.state_dict())
    assert torch.equal(state_dict["state.p0.radius"], W.norm())

    new_W = torch.zeros(2, 2, requires_grad=True)
    new_optimizer = _hyperball_optimizer([new_W])
    new_optimizer.load_state_dict(state_dict)

    for key in ["step", "exp_avg", "exp_avg_sq", "radius"]:
        assert torch.equal(new_optimizer.state[new_W][key], optimizer.state[W][key]), key


def test_only_the_parameters_on_the_hyperball_have_a_radius() -> None:
    model = nn.Linear(4, 8)

    assert "radius" in get_optimizer(AdamW.Config(lr=_LR, hyperball=True), model).state[model.weight]
    assert "radius" not in get_optimizer(AdamW.Config(lr=_LR), model).state[model.weight]


def test_the_weight_decay_isnt_used_on_the_hyperball() -> None:
    W = torch.tensor([3.0, 4.0])
    kwargs = dict(lr=_LR, beta1=0.9, beta2=0.95, eps=_EPS, maximize=False, radii=[W.norm()])
    states = dict(steps=[torch.tensor(0.0)], exp_avgs=[torch.zeros(2)], exp_avg_sqs=[torch.zeros(2)])

    with pytest.raises(AssertionError, match="weight decay"):
        adamw(params=[W], gradients=[torch.ones(2)], **states, weight_decay=0.1, **kwargs)

    # the weight decay of the config isn't passed to the update
    optimizer = _hyperball_optimizer([W], weight_decay=0.1)
    W.grad = torch.ones(2)
    optimizer.step()
    torch.testing.assert_close(W.norm(), torch.tensor(5.0))
