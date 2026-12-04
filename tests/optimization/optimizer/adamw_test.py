import copy

import pytest
import torch
import torch.nn as nn

from trainstation.optimization.optimizer import AdamW, adamw


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 1))


def _train(model: nn.Module, optimizer: torch.optim.Optimizer, num_steps: int) -> None:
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
        {"amsgrad": True},
        {"maximize": True},
    ],
)
def test_adamw_matches_torch_adamw(class_args: dict) -> None:
    model = _model()
    torch_model = copy.deepcopy(model)

    optimizer = AdamW.Config(lr=0.01, **class_args)(params=model.parameters())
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
    optimizer = AdamW.Config(lr=0.01, amsgrad=True)(params=model.parameters())

    for param in model.parameters():
        state = optimizer.state[param]
        assert state["step"] == 0
        assert state["step"].device == torch.device("cpu")
        for key in ["exp_avg", "exp_avg_sq", "max_exp_avg_sq"]:
            assert torch.equal(state[key], torch.zeros_like(param)), key


def test_adamw_leaves_the_gradients_unchanged() -> None:
    model = _model()
    optimizer = AdamW.Config(lr=0.01, maximize=True)(params=model.parameters())

    model(torch.ones(2, 4)).sum().backward()
    gradients = [param.grad.clone() for param in model.parameters()]
    optimizer.step()

    for param, gradient in zip(model.parameters(), gradients):
        assert torch.equal(param.grad, gradient)


def test_adamw_creates_the_state_of_parameters_made_trainable_later() -> None:
    model = _model()
    model[0].weight.requires_grad_(False)
    optimizer = AdamW.Config(lr=0.01)(params=model.parameters())

    assert len(optimizer.state[model[0].weight]) == 0

    model[0].weight.requires_grad_(True)
    model(torch.ones(2, 4)).sum().backward()
    optimizer.step()

    assert optimizer.state[model[0].weight]["step"] == 1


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
        max_exp_avg_sqs=None,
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
