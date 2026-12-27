import copy

import pytest
import torch
import torch.nn as nn

from tests.helpers import get_optimizer
from trainstation.optimization.optimizer import SGD, sgd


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
        {"momentum": 0.9},
        {"momentum": 0.9, "dampening": 0.5},
        {"momentum": 0.9, "nesterov": True},
        {"momentum": 0.9, "weight_decay": 0.1},
        {"momentum": 0.9, "weight_decay": 0.1, "maximize": True},
    ],
)
def test_sgd_matches_torch_sgd(class_args: dict) -> None:
    model = _model()
    torch_model = copy.deepcopy(model)

    optimizer = get_optimizer(SGD.Config(lr=0.1, **class_args), model)
    torch_optimizer = torch.optim.SGD(torch_model.parameters(), lr=0.1, foreach=True, **class_args)

    _train(model, optimizer, num_steps=5)
    _train(torch_model, torch_optimizer, num_steps=5)

    for param, torch_param in zip(model.parameters(), torch_model.parameters()):
        torch.testing.assert_close(param, torch_param)

        if class_args.get("momentum", 0) != 0:
            torch.testing.assert_close(
                optimizer.state[param]["momentum_buffer"], torch_optimizer.state[torch_param]["momentum_buffer"]
            )
        else:
            assert list(optimizer.state[param]) == ["step"]


def test_sgd_resumes_with_its_step_count() -> None:
    # the first step skips the dampening, a resumed optimizer shouldn't skip it again
    class_args = {"lr": 0.1, "momentum": 0.9, "dampening": 0.5}

    model = _model()
    optimizer = get_optimizer(SGD.Config(**class_args), model)
    _train(model, optimizer, num_steps=1)

    # torch's SGD resumed from the momentum buffers
    torch_model = copy.deepcopy(model)
    torch_optimizer = torch.optim.SGD(torch_model.parameters(), foreach=True, **class_args)
    for param, torch_param in zip(model.parameters(), torch_model.parameters()):
        torch_optimizer.state[torch_param]["momentum_buffer"] = optimizer.state[param]["momentum_buffer"].clone()

    new_model = copy.deepcopy(model)
    new_optimizer = get_optimizer(SGD.Config(**class_args), new_model)
    new_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    assert new_optimizer.state_dict()["state.0.weight.step"] == 1

    _train(new_model, new_optimizer, num_steps=4)
    _train(torch_model, torch_optimizer, num_steps=4)

    for param, torch_param in zip(new_model.parameters(), torch_model.parameters()):
        torch.testing.assert_close(param, torch_param)


def test_sgd_leaves_the_gradients_unchanged() -> None:
    model = _model()
    optimizer = get_optimizer(SGD.Config(lr=0.1, momentum=0.9, weight_decay=0.1, maximize=True), model)

    model(torch.ones(2, 4)).sum().backward()
    gradients = [param.grad.clone() for param in model.parameters()]
    optimizer.step()

    for param, gradient in zip(model.parameters(), gradients):
        assert torch.equal(param.grad, gradient)


def test_sgd_skips_parameters_without_gradients() -> None:
    model = _model()
    optimizer = get_optimizer(SGD.Config(lr=0.1, momentum=0.9), model)
    frozen = model[0].weight.detach().clone()

    model[0].weight.requires_grad_(False)
    model(torch.ones(2, 4)).sum().backward()
    optimizer.step()

    assert torch.equal(model[0].weight, frozen)
    # the buffer is created with the optimizer and isn't updated
    assert torch.equal(optimizer.state[model[0].weight]["momentum_buffer"], torch.zeros_like(frozen))


def test_nesterov_needs_momentum_and_zero_dampening() -> None:
    with pytest.raises(ValueError, match="nesterov"):
        SGD.Config(lr=0.1, nesterov=True)

    with pytest.raises(ValueError, match="nesterov"):
        SGD.Config(lr=0.1, momentum=0.9, dampening=0.1, nesterov=True)


def test_sgd_function_updates_the_momentum_buffers_in_place() -> None:
    param = torch.ones(3)
    gradient = torch.full((3,), 2.0)
    momentum_buffers = [torch.zeros_like(param)]
    kwargs = dict(lr=0.1, momentum=0.9, dampening=0, weight_decay=0, nesterov=False, maximize=False)

    sgd([param], [gradient], momentum_buffers, **kwargs)

    assert torch.equal(momentum_buffers[0], gradient)
    torch.testing.assert_close(param, torch.full((3,), 0.8))

    sgd([param], [gradient], momentum_buffers, **kwargs)

    torch.testing.assert_close(momentum_buffers[0], torch.full((3,), 3.8))
    torch.testing.assert_close(param, torch.full((3,), 0.42))


def test_the_state_exists_before_the_first_step() -> None:
    # DCP saves and loads into the state, without momentum it is the step count
    optimizer = SGD.Config(lr=0.1)(params=[torch.ones(2, requires_grad=True)], param_names=["param"])

    assert optimizer.state_dict() == {"state.param.step": torch.zeros(()), "lr.param": 0.1}


def test_the_step_count_is_saved_in_the_flat_state_dict() -> None:
    param = torch.ones(2, requires_grad=True)
    optimizer = SGD.Config(lr=0.1, momentum=0.9, dampening=0.5)(params=[param], param_names=["param"])
    param.grad = torch.ones(2)
    optimizer.step()

    state_dict = copy.deepcopy(optimizer.state_dict())
    assert state_dict["state.param.step"] == 1

    new_param = torch.ones(2, requires_grad=True)
    new_optimizer = SGD.Config(lr=0.1, momentum=0.9, dampening=0.5)(params=[new_param], param_names=["param"])
    new_optimizer.load_state_dict(state_dict)

    assert new_optimizer.state[new_param]["step"] == 1
    assert torch.equal(new_optimizer.state[new_param]["momentum_buffer"], optimizer.state[param]["momentum_buffer"])


def test_sgd_is_built_from_its_config() -> None:
    config = SGD.Config(lr=0.1, momentum=0.9)
    optimizer = get_optimizer(config, _model())

    assert optimizer.config is config
    assert optimizer.lr == 0.1
    # the config dumps with the type of the component
    assert config.model_dump()["type"] == "SGD"
