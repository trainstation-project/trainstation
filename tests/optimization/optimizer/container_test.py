import copy

import torch

from tests.optimization.optimizer_test import _Model, _optimizer_args, _Tail
from trainstation.containers import ModelContainer
from trainstation.optimization.optimizer import SGD, Adam, OptimizerContainer, get_optimizer_container


def _two_optimizers(models: list[_Model]) -> OptimizerContainer:
    # SGD trains the heads and Adam the rest
    return get_optimizer_container(
        [_optimizer_args("head", ["head.*"], momentum=0.9), _optimizer_args(type="Adam")], ModelContainer(models)
    )


def _step(models: list[_Model], optimizers: OptimizerContainer, x: torch.Tensor) -> None:
    optimizers.zero_grad()
    for model in models:
        model(x).square().sum().backward()
    optimizers.step()


def test_the_flops_of_the_optimizers_are_summed() -> None:
    optimizers = _two_optimizers([_Model(), _Tail()])

    # the elementwise optimizers (SGD and Adam) have no FLOPs
    assert [optimizer.get_num_flops() for optimizer in optimizers] == [0, 0]
    assert optimizers.get_num_flops() == 0

    optimizers["head"].get_num_flops = lambda: 7
    optimizers["normal"].get_num_flops = lambda: 5
    assert optimizers.get_num_flops() == 12


def test_optimizers_are_keyed_by_name() -> None:
    models = [_Model(), _Tail()]
    optimizers = _two_optimizers(models)

    assert list(optimizers.keys()) == ["head", "normal"]
    assert len(optimizers) == 2
    assert [type(optimizer) for optimizer in optimizers] == [SGD, Adam]
    assert [name for name, _ in optimizers.items()] == list(optimizers.keys())

    assert optimizers["head"].params == [models[0].head.bias, models[0].head.weight]


def test_steps_and_zeroes_the_gradients_of_every_optimizer() -> None:
    models = [_Model()]
    optimizers = _two_optimizers(models)
    before = [param.detach().clone() for param in models[0].parameters()]

    _step(models, optimizers, torch.randn(4, 2))

    assert all(not torch.equal(param, initial) for param, initial in zip(models[0].parameters(), before))

    optimizers.zero_grad()
    assert all(param.grad is None for param in models[0].parameters())


def test_state_dict_round_trip() -> None:
    models = [_Model()]
    optimizers = _two_optimizers(models)
    _step(models, optimizers, torch.randn(4, 2))

    state_dict = optimizers.state_dict()
    # flat, keyed by the parameter names
    assert "state.head.weight.momentum_buffer" in state_dict
    assert "state.block.linear.weight.exp_avg" in state_dict

    other_models = copy.deepcopy(models)
    other = _two_optimizers(other_models)
    other.load_state_dict(copy.deepcopy(state_dict))

    x = torch.randn(4, 2)
    _step(models, optimizers, x)
    _step(other_models, other, x)
    for param, other_param in zip(models[0].parameters(), other_models[0].parameters()):
        torch.testing.assert_close(param, other_param)


def test_str_lists_the_parameters_of_every_optimizer() -> None:
    assert str(_two_optimizers([_Model()])).splitlines()[:3] == [
        "head (SGD, 2 params):",
        "    head.bias",
        "    head.weight",
    ]
