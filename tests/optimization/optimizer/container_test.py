import copy

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard

from tests.helpers import single_rank_data_parallel_mesh
from tests.optimization.optimizer_test import _Model, _optimizer_args, _Tail
from trainstation.arguments import ModuleParameterMatch
from trainstation.containers import ModelContainer
from trainstation.optimization.optimizer import (
    SGD,
    Adam,
    Muon,
    OptimizerContainer,
    get_num_optimizer_flops,
    get_optimizer_container,
)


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


def test_the_flops_of_the_optimizers_without_building_them() -> None:
    models = ModelContainer([_Model(), _Tail()])

    # the elementwise optimizers (SGD and Adam) have no FLOPs
    assert get_num_optimizer_flops([_optimizer_args("head", ["head.*"]), _optimizer_args(type="Adam")], models) == 0

    # Muon's FLOPs of the matrices it claims (of every model), from their shapes (Muon needs DTensors to be built)
    matrices = _optimizer_args(
        "muon", ["block.linear.weight", "head.weight", "tail.weight"], type="Muon", coefficient_type="simple"
    )
    num_flops = get_num_optimizer_flops([matrices, _optimizer_args(type="Adam")], models)

    assert num_flops == matrices.config.get_num_flops([torch.Size([2, 2]), torch.Size([1, 2]), torch.Size([1, 2])])
    assert type(matrices.config) is Muon.Config and num_flops > 0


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


def test_str_lists_the_hyperparameters_and_the_parameters_of_every_optimizer() -> None:
    optimizers = _two_optimizers([_Model()])
    head = optimizers["head"]

    # an optimizer prints its hyperparameters (not the default object repr) and its parameters
    assert repr(head).splitlines() == [
        f"SGD(lr={head.config.lr}, momentum=0.9, dampening={head.config.dampening}, "
        f"weight_decay={head.config.weight_decay}, nesterov={head.config.nesterov}, "
        f"maximize={head.config.maximize}), 2 params:",
        "    head.bias",
        "    head.weight",
    ]
    assert str(head) == repr(head)

    # the container prints every optimizer with its name
    lines = str(optimizers).splitlines()
    assert lines[:3] == [f"head: {repr(head).splitlines()[0]}", "    head.bias", "    head.weight"]
    assert lines[3].startswith("normal: Adam(lr=")


def test_modules_sharded_by_fsdp_are_matched_by_their_class() -> None:
    # fully_shard replaces the class of a module with FSDPLayerNorm (FSDPLinear), like the last norm and the LM head
    # sharded together, module_matches compares the class of the module
    with single_rank_data_parallel_mesh() as mesh:
        model = _Model()
        fully_shard([model.block.norm, model.head], mesh=mesh["fsdp"])
        fully_shard(model, mesh=mesh["fsdp"])
        assert type(model.block.norm).__name__ == "FSDPLayerNorm"

        optimizers = get_optimizer_container(
            [
                _optimizer_args(
                    "norms", [], [ModuleParameterMatch(class_name="LayerNorm", parameter_names=["weight"])]
                ),
                _optimizer_args("heads", [], [ModuleParameterMatch(class_name="Linear", parameter_names=["weight"])]),
                _optimizer_args(),
            ],
            ModelContainer([model]),
        )

    assert optimizers["norms"].param_names == ["block.norm.weight"]
    assert optimizers["heads"].param_names == ["block.linear.weight", "head.weight"]


class _Heads(nn.Module):
    # like the attention: the query, key and value projection is split in heads of head_dim rows
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.input_projection = nn.Linear(4, 4 * head_dim, bias=False)


class _TwoAttentions(nn.Module):
    def __init__(self, head_dims: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.first = _Heads(head_dims[0])
        self.second = _Heads(head_dims[1])


def _split_heads(**config) -> list:
    heads = ModuleParameterMatch(class_name="_Heads", parameter_names=["input_projection.weight"])
    return [
        _optimizer_args("heads", [], [heads], type="Muon", coefficient_type="simple", split_heads=True, **config),
        _optimizer_args(type="Adam"),
    ]


def test_split_heads_takes_the_head_dim_of_the_matched_modules() -> None:
    models = ModelContainer([_TwoAttentions()])
    optimizer_args_list = _split_heads()

    # 2 projections of 4 heads of 2 rows each, the FLOPs of the optimizer are the ones of its heads
    heads = Muon.Config(lr=0.01, coefficient_type="simple", split_heads=True).with_head_dim(2)
    expected = heads.get_num_flops([torch.Size([8, 4])] * 2)
    assert get_num_optimizer_flops(optimizer_args_list, models) == expected
    assert expected != Muon.Config(lr=0.01, coefficient_type="simple").get_num_flops([torch.Size([8, 4])] * 2)


def test_split_heads_needs_one_head_dim_of_the_matched_modules() -> None:
    with pytest.raises(AssertionError, match="have different head_dims"):
        get_num_optimizer_flops(_split_heads(), ModelContainer([_TwoAttentions(head_dims=(2, 1))]))


def test_split_heads_needs_the_parameters_matched_by_module_matches() -> None:
    # a parameter matched by a pattern has no module to take the head_dim from
    optimizer_args_list = [
        _optimizer_args("heads", ["first.*"], type="Muon", coefficient_type="simple", split_heads=True),
        _optimizer_args(type="Adam"),
    ]
    with pytest.raises(AssertionError, match="are matched by patterns"):
        get_num_optimizer_flops(optimizer_args_list, ModelContainer([_TwoAttentions()]))


def test_muon_with_split_heads_needs_the_head_dim() -> None:
    # built without get_optimizer_container, nothing sets the head_dim
    with pytest.raises(AssertionError, match="split_heads takes the head_dim"):
        Muon.Config(lr=0.01, coefficient_type="simple", split_heads=True)(params=[], param_names=[])
