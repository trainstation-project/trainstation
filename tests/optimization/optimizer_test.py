import copy

import pytest
import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import distribute_module

from tests.helpers import distribute_like_fsdp, get_toy_transformer, single_rank_data_parallel_mesh
from trainstation.arguments import ModuleParameterMatch, OptimizerArgs, ParamsGroup
from trainstation.containers import ModelContainer
from trainstation.modeling_utils import RMSNorm, SoftmaxAttention
from trainstation.optimization import (
    OptimizerContainer,
    ParamsGroupsContainer,
    get_optimizer_container,
    get_param_groups_list,
)
from trainstation.optimization.optimizer import SGD, AdamHyperball, AdamW, MuonHyperball, MuonW


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.norm = nn.LayerNorm(2)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = _Block()
        self.head = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.block.norm(self.block.linear(x)))


_CATCH_ALL = ParamsGroup(name="normal", patterns=["*"])
_LR = 1e-3


def _optimizer_args(param_groups: list[ParamsGroup] = (_CATCH_ALL,), type: str = "SGD", **config) -> OptimizerArgs:
    return OptimizerArgs(config={"type": type, "lr": _LR, **config}, param_groups=list(param_groups))


def _param_ids(group: dict) -> set[int]:
    return {id(param) for param in group["params"]}


def _param_names(model: nn.Module, *optimizer_args: OptimizerArgs) -> list[dict[str, list[str]]]:
    (params_groups_list,) = get_param_groups_list(ModelContainer([model]), list(optimizer_args))
    return [params_groups.get_param_names() for params_groups in params_groups_list]


# single optimizer


@pytest.mark.parametrize("optimizer_class", [AdamW, SGD])
def test_one_optimizer_per_model(optimizer_class: type) -> None:
    models = ModelContainer([_Model(), _Model()])
    optimizers = get_optimizer_container([_optimizer_args(type=optimizer_class.__name__)], models)

    assert isinstance(optimizers, OptimizerContainer)
    assert len(optimizers) == 2

    for model, optimizer in zip(models, optimizers):
        assert isinstance(optimizer, optimizer_class)
        assert len(optimizer.param_groups) == 1
        assert _param_ids(optimizer.param_groups[0]) == {id(p) for p in model.parameters()}
        assert optimizer.param_groups[0]["lr"] == _LR


def test_rejects_unknown_optimizer() -> None:
    with pytest.raises(ValueError, match=r"unexpected type \(Lion\)"):
        get_optimizer_container([_optimizer_args(type="Lion")], ModelContainer([_Model()]))


def test_rejects_a_component_that_isnt_an_optimizer() -> None:
    with pytest.raises(ValueError, match=r"type \(RMSNorm\) is not a Optimizer.Config"):
        get_optimizer_container([_optimizer_args(type=RMSNorm.__name__)], ModelContainer([_Model()]))


def test_params_group_kwargs_are_passed_to_the_optimizer() -> None:
    model = _Model()
    no_weight_decay = ParamsGroup(
        name="no_weight_decay", patterns=["*.bias", "block.norm.*"], params_group_kwargs={"weight_decay": 0}
    )
    (optimizer,) = get_optimizer_container(
        [_optimizer_args([no_weight_decay, _CATCH_ALL], type="AdamW", weight_decay=0.1)],
        ModelContainer([model]),
    )

    no_wd, normal = optimizer.param_groups
    assert no_wd["weight_decay"] == 0
    assert normal["weight_decay"] == 0.1
    assert _param_ids(no_wd) == {
        id(model.block.linear.bias),
        id(model.block.norm.weight),
        id(model.block.norm.bias),
        id(model.head.bias),
    }
    assert _param_ids(normal) == {id(model.block.linear.weight), id(model.head.weight)}


def test_lr_multiplier_divides_by_m_width() -> None:
    model = _Model()
    model.config = type("Config", (), {"m_width": 4})()
    group = ParamsGroup(name="normal", patterns=["*"], params_group_kwargs={"lr_multiplier_method": "1 / m_width"})

    (optimizer,) = get_optimizer_container([_optimizer_args([group])], ModelContainer([model]))

    assert optimizer.param_groups[0]["lr"] == pytest.approx(_LR / 4)
    assert "lr_multiplier_method" not in optimizer.param_groups[0]


def test_optimizer_container_trains_the_model() -> None:
    model = _Model()
    (optimizer,) = get_optimizer_container([_optimizer_args()], ModelContainer([model]))
    before = model.head.weight.detach().clone()

    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()

    assert not torch.equal(model.head.weight, before)


# params groups given to the optimizers


def test_empty_groups_are_dropped() -> None:
    nothing = ParamsGroup(name="nothing", patterns=["does_not_exist"])
    (optimizer,) = get_optimizer_container([_optimizer_args([nothing, _CATCH_ALL])], ModelContainer([_Model()]))

    assert len(optimizer.param_groups) == 1


def test_frozen_params_arent_given_to_the_optimizers() -> None:
    model = _Model()
    model.block.linear.requires_grad_(False)

    # the frozen params don't need to match a group
    assert _param_names(model, _optimizer_args([ParamsGroup(name="rest", patterns=["block.norm.*", "head.*"])])) == [
        {"rest": ["block.norm.bias", "block.norm.weight", "head.bias", "head.weight"]}
    ]

    (optimizer,) = get_optimizer_container([_optimizer_args()], ModelContainer([model]))
    assert _param_ids(optimizer.param_groups[0]) == {id(p) for p in model.parameters() if p.requires_grad}


# multiple optimizers


def _two_optimizers() -> list[OptimizerArgs]:
    matrices = ParamsGroup(name="matrices", patterns=["*.weight"])
    return [_optimizer_args([matrices], type="SGD"), _optimizer_args(type="AdamW")]


def test_multiple_optimizers_split_the_parameters() -> None:
    model = _Model()
    sgd, adamw = get_optimizer_container(_two_optimizers(), ModelContainer([model]))

    assert isinstance(sgd, SGD)
    assert isinstance(adamw, AdamW)
    assert _param_ids(sgd.param_groups[0]) == {
        id(model.block.linear.weight),
        id(model.block.norm.weight),
        id(model.head.weight),
    }
    assert _param_ids(adamw.param_groups[0]) == {
        id(model.block.linear.bias),
        id(model.block.norm.bias),
        id(model.head.bias),
    }


def test_multiple_optimizers_for_multiple_models_are_ordered_by_model() -> None:
    models = ModelContainer([_Model(), _Model()])
    optimizers = get_optimizer_container(_two_optimizers(), models)

    assert [type(optimizer) for optimizer in optimizers] == [SGD, AdamW, SGD, AdamW]
    assert optimizers[2].param_groups[0]["params"][0] is models[1].block.linear.weight


def test_optimizer_without_params_is_skipped() -> None:
    # e.g. an optimizer that only owns parameters living on a different pipeline stage
    embeddings = ParamsGroup(name="embeddings", patterns=["embedding.*"])
    optimizers = get_optimizer_container(
        [_optimizer_args([embeddings], type="SGD"), _optimizer_args(type="AdamW")],
        ModelContainer([_Model()]),
    )

    assert [type(optimizer) for optimizer in optimizers] == [AdamW]


# state dict


def _train_step(models: ModelContainer, optimizers: OptimizerContainer) -> None:
    for model in models:
        model(torch.ones(1, 2)).sum().backward()

    optimizers.step()
    optimizers.zero_grad()


def test_optimizer_container_state_dict_round_trip_with_multiple_optimizers_per_model() -> None:
    torch.manual_seed(0)
    models = ModelContainer([_Model()])
    optimizers = get_optimizer_container(_two_optimizers(), models)
    _train_step(models, optimizers)

    # copied, like a save to disk (the state dict holds the optimizers' own state tensors)
    state_dict = copy.deepcopy(optimizers.state_dict())

    # flattened and keyed by the parameter names, the 2 optimizers of a model don't collide
    assert "param_groups.block.linear.weight.lr" in state_dict
    assert "state.head.bias.exp_avg" in state_dict
    assert "state.head.bias.step" in state_dict

    new_models = ModelContainer([_Model()])
    new_models.load_state_dict(models.state_dict())
    new_optimizers = get_optimizer_container(_two_optimizers(), new_models)
    new_optimizers.load_state_dict(state_dict)

    for optimizer, new_optimizer in zip(optimizers, new_optimizers):
        for param, new_param in zip(optimizer.param_groups[0]["params"], new_optimizer.param_groups[0]["params"]):
            for key, value in optimizer.state[param].items():
                assert torch.equal(value, new_optimizer.state[new_param][key]), key

    # the same next step
    _train_step(models, optimizers)
    _train_step(new_models, new_optimizers)

    for model, new_model in zip(models, new_models):
        for param, new_param in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(param, new_param)


def test_param_groups_have_the_canonical_parameter_names() -> None:
    # torch compile and activation checkpointing add segments to the parameter names, the model's state dict doesn't
    # have them
    model = _Model()
    model.block = checkpoint_wrapper(model.block)
    compiled_model = torch.compile(model)

    (optimizer,) = get_optimizer_container([_optimizer_args()], ModelContainer([compiled_model]))

    assert optimizer.param_groups[0]["param_names"] == sorted(model.state_dict().keys())
    assert "_orig_mod.block._checkpoint_wrapped_module.linear.weight" in dict(compiled_model.named_parameters())


def test_optimizer_container_state_dict_before_the_first_step() -> None:
    model = _Model()
    initial = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizers = get_optimizer_container(_two_optimizers(), ModelContainer([model]))

    state_dict = optimizers.state_dict()

    # the state is created without changing the parameters, Adam's first real update is still step 1
    assert all(torch.equal(param, initial[name]) for name, param in model.named_parameters())
    assert state_dict["state.head.bias.step"] == 0
    assert torch.equal(state_dict["state.head.bias.exp_avg"], torch.zeros(1))
    assert all(param.grad is None for param in model.parameters())


def _distribute_parameters(model: nn.Module, mesh: DeviceMesh) -> nn.Module:
    """the parameters as DTensors like FSDP's (MuonW needs DTensor parameters)"""

    def partition(name: str, module: nn.Module, mesh: DeviceMesh) -> None:
        for param_name, param in list(module.named_parameters(recurse=False)):
            module.register_parameter(param_name, nn.Parameter(distribute_like_fsdp(param.detach(), mesh)))

    return distribute_module(model, mesh, partition)


def test_muon_trains_the_matrices_and_adamw_the_rest() -> None:
    with single_rank_data_parallel_mesh() as mesh:
        model = _distribute_parameters(_Model(), mesh)
        matrices = ParamsGroup(
            name="muon", module_matches=[ModuleParameterMatch(class_name="Linear", parameter_names=["weight"])]
        )
        optimizers = get_optimizer_container(
            [_optimizer_args([matrices], type="MuonW"), _optimizer_args(type="AdamW")], ModelContainer([model])
        )

        assert [type(optimizer) for optimizer in optimizers] == [MuonW, AdamW]
        assert _param_ids(optimizers[0].param_groups[0]) == {id(model.block.linear.weight), id(model.head.weight)}

        # every parameter of MuonW needs a gradient
        for param in model.parameters():
            param.grad = torch.ones_like(param)

        before = [param.full_tensor().clone() for param in model.parameters()]
        optimizers.step()

        assert all(
            not torch.equal(param.full_tensor(), old) for param, old in zip(model.parameters(), before)
        ), "every parameter should be updated"


def test_muon_and_adamw_param_groups_configs() -> None:
    # MuonW trains the matrices of the blocks (the heads of the attention split) and AdamW the rest, like the example of
    # configs/param-groups/muonw.yml
    with single_rank_data_parallel_mesh() as mesh:
        model = _distribute_parameters(get_toy_transformer(64), mesh)
        muon, adamw = get_optimizer_container(
            [
                OptimizerArgs(param_groups="configs/param-groups/muonw.yml", config={"type": "MuonW", "lr": _LR}),
                OptimizerArgs(
                    param_groups="configs/param-groups/adamw-normal.yml", config={"type": "AdamW", "lr": _LR}
                ),
            ],
            ModelContainer([model]),
        )

    assert isinstance(muon, MuonW) and isinstance(adamw, AdamW)

    heads, matrices = muon.param_groups
    assert heads["head_dim"] == 4
    assert all(name.endswith("sequence_mixer.input_projection.weight") for name in heads["param_names"])
    assert all(param.ndim == 2 for param in matrices["params"])
    assert all(
        param.ndim == 1 or "embedding" in name
        for group in adamw.param_groups
        for name, param in zip(group["param_names"], group["params"])
    )


def test_muon_hyperball_and_adam_hyperball_param_groups_configs() -> None:
    # MuonHyperball trains the matrices of the blocks (the heads of the attention split) and AdamHyperball the rest, like
    # the example of configs/param-groups/muon-hyperball.yml
    with single_rank_data_parallel_mesh() as mesh:
        model = _distribute_parameters(get_toy_transformer(64), mesh)
        muon_hyperball, adam_hyperball = get_optimizer_container(
            [
                OptimizerArgs(
                    param_groups="configs/param-groups/muon-hyperball.yml", config={"type": "MuonHyperball", "lr": _LR}
                ),
                OptimizerArgs(
                    param_groups="configs/param-groups/adam-hyperball.yml", config={"type": "AdamHyperball", "lr": _LR}
                ),
            ],
            ModelContainer([model]),
        )

    assert isinstance(muon_hyperball, MuonHyperball) and isinstance(adam_hyperball, AdamHyperball)

    heads, matrices = muon_hyperball.param_groups
    assert heads["head_dim"] == 4
    assert all(name.endswith("sequence_mixer.input_projection.weight") for name in heads["param_names"])
    assert all(param.ndim == 2 for param in matrices["params"])
    assert all(
        param.ndim == 1 or "embedding" in name
        for group in adam_hyperball.param_groups
        for name, param in zip(group["param_names"], group["params"])
    )


def _attention(attention_gate: bool = False) -> SoftmaxAttention:
    # 2 query heads and 1 key and value head of size 2 (and a gate of size 2 for every query head)
    return SoftmaxAttention.Config(
        input_projection={"in_features": 4, "out_features": 12 if attention_gate else 8},
        output_projection={"in_features": 4, "out_features": 4},
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        attention_gate=attention_gate,
    )()


def _attention_group(*parameter_names: str, split_heads: bool = True) -> ParamsGroup:
    return ParamsGroup(
        name="heads",
        module_matches=[ModuleParameterMatch(class_name="SoftmaxAttention", parameter_names=list(parameter_names))],
        params_group_kwargs={"split_heads": True} if split_heads else {},
    )


def test_split_heads_infers_the_head_dim() -> None:
    with single_rank_data_parallel_mesh() as mesh:
        attention = _distribute_parameters(_attention(), mesh)
        optimizers = get_optimizer_container(
            [
                _optimizer_args([_attention_group("input_projection.weight")], type="MuonW"),
                _optimizer_args(type="AdamW"),
            ],
            ModelContainer([attention]),
        )

    assert optimizers[0].param_groups[0]["head_dim"] == 2
    assert "split_heads" not in optimizers[0].param_groups[0]
    # the catch-all group doesn't split heads
    assert "head_dim" not in optimizers[1].param_groups[0]


def test_heads_are_not_split_by_default() -> None:
    with single_rank_data_parallel_mesh() as mesh:
        attention = _distribute_parameters(_attention(), mesh)
        optimizers = get_optimizer_container(
            [
                _optimizer_args([_attention_group("input_projection.weight", split_heads=False)], type="MuonW"),
                _optimizer_args(),
            ],
            ModelContainer([attention]),
        )

    assert "head_dim" not in optimizers[0].param_groups[0]


def test_gated_attention_splits_the_query_key_value_and_gate_in_heads() -> None:
    with single_rank_data_parallel_mesh() as mesh:
        attention = _distribute_parameters(_attention(attention_gate=True), mesh)
        optimizers = get_optimizer_container(
            [_optimizer_args([_attention_group("input_projection.weight")], type="MuonW"), _optimizer_args()],
            ModelContainer([attention]),
        )

    assert optimizers[0].param_groups[0]["head_dim"] == 2


def test_only_the_query_key_value_projection_is_split_in_heads() -> None:
    # the output projection is per head along its columns, it can't be in a group that is split in heads
    group = _attention_group("input_projection.weight", "output_projection.weight")

    with pytest.raises(AssertionError, match="only the query, key and value projections"):
        get_param_groups_list(ModelContainer([_attention()]), [_optimizer_args([group]), _optimizer_args()])


def test_split_heads_needs_the_attention_in_module_matches() -> None:
    group = ParamsGroup(name="heads", patterns=["input_projection.weight"], params_group_kwargs={"split_heads": True})

    with pytest.raises(AssertionError, match="should match the attention"):
        get_param_groups_list(ModelContainer([_attention()]), [_optimizer_args([group]), _optimizer_args()])
