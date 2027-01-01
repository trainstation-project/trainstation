import copy
import glob
import json
import os

import pytest
import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import distribute_module

from tests.helpers import distribute_like_fsdp, single_rank_data_parallel_mesh
from trainstation.arguments import ModuleParameterMatch, OptimizerArgs
from trainstation.containers import ModelContainer
from trainstation.modeling_utils import RMSNorm, Transformer
from trainstation.optimization import OptimizerContainer, get_optimizer_container
from trainstation.optimization.optimizer import SGD, Adam, Muon, Optimizer
from trainstation.utils import load_yaml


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


class _Tail(nn.Module):
    # a second model (like the next pipeline stage) with parameter names of its own
    def __init__(self) -> None:
        super().__init__()
        self.tail = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(x)


_LR = 1e-3
_CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "optimizers")
_SNAPSHOTS_DIR = os.path.join(os.path.dirname(__file__), "optimizer_snapshots")


def _optimizer_args(
    name: str = "normal",
    patterns: list[str] = ("*",),
    module_matches: list[ModuleParameterMatch] = (),
    type: str = "SGD",
    **config,
) -> OptimizerArgs:
    return OptimizerArgs(
        name=name,
        patterns=list(patterns),
        module_matches=list(module_matches),
        config={"type": type, "lr": _LR, **config},
    )


def _param_names(optimizer: Optimizer) -> list[str]:
    return optimizer.param_names


def _two_optimizers() -> list[OptimizerArgs]:
    # SGD trains the weights and Adam the rest
    return [_optimizer_args("weights", ["*.weight"]), _optimizer_args(type="Adam")]


# building the optimizers


@pytest.mark.parametrize("optimizer_class", [Adam, SGD])
def test_one_optimizer_trains_every_parameter(optimizer_class: type) -> None:
    model = _Model()
    optimizers = get_optimizer_container([_optimizer_args(type=optimizer_class.__name__)], ModelContainer([model]))

    assert isinstance(optimizers, OptimizerContainer)
    assert list(optimizers.keys()) == ["normal"]

    optimizer = optimizers["normal"]
    assert isinstance(optimizer, optimizer_class)
    assert {id(param) for param in optimizer.params} == {id(param) for param in model.parameters()}
    assert optimizer.lr == _LR


def test_rejects_unknown_optimizer() -> None:
    with pytest.raises(ValueError, match=r"unexpected type \(Lion\)"):
        _optimizer_args(type="Lion")


def test_rejects_a_component_that_isnt_an_optimizer() -> None:
    with pytest.raises(ValueError, match=r"type \(RMSNorm\) is not a Optimizer.Config"):
        _optimizer_args(type=RMSNorm.__name__)


def test_every_optimizer_has_its_own_config() -> None:
    model = _Model()
    no_weight_decay = _optimizer_args("no_weight_decay", ["*.bias", "block.norm.*"], type="Adam", weight_decay=0)
    optimizers = get_optimizer_container(
        [no_weight_decay, _optimizer_args(type="Adam", weight_decay=0.1)], ModelContainer([model])
    )

    assert list(optimizers.keys()) == ["no_weight_decay", "normal"]
    assert optimizers["no_weight_decay"].config.weight_decay == 0
    assert optimizers["normal"].config.weight_decay == 0.1
    assert _param_names(optimizers["no_weight_decay"]) == [
        "block.linear.bias",
        "block.norm.bias",
        "block.norm.weight",
        "head.bias",
    ]
    assert _param_names(optimizers["normal"]) == ["block.linear.weight", "head.weight"]


def test_optimizer_container_trains_the_model() -> None:
    model = _Model()
    optimizers = get_optimizer_container(_two_optimizers(), ModelContainer([model]))
    before = [param.detach().clone() for param in model.parameters()]

    model(torch.ones(1, 2)).sum().backward()
    optimizers.step()

    assert all(not torch.equal(param, old) for param, old in zip(model.parameters(), before))


def test_optimizer_names_are_unique() -> None:
    with pytest.raises(AssertionError, match="the names of the optimizers should be unique"):
        get_optimizer_container([_optimizer_args(), _optimizer_args()], ModelContainer([_Model()]))


# claiming the parameters


def test_module_matches_select_params_by_module_class() -> None:
    layernorm = _optimizer_args(
        "layernorm",
        patterns=[],
        module_matches=[ModuleParameterMatch(class_name="LayerNorm", parameter_names=["weight", "bias"])],
    )
    optimizers = get_optimizer_container([layernorm, _optimizer_args()], ModelContainer([_Model()]))

    assert _param_names(optimizers["layernorm"]) == ["block.norm.bias", "block.norm.weight"]
    assert _param_names(optimizers["normal"]) == [
        "block.linear.bias",
        "block.linear.weight",
        "head.bias",
        "head.weight",
    ]


def test_optimizers_claim_params_in_list_order() -> None:
    # a catch-all first claims everything, the later optimizer claims nothing and is skipped
    head = _optimizer_args("head", ["head.*"])

    assert list(get_optimizer_container([_optimizer_args(), head], ModelContainer([_Model()])).keys()) == ["normal"]

    optimizers = get_optimizer_container([head, _optimizer_args()], ModelContainer([_Model()]))
    assert _param_names(optimizers["head"]) == ["head.bias", "head.weight"]


def test_unmatched_params_raise() -> None:
    with pytest.raises(ValueError, match=r"didn't match any optimizer.*\.bias"):
        get_optimizer_container(_two_optimizers()[:1], ModelContainer([_Model()]))


def test_frozen_params_arent_given_to_the_optimizers() -> None:
    model = _Model()
    model.block.linear.requires_grad_(False)

    # the frozen params don't need to be claimed
    optimizers = get_optimizer_container(
        [_optimizer_args("rest", ["block.norm.*", "head.*"])], ModelContainer([model])
    )
    assert _param_names(optimizers["rest"]) == ["block.norm.bias", "block.norm.weight", "head.bias", "head.weight"]


def test_module_matches_match_the_exact_class_name() -> None:
    # a subclass (PNorm of RMSNorm, LMHead of Embedding) isn't matched by its parent's name
    model = _get_transformer("none")
    rmsnorm = _optimizer_args("rmsnorm", [], [ModuleParameterMatch(class_name="RMSNorm", parameter_names=["weight"])])
    embedding = _optimizer_args(
        "embedding", [], [ModuleParameterMatch(class_name="Embedding", parameter_names=["weight"])]
    )
    optimizers = get_optimizer_container([rmsnorm, embedding, _optimizer_args()], ModelContainer([model]))

    assert _param_names(optimizers["rmsnorm"]) == ["blocks.1.sequence_mixer_norm.weight", "norm.weight"]
    assert _param_names(optimizers["embedding"]) == ["embedding.weight"]
    assert {"blocks.1.mlp_block_norm.weight", "lm_head.weight"} <= set(_param_names(optimizers["normal"]))


def test_module_matches_match_the_parameters_of_submodules() -> None:
    # the MoE's router.weight, not the weights of the MoE's other linears
    router = _optimizer_args("router", [], [ModuleParameterMatch(class_name="MoE", parameter_names=["router.weight"])])
    optimizers = get_optimizer_container([router, _optimizer_args()], ModelContainer([_get_transformer("none")]))

    assert _param_names(optimizers["router"]) == ["blocks.1.mlp_block.router.weight"]


def test_optimizers_have_the_canonical_parameter_names() -> None:
    # torch compile and activation checkpointing add segments to the parameter names, the model's state dict doesn't
    # have them
    model = _Model()
    model.block = checkpoint_wrapper(model.block)
    compiled_model = torch.compile(model)

    optimizers = get_optimizer_container([_optimizer_args()], ModelContainer([compiled_model]))

    assert _param_names(optimizers["normal"]) == sorted(model.state_dict().keys())
    assert "_orig_mod.block._checkpoint_wrapped_module.linear.weight" in dict(compiled_model.named_parameters())


# multiple models


def test_an_optimizer_trains_its_parameters_of_every_model() -> None:
    models = ModelContainer([_Model(), _Tail()])
    optimizers = get_optimizer_container(_two_optimizers(), models)

    assert list(optimizers.keys()) == ["weights", "normal"]
    assert _param_names(optimizers["weights"]) == [
        "block.linear.weight",
        "block.norm.weight",
        "head.weight",
        "tail.weight",
    ]
    assert _param_names(optimizers["normal"]) == ["block.linear.bias", "block.norm.bias", "head.bias", "tail.bias"]


def test_parameter_names_are_unique_across_the_models() -> None:
    with pytest.raises(AssertionError, match=r"unique across the models \(block\.linear\.weight\)"):
        get_optimizer_container([_optimizer_args()], ModelContainer([_Model(), _Model()]))


# state dict


def _train_step(models: ModelContainer, optimizers: OptimizerContainer) -> None:
    for model in models:
        model(torch.ones(1, 2)).sum().backward()

    optimizers.step()
    optimizers.zero_grad()


def test_optimizer_container_state_dict_round_trip() -> None:
    torch.manual_seed(0)
    models = ModelContainer([_Model()])
    optimizers = get_optimizer_container(_two_optimizers(), models)
    _train_step(models, optimizers)

    # copied, like a save to disk (the state dict holds the optimizers' own state tensors)
    state_dict = copy.deepcopy(optimizers.state_dict())

    # flattened and keyed by the parameter names, the optimizers don't collide
    assert state_dict["lr.block.linear.weight"] == _LR
    assert "state.head.bias.exp_avg" in state_dict
    assert "state.head.bias.step" in state_dict

    new_models = ModelContainer([_Model()])
    new_models.load_state_dict(models.state_dict())
    new_optimizers = get_optimizer_container(_two_optimizers(), new_models)
    new_optimizers.load_state_dict(state_dict)

    for optimizer, new_optimizer in zip(optimizers, new_optimizers):
        for param, new_param in zip(optimizer.params, new_optimizer.params):
            for key, value in optimizer.state[param].items():
                assert torch.equal(value, new_optimizer.state[new_param][key]), key

    # the same next step
    _train_step(models, optimizers)
    _train_step(new_models, new_optimizers)

    for model, new_model in zip(models, new_models):
        for param, new_param in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(param, new_param)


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


# Muon


def _distribute_parameters(model: nn.Module, mesh: DeviceMesh) -> nn.Module:
    """the parameters as DTensors like FSDP's (Muon needs DTensor parameters)"""

    def partition(name: str, module: nn.Module, mesh: DeviceMesh) -> None:
        for param_name, param in list(module.named_parameters(recurse=False)):
            module.register_parameter(param_name, nn.Parameter(distribute_like_fsdp(param.detach(), mesh)))

    return distribute_module(model, mesh, partition)


def test_muon_trains_the_matrices_and_adam_the_rest() -> None:
    with single_rank_data_parallel_mesh() as mesh:
        model = _distribute_parameters(_Model(), mesh)
        matrices = _optimizer_args(
            "muon",
            [],
            [ModuleParameterMatch(class_name="Linear", parameter_names=["weight"])],
            type="Muon",
            coefficient_type="quintic",
        )
        optimizers = get_optimizer_container([matrices, _optimizer_args(type="Adam")], ModelContainer([model]))

        assert [type(optimizer) for optimizer in optimizers] == [Muon, Adam]
        assert _param_names(optimizers["muon"]) == ["block.linear.weight", "head.weight"]

        # every parameter of Muon needs a gradient
        for param in model.parameters():
            param.grad = torch.ones_like(param)

        before = [param.full_tensor().clone() for param in model.parameters()]
        optimizers.step()

        assert all(
            not torch.equal(param.full_tensor(), old) for param, old in zip(model.parameters(), before)
        ), "every parameter should be updated"


# the shipped optimizers configs

_HIDDEN_SIZE = 16


def _attention(bias: bool) -> dict:
    return {
        "input_projection": {"in_features": _HIDDEN_SIZE, "out_features": 2 * _HIDDEN_SIZE, "bias": bias},
        "output_projection": {"in_features": _HIDDEN_SIZE, "out_features": _HIDDEN_SIZE, "bias": bias},
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": _HIDDEN_SIZE // 4,
        "use_rope": False,
    }


def _mlp(bias: bool) -> dict:
    return {
        "type": "MLP",
        "up_projection": {"in_features": _HIDDEN_SIZE, "out_features": 4 * _HIDDEN_SIZE, "bias": bias},
        "down_projection": {"in_features": 2 * _HIDDEN_SIZE, "out_features": _HIDDEN_SIZE, "bias": bias},
        "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
    }


# one of every module the optimizers configs match: LayerNorm, RMSNorm and PNorm, linears with and without biases,
# an MLP, a MoE (router, experts and shared expert), a learned position embedding and an untied LM head
_MODEL_CONFIG = {
    "embedding": {"num_embeddings": 32, "embedding_dim": _HIDDEN_SIZE},
    "position_embedding": {
        "type": "LearnedPositionEmbedding",
        "max_position_embeddings": 64,
        "embedding_dim": _HIDDEN_SIZE,
    },
    "blocks": [
        {
            "sequence_mixer_norm": {"type": "LayerNorm", "normalized_shape": _HIDDEN_SIZE},
            "sequence_mixer": _attention(bias=True),
            "mlp_block_norm": {"type": "LayerNorm", "normalized_shape": _HIDDEN_SIZE},
            "mlp_block": _mlp(bias=True),
        },
        {
            "sequence_mixer_norm": {"type": "RMSNorm", "normalized_shape": _HIDDEN_SIZE},
            "sequence_mixer": _attention(bias=False),
            "mlp_block_norm": {"type": "PNorm", "normalized_shape": _HIDDEN_SIZE, "p": 2},
            "mlp_block": {
                "type": "MoE",
                "router": {"in_features": _HIDDEN_SIZE, "out_features": 4, "bias": False},
                "up_projection": {"num_experts": 4, "in_features": _HIDDEN_SIZE, "out_features": 2 * _HIDDEN_SIZE},
                "down_projection": {"num_experts": 4, "in_features": _HIDDEN_SIZE, "out_features": _HIDDEN_SIZE},
                "shared_expert": _mlp(bias=False),
                "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
                "num_experts_per_tok": 2,
                "load_balancer": {"type": "SwitchLossLoadBalancer"},
            },
        },
    ],
    "norm": {"type": "RMSNorm", "normalized_shape": _HIDDEN_SIZE},
    "lm_head": {"num_embeddings": 32, "embedding_dim": _HIDDEN_SIZE},
    "m_width": 4,
}


def _get_transformer(wrapper: str, mesh: DeviceMesh | None = None) -> nn.Module:
    torch.manual_seed(0)
    model = Transformer.Config(**_MODEL_CONFIG)()

    if mesh is not None:
        model = _distribute_parameters(model, mesh)

    # torch compile and activation checkpointing add segments to the parameter names, the optimizers are the same
    if wrapper in ["activation_checkpointing", "activation_checkpointing_and_torch_compile"]:
        for i, block in enumerate(model.blocks):
            model.blocks[i] = checkpoint_wrapper(block)

    if wrapper in ["torch_compile", "activation_checkpointing_and_torch_compile"]:
        model = torch.compile(model)

    return model


def _get_optimizers_of_the_config(name: str, wrapper: str) -> dict[str, dict]:
    """the config (the defaults of the optimizer included) and the (canonical) parameter names of every optimizer of
    configs/optimizers/<name>.yml"""

    optimizer_args_list = [OptimizerArgs(**args) for args in load_yaml(os.path.join(_CONFIGS_DIR, f"{name}.yml"))]
    with single_rank_data_parallel_mesh() as mesh:
        model = _get_transformer(wrapper, mesh)
        optimizers = get_optimizer_container(optimizer_args_list, ModelContainer([model]))

    # like the JSON snapshot
    return {
        name: {"config": json.loads(json.dumps(optimizer.config.to_dict())), "params": optimizer.param_names}
        for name, optimizer in optimizers.items()
    }


_OPTIMIZER_CONFIG_NAMES = [
    os.path.basename(path).removesuffix(".yml") for path in sorted(glob.glob(os.path.join(_CONFIGS_DIR, "*.yml")))
]


@pytest.mark.parametrize(
    "wrapper", ["none", "torch_compile", "activation_checkpointing", "activation_checkpointing_and_torch_compile"]
)
@pytest.mark.parametrize("name", _OPTIMIZER_CONFIG_NAMES)
def test_optimizers_of_the_configs(name: str, wrapper: str) -> None:
    # a change of a config or of the matching has to update the snapshot
    with open(os.path.join(_SNAPSHOTS_DIR, f"{name}.json")) as f:
        assert _get_optimizers_of_the_config(name, wrapper) == json.load(f)


@pytest.mark.parametrize("name,muon_class", [("muon", Muon), ("muon-hyperball", Muon)])
def test_the_muon_configs_train_every_parameter(name: str, muon_class: type) -> None:
    # Adam trains the norms, the biases, the embeddings and the router, Muon the heads of the attention, the experts
    # (batched_tensors) and the other matrices of the blocks
    optimizer_args_list = load_yaml(os.path.join(_CONFIGS_DIR, f"{name}.yml"))

    with single_rank_data_parallel_mesh() as mesh:
        model = _distribute_parameters(_get_transformer("none"), mesh)
        optimizers = get_optimizer_container(
            [OptimizerArgs(**optimizer_args) for optimizer_args in optimizer_args_list], ModelContainer([model])
        )

        assert [type(optimizer) for optimizer in optimizers] == [Adam, Adam, muon_class, muon_class, muon_class]
        assert all(
            name.endswith("sequence_mixer.input_projection.weight")
            for name in _param_names(optimizers["attention_heads"])
        )
        # split_heads takes the head_dim of the attention of the toy transformer
        assert optimizers["attention_heads"].config.head_dim == _HIDDEN_SIZE // 4
        assert all(param.ndim == 3 for param in optimizers["experts"].params)
        assert all(
            param.ndim == 2
            for optimizer in list(optimizers)[2:]
            if optimizer is not optimizers["experts"]
            for param in optimizer.params
        )

        for param in model.parameters():
            param.grad = torch.randn_like(param)

        before = [param.full_tensor().clone() for param in model.parameters()]
        optimizers.step()

        assert all(not torch.equal(param.full_tensor(), old) for param, old in zip(model.parameters(), before))
