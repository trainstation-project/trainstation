import json
import os

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from tests.optimization.optimizer_test import _CATCH_ALL, _Model, _optimizer_args, _param_names, _two_optimizers
from trainstation.arguments import ModuleParameterMatch, OptimizerArgs, ParamsGroup
from trainstation.containers import ModelContainer
from trainstation.modeling_utils import Transformer
from trainstation.optimization import ParamsGroupsContainer, get_optimizer_container, get_param_groups_list


_PARAM_GROUPS_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "param-groups")
_SNAPSHOTS_DIR = os.path.join(os.path.dirname(__file__), "params_group_snapshots")
_LR = 1e-3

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


# one of every module the param groups configs match: LayerNorm, RMSNorm and PNorm, linears with and without biases,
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


def _get_model(wrapper: str) -> torch.nn.Module:
    torch.manual_seed(0)
    model = Transformer.Config(**_MODEL_CONFIG)()

    # torch compile and activation checkpointing add segments to the parameter names, the groups are the same
    if wrapper in ["activation_checkpointing", "activation_checkpointing_and_torch_compile"]:
        for i, block in enumerate(model.blocks):
            model.blocks[i] = checkpoint_wrapper(block)

    if wrapper in ["torch_compile", "activation_checkpointing_and_torch_compile"]:
        model = torch.compile(model)

    return model


def _get_param_groups(model: torch.nn.Module, path: str, optimizer_config: dict) -> dict[str, dict]:
    """name -> every argument of the optimizer's param group (the optimizer's defaults included) and the (canonical)
    parameter names of every params group"""

    optimizer_args = OptimizerArgs(param_groups=path, config={"lr": _LR, **optimizer_config})
    ((params_groups,),) = get_param_groups_list(ModelContainer([model]), [optimizer_args])
    (optimizer,) = get_optimizer_container([optimizer_args], ModelContainer([model]))

    result = {}
    for params_group, param_group in zip(params_groups, optimizer.param_groups):
        kwargs = {key: value for key, value in param_group.items() if key not in ["params", "param_names"]}
        # like the JSON snapshot (the betas are a list)
        kwargs = json.loads(json.dumps(kwargs))
        result[params_group.name] = {"kwargs": kwargs, "params": param_group["param_names"]}

    return result


# the shipped param groups configs


@pytest.mark.parametrize(
    "wrapper", ["none", "torch_compile", "activation_checkpointing", "activation_checkpointing_and_torch_compile"]
)
@pytest.mark.parametrize(
    "name,optimizer_config",
    [
        ("adamw-normal", {"type": "AdamW"}),
        ("adamw-mup", {"type": "AdamW", "weight_decay": 0.1}),
        ("adam-hyperball", {"type": "AdamHyperball"}),
    ],
)
def test_params_groups_of_the_configs(name: str, optimizer_config: dict, wrapper: str) -> None:
    # every parameter of every group of configs/param-groups/<name>.yml, a change of a config or of the matching has
    # to update the snapshot
    param_groups = _get_param_groups(
        _get_model(wrapper), os.path.join(_PARAM_GROUPS_CONFIG_DIR, f"{name}.yml"), optimizer_config
    )

    with open(os.path.join(_SNAPSHOTS_DIR, f"{name}.json")) as f:
        assert param_groups == json.load(f)


# matching the parameters


def test_module_matches_select_params_by_module_class() -> None:
    layernorm = ParamsGroup(
        name="layernorm",
        module_matches=[ModuleParameterMatch(class_name="LayerNorm", parameter_names=["weight", "bias"])],
    )

    assert _param_names(_Model(), _optimizer_args([layernorm, _CATCH_ALL])) == [
        {
            "layernorm": ["block.norm.bias", "block.norm.weight"],
            "normal": ["block.linear.bias", "block.linear.weight", "head.bias", "head.weight"],
        }
    ]


def test_groups_claim_params_in_list_order() -> None:
    # a catch-all first claims everything, leaving later groups empty (and dropped)
    head = ParamsGroup(name="head", patterns=["head.*"])

    assert list(_param_names(_Model(), _optimizer_args([_CATCH_ALL, head]))[0]) == ["normal"]
    assert _param_names(_Model(), _optimizer_args([head, _CATCH_ALL]))[0]["head"] == ["head.bias", "head.weight"]


def test_unmatched_params_raise() -> None:
    with pytest.raises(ValueError, match="didn't match any params group"):
        _param_names(_Model(), _optimizer_args([ParamsGroup(name="head", patterns=["head.*"])]))


def test_params_groups_container_behaves_like_a_list() -> None:
    (params_groups_list,) = get_param_groups_list(
        ModelContainer([_Model()]), [_optimizer_args([ParamsGroup(name="head", patterns=["head.*"]), _CATCH_ALL])]
    )
    (params_groups,) = params_groups_list

    assert isinstance(params_groups, ParamsGroupsContainer)
    assert len(params_groups) == 2
    assert [group.name for group in params_groups] == ["head", "normal"]
    assert params_groups[0].get_param_names() == ["head.bias", "head.weight"]


def test_earlier_optimizer_claims_params_first() -> None:
    # the second optimizer's catch-all never sees what the first one claimed
    names = _param_names(_Model(), *_two_optimizers())

    assert names[0] == {"matrices": ["block.linear.weight", "block.norm.weight", "head.weight"]}
    assert names[1] == {"normal": ["block.linear.bias", "block.norm.bias", "head.bias"]}


def test_params_unmatched_by_every_optimizer_raise() -> None:
    with pytest.raises(ValueError, match=r"didn't match any params group.*\.bias"):
        _param_names(_Model(), _two_optimizers()[0])


def test_module_matches_match_the_exact_class_name() -> None:
    # a subclass (PNorm of RMSNorm, LMHead of Embedding) isn't matched by its parent's name
    model = _get_model("none")
    rmsnorm = ParamsGroup(
        name="rmsnorm", module_matches=[ModuleParameterMatch(class_name="RMSNorm", parameter_names=["weight"])]
    )
    embedding = ParamsGroup(
        name="embedding", module_matches=[ModuleParameterMatch(class_name="Embedding", parameter_names=["weight"])]
    )

    (names,) = _param_names(model, _optimizer_args([rmsnorm, embedding, _CATCH_ALL]))

    assert names["rmsnorm"] == ["blocks.1.sequence_mixer_norm.weight", "norm.weight"]
    assert names["embedding"] == ["embedding.weight"]
    assert {"blocks.1.mlp_block_norm.weight", "lm_head.weight"} <= set(names["normal"])


def test_module_matches_match_the_parameters_of_submodules() -> None:
    # the MoE's router.weight, not the weights of the MoE's other linears
    router = ParamsGroup(
        name="router", module_matches=[ModuleParameterMatch(class_name="MoE", parameter_names=["router.weight"])]
    )

    (names,) = _param_names(_get_model("none"), _optimizer_args([router, _CATCH_ALL]))
    assert names["router"] == ["blocks.1.mlp_block.router.weight"]
