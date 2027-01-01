import glob
import os
from typing import Any

import pytest
import torch.nn as nn

from trainstation.arguments import TrainingArgs, UnshardingArgs
from trainstation.modeling_utils import normalization
from trainstation.utils import load_yaml


_CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")
_ARGS_CLASS_BY_KEY = {"unsharded_path": UnshardingArgs, "model_args": TrainingArgs}


def _collect_configs():
    paths = sorted(glob.glob(os.path.join(_CONFIGS_DIR, "**", "*.yml"), recursive=True))
    result = []
    for path in paths:
        d = load_yaml(path)
        for key, cls in _ARGS_CLASS_BY_KEY.items():
            if key in d:
                rel = os.path.relpath(path, _CONFIGS_DIR)
                result.append(pytest.param(path, cls, id=rel))
                break
    return result


@pytest.mark.parametrize("config_path,args_class", _collect_configs())
def test_config_is_valid(config_path: str, args_class: type) -> None:
    args_class(**load_yaml(config_path))


def _get_normalization_classes() -> list[type]:
    return [
        value
        for value in vars(normalization).values()
        if isinstance(value, type)
        and issubclass(value, nn.Module)
        and issubclass(getattr(value, "Config", object), normalization.Normalization.Config)
    ]


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(_CONFIGS_DIR, "optimizers", "*.yml"))))
def test_no_weight_decay_covers_every_normalization(path: str) -> None:
    # module_matches compares the exact class name, every normalization (a subclass too) has to be listed
    (optimizer_args,) = [
        optimizer_args for optimizer_args in load_yaml(path) if optimizer_args["name"] == "no_weight_decay"
    ]
    class_names = {
        match["class_name"] for match in optimizer_args["module_matches"] if "weight" in match["parameter_names"]
    }

    normalization_classes = {cls.__name__ for cls in _get_normalization_classes()}
    assert normalization_classes == {"LayerNorm", "RMSNorm", "PNorm"}
    assert normalization_classes <= class_names
    assert optimizer_args["config"]["weight_decay"] == 0


# the scaling families of configs/scaling/hyperparams, every config of a family scales one thing of the smallest one
_SCALING_DIR = os.path.join(_CONFIGS_DIR, "scaling", "hyperparams")


def _get_scaling_configs(family: str) -> list[tuple[int, dict]]:
    """the configs of a scaling family, keyed by the number in their file name, from the smallest"""

    configs = [
        (int(os.path.basename(path).removesuffix(".yml")), load_yaml(path))
        for path in glob.glob(os.path.join(_SCALING_DIR, family, "*.yml"))
    ]
    return sorted(configs, key=lambda item: item[0])


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """the leaves of a config keyed by their dotted path (list items by index)"""

    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return {prefix: value}

    leaves = {f"{prefix}.__len__": len(value)} if isinstance(value, list) else {}
    for key, item in items:
        leaves.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    return leaves


def _get_differences(config: dict, other_config: dict) -> dict[str, tuple[Any, Any]]:
    """the leaves that differ between two configs (a missing leaf is None)"""

    leaves, other_leaves = _flatten(config), _flatten(other_config)
    return {
        path: (leaves.get(path), other_leaves.get(path))
        for path in sorted(leaves.keys() | other_leaves.keys())
        if leaves.get(path) != other_leaves.get(path)
    }


def _is_moe(block: dict) -> bool:
    return block["mlp_block"]["type"] == "MoE"


@pytest.mark.parametrize("family", ["depth-scaling", "width-scaling2", "sparsity-scaling"])
def test_scaling_families_have_several_configs(family: str) -> None:
    assert len(_get_scaling_configs(family)) > 1


def test_depth_scaling_only_changes_the_number_of_blocks() -> None:
    (_, base), *configs = _get_scaling_configs("depth-scaling")

    base_blocks = base["model_args"]["pretrained_config"]["blocks"]
    num_dense_blocks = sum(not _is_moe(block) for block in base_blocks)
    # the dense blocks first, then copies of a single MoE block
    moe_block = base_blocks[num_dense_blocks]
    assert base_blocks == base_blocks[:num_dense_blocks] + [moe_block] * (len(base_blocks) - num_dense_blocks)

    for num_blocks, config in configs:
        blocks = config["model_args"]["pretrained_config"]["blocks"]
        assert len(blocks) == num_blocks
        # the same dense blocks, more copies of the same MoE block
        assert blocks == base_blocks[:num_dense_blocks] + [moe_block] * (num_blocks - num_dense_blocks)

        # the rest is the same, the deeper models accumulate the gradients of smaller micro batches (the global batch
        # and the training are the same)
        differences = _get_differences(
            {**base, "model_args": {**base["model_args"], "pretrained_config": {}}},
            {**config, "model_args": {**config["model_args"], "pretrained_config": {}}},
        )
        assert set(differences) <= {"training_parameters.gradient_accumulation_steps"}, num_blocks
        assert (
            _get_differences(
                {**base["model_args"]["pretrained_config"], "blocks": None},
                {**config["model_args"]["pretrained_config"], "blocks": None},
            )
            == {}
        ), num_blocks


def test_width_scaling_only_scales_the_hidden_size() -> None:
    (base_width, base), *configs = _get_scaling_configs("width-scaling2")
    assert base["model_args"]["pretrained_config"]["embedding"]["embedding_dim"] == base_width

    for width, config in configs:
        assert config["model_args"]["pretrained_config"]["embedding"]["embedding_dim"] == width

        differences = _get_differences(base, config)
        assert differences, width

        # only the dimensions of the model change, every one scaled by the width (the hidden size and the widths of
        # the MLPs and the experts)
        for path, (base_value, value) in differences.items():
            assert path.startswith("model_args.pretrained_config."), path
            assert isinstance(base_value, int) and isinstance(value, int), path
            assert value * base_width == base_value * width, (path, base_value, value)


def test_sparsity_scaling_only_changes_the_number_of_experts() -> None:
    (base_sparsity, base), *configs = _get_scaling_configs("sparsity-scaling")

    def get_sparsities(config: dict) -> set[int]:
        # the number of experts of every MoE block over its experts per token
        return {
            block["mlp_block"]["router"]["out_features"] // block["mlp_block"]["num_experts_per_tok"]
            for block in config["model_args"]["pretrained_config"]["blocks"]
            if _is_moe(block)
        }

    assert get_sparsities(base) == {base_sparsity}

    for sparsity, config in configs:
        assert get_sparsities(config) == {sparsity}

        differences = _get_differences(base, config)
        assert differences, sparsity

        # only the number of experts of the MoE blocks (of the router and of the experts' weights)
        for path, (base_value, value) in differences.items():
            assert path.startswith("model_args.pretrained_config.blocks."), path
            assert path.endswith(("mlp_block.router.out_features", "projection.num_experts")), path
            assert value * base_sparsity == base_value * sparsity, (path, base_value, value)
