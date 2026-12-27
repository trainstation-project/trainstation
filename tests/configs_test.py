import glob
import os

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


# param groups of the optimizers of the matrices (the first optimizer), the norms go to the next optimizer
_MATRICES_ONLY_PARAM_GROUPS = ["muonw.yml", "muon-hyperball.yml"]


@pytest.mark.parametrize(
    "path",
    [
        path
        for path in sorted(glob.glob(os.path.join(_CONFIGS_DIR, "param-groups", "*.yml")))
        if os.path.basename(path) not in _MATRICES_ONLY_PARAM_GROUPS
    ],
)
def test_no_weight_decay_covers_every_normalization(path: str) -> None:
    # module_matches compares the exact class name, every normalization (a subclass too) has to be listed
    (group,) = [group for group in load_yaml(path) if group["name"] == "no_weight_decay"]
    class_names = {match["class_name"] for match in group["module_matches"] if "weight" in match["parameter_names"]}

    normalization_classes = {cls.__name__ for cls in _get_normalization_classes()}
    assert normalization_classes == {"LayerNorm", "RMSNorm", "PNorm"}
    assert normalization_classes <= class_names


@pytest.mark.parametrize("name", _MATRICES_ONLY_PARAM_GROUPS)
def test_matrices_only_param_groups_claim_no_normalization(name: str) -> None:
    # matched by module only, the norms and the biases are left to the next optimizer
    groups = load_yaml(os.path.join(_CONFIGS_DIR, "param-groups", name))
    normalization_classes = {cls.__name__ for cls in _get_normalization_classes()}

    for group in groups:
        assert "patterns" not in group
        for match in group["module_matches"]:
            assert match["class_name"] not in normalization_classes
            assert all(parameter_name.endswith(".weight") for parameter_name in match["parameter_names"])
