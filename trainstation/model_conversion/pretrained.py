import glob
import os

import torch
import yaml

from trainstation.packages import is_safetensors_available
from trainstation.utils import load_yaml


if is_safetensors_available():
    from safetensors.torch import load_file, save_file


_CONFIG_NAME = "config.yml"
_MODEL_NAME = "model.safetensors"


def save_pretrained(path: str, config: dict, state_dict: dict[str, torch.Tensor]) -> None:
    """saves a model as a directory with `config.yml` (the model config, what `model_args.pretrained_config` takes)
    and `model.safetensors` (the state dict of the model)

    Args:
        path (str): directory to save to
        config (dict): model config, with the `model_type` key
        state_dict (dict[str, torch.Tensor]): state dict of the model
    """

    os.makedirs(path, exist_ok=True)

    with open(os.path.join(path, _CONFIG_NAME), "w") as f:
        yaml.dump(config, f, indent=2)

    # safetensors can't save tensors sharing memory (like a tied LM head) or views
    save_file({name: tensor.contiguous() for name, tensor in state_dict.items()}, os.path.join(path, _MODEL_NAME))


def load_pretrained(path: str) -> tuple[dict, dict[str, torch.Tensor]]:
    """loads a model saved with `save_pretrained`

    Args:
        path (str): directory to load from

    Returns:
        tuple[dict, dict[str, torch.Tensor]]: model config and state dict
    """

    return load_yaml(os.path.join(path, _CONFIG_NAME)), load_safetensors(path)


def load_safetensors(path: str) -> dict[str, torch.Tensor]:
    """loads every safetensors file of a directory (the shards of a model) into a single state dict on the CPU

    Args:
        path (str): directory to load from

    Returns:
        dict[str, torch.Tensor]: state dict
    """

    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    assert len(files) > 0, f"no safetensors file in {path}"

    state_dict = {}
    for file in files:
        state_dict.update(load_file(file))

    return state_dict
