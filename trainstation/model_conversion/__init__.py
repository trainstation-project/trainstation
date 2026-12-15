from __future__ import annotations

import os

from trainstation.model_conversion.granite import _export_granite_config, _import_granite_config
from trainstation.model_conversion.llama import (
    _export_llama_config,
    _export_llama_state_dict,
    _import_llama_config,
    _import_llama_state_dict,
)
from trainstation.model_conversion.pretrained import load_pretrained, load_safetensors, save_pretrained
from trainstation.modeling_utils import Transformer
from trainstation.packages import is_huggingface_hub_available, is_safetensors_available, is_transformers_available


if is_huggingface_hub_available():
    from huggingface_hub import snapshot_download

if is_safetensors_available():
    from safetensors.torch import save_file

if is_transformers_available():
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig


# config and state dict conversions of every model type
_MODEL_IMPORT_FUNCTIONS = {
    "granite": (_import_granite_config, _import_llama_state_dict),
    "llama": (_import_llama_config, _import_llama_state_dict),
}

_MODEL_EXPORT_FUNCTIONS = {
    "granite": (_export_granite_config, _export_llama_state_dict),
    "llama": (_export_llama_config, _export_llama_state_dict),
}


def import_from_huggingface(pretrained_model_name_or_path: str, save_path: str) -> None:
    """converts a HF model (a local directory or a repo on the hub) to a trainstation model (`config.yml` and
    `model.safetensors`, see `save_pretrained`), the tokenizer and the generation config are copied

    Args:
        pretrained_model_name_or_path (str): HF model
        save_path (str): directory to save the trainstation model to
    """

    path = _download(pretrained_model_name_or_path)
    original_config = AutoConfig.from_pretrained(path)
    model_type = original_config.model_type

    if model_type not in _MODEL_IMPORT_FUNCTIONS:
        raise NotImplementedError(
            f"the model_type ({model_type}) isn't supported, supported: {_MODEL_IMPORT_FUNCTIONS}"
        )

    config_import_function, state_dict_import_function = _MODEL_IMPORT_FUNCTIONS[model_type]

    config = config_import_function(original_config)
    state_dict = state_dict_import_function(config, load_safetensors(path))

    save_pretrained(save_path, config, state_dict)
    _copy_tokenizer_and_generation_config(path, save_path)


def export_to_huggingface(load_path: str, model_type: str, save_path: str) -> None:
    """converts a trainstation model (saved with `save_pretrained`, or unsharded from a checkpoint) to a HF model,
    the tokenizer and the generation config are copied if the directory has them

    Args:
        load_path (str): directory of the trainstation model
        model_type (str): HF model type to export to (like `llama`)
        save_path (str): directory to save the HF model to
    """

    if model_type not in _MODEL_EXPORT_FUNCTIONS:
        raise NotImplementedError(
            f"the model_type ({model_type}) isn't supported, supported: {_MODEL_EXPORT_FUNCTIONS}"
        )

    config_export_function, state_dict_export_function = _MODEL_EXPORT_FUNCTIONS[model_type]

    config, state_dict = load_pretrained(load_path)
    assert config.pop("model_type", None) == "transformer", "only the Transformer can be exported"
    config = Transformer.Config(**config)

    original_config = config_export_function(config)
    original_state_dict = state_dict_export_function(config, state_dict)

    generation_config = _load_generation_config(load_path)
    if generation_config is not None:
        for name in ["bos_token_id", "eos_token_id", "pad_token_id"]:
            setattr(original_config, name, getattr(generation_config, name))

    original_config.save_pretrained(save_path)
    _save_safetensors(original_state_dict, save_path)
    _copy_tokenizer_and_generation_config(load_path, save_path)


def _download(pretrained_model_name_or_path: str) -> str:
    if os.path.isdir(pretrained_model_name_or_path):
        return pretrained_model_name_or_path

    return snapshot_download(
        pretrained_model_name_or_path, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]
    )


def _load_generation_config(path: str) -> GenerationConfig | None:
    if not os.path.isfile(os.path.join(path, "generation_config.json")):
        return None

    return GenerationConfig.from_pretrained(path)


def _copy_tokenizer_and_generation_config(load_path: str, save_path: str) -> None:
    generation_config = _load_generation_config(load_path)
    if generation_config is not None:
        generation_config.save_pretrained(save_path)

    try:
        tokenizer = AutoTokenizer.from_pretrained(load_path)
    except (OSError, ValueError):
        # the model has no tokenizer
        return

    tokenizer.save_pretrained(save_path)


def _save_safetensors(state_dict: dict, path: str) -> None:
    # safetensors can't save tensors sharing memory or views
    save_file(
        {name: tensor.contiguous() for name, tensor in state_dict.items()}, os.path.join(path, "model.safetensors")
    )
