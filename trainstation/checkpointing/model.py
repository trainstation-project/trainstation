import os

import torch.distributed.checkpoint as dcp

from trainstation.checkpointing.utils import _load_without_distributed
from trainstation.containers import ModelContainer


def _save_model(path: str, model_container: ModelContainer) -> None:
    dcp.save({"model": model_container}, checkpoint_id=_get_model_path(path))


def _load_model(path: str, model_container: ModelContainer) -> None:
    # DCP loads in place into the containers' state dicts and then calls their load_state_dict
    dcp.load({"model": model_container}, checkpoint_id=_get_model_path(path))


def _load_unsharded_model_state_dict(path: str) -> dict:
    return _load_without_distributed(_get_model_path(path))["model"]


def _get_model_path(path: str) -> str:
    return os.path.join(path, "model")
