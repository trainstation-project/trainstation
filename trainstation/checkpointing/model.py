from __future__ import annotations

import os

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from torch.distributed.checkpoint.stateful import Stateful

from trainstation.checkpointing.utils import _dcp_load, _load_without_distributed
from trainstation.containers import ModelContainer


class _ModelSaver(Stateful):
    def __init__(self, model_container: ModelContainer) -> _ModelSaver:
        self.model_container = model_container

    def state_dict(self) -> dict:
        state_dict = {}
        for model in self.model_container:
            state_dict.update(get_model_state_dict(model))

        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        for model in self.model_container:
            set_model_state_dict(model, model_state_dict=state_dict)


def _get_model_path(path: str) -> str:
    return os.path.join(path, "model")


def _save_model(path: str, model_container: ModelContainer) -> None:
    dcp.save({"state": _ModelSaver(model_container)}, checkpoint_id=_get_model_path(path))


def _load_model(path: str, model_container: ModelContainer) -> None:
    _dcp_load(_ModelSaver(model_container), _get_model_path(path))


def _load_unsharded_model_state_dict(path: str) -> dict:
    return _load_without_distributed(_get_model_path(path))
