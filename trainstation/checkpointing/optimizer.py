from __future__ import annotations

import os

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful

from trainstation.checkpointing.utils import _dcp_load
from trainstation.containers import ModelContainer
from trainstation.optimization import OptimizerContainer


class _OptimizerSaver(Stateful):
    def __init__(self, model_container: ModelContainer, optimizer_container: OptimizerContainer) -> _OptimizerSaver:
        self.model_container = model_container
        self.optimizer_container = optimizer_container

    def state_dict(self) -> dict:
        state_dict = {}
        for model, optimizer in zip(self.model_container, self.optimizer_container):
            state_dict.update(
                get_optimizer_state_dict(model, optimizer, options=StateDictOptions(flatten_optimizer_state_dict=True))
            )

        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        for model, optimizer in zip(self.model_container, self.optimizer_container):
            set_optimizer_state_dict(
                model,
                optimizer,
                optim_state_dict=state_dict,
                options=StateDictOptions(flatten_optimizer_state_dict=True),
            )


def _get_optimizer_path(path: str) -> str:
    return os.path.join(path, "optimizer")


def _save_optimizer(path: str, model_container: ModelContainer, optimizer_container: OptimizerContainer) -> None:
    dcp.save({"state": _OptimizerSaver(model_container, optimizer_container)}, checkpoint_id=_get_optimizer_path(path))


def _load_optimizer(path: str, model_container: ModelContainer, optimizer_container: OptimizerContainer) -> None:
    _dcp_load(_OptimizerSaver(model_container, optimizer_container), _get_optimizer_path(path))
