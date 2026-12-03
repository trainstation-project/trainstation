from __future__ import annotations

import os
from concurrent.futures import Future

import torch.distributed.checkpoint as dcp
from torch.distributed import ProcessGroup
from torch.distributed.checkpoint.stateful import Stateful

from trainstation.checkpointing.model import _ModelSaver
from trainstation.checkpointing.optimizer import _OptimizerSaver
from trainstation.checkpointing.utils import _dcp_load, _load_without_distributed
from trainstation.containers import ModelContainer
from trainstation.optimization import OptimizerContainer


class _ModelOptimizerSaver(Stateful):
    """the model and the optimizer in one state dict, saved with a single (async) DCP save"""

    def __init__(
        self, model_container: ModelContainer, optimizer_container: OptimizerContainer | None
    ) -> _ModelOptimizerSaver:
        self.model_saver = _ModelSaver(model_container)
        self.optimizer_saver = (
            None if optimizer_container is None else _OptimizerSaver(model_container, optimizer_container)
        )

    def state_dict(self) -> dict:
        return {
            "model": self.model_saver.state_dict(),
            "optimizer": None if self.optimizer_saver is None else self.optimizer_saver.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.model_saver.load_state_dict(state_dict["model"])
        if self.optimizer_saver is not None:
            self.optimizer_saver.load_state_dict(state_dict["optimizer"])


def _get_model_optimizer_path(path: str) -> str:
    return os.path.join(path, "model_optimizer")


def _async_save_model_optimizer(
    path: str,
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer | None,
    process_group: ProcessGroup,
) -> Future:
    """saves the model and the optimizer (if not None) in the background

    Returns:
        Future: completes when the checkpoint is saved
    """

    return dcp.async_save(
        {"state": _ModelOptimizerSaver(model_container, optimizer_container)},
        checkpoint_id=_get_model_optimizer_path(path),
        process_group=process_group,
    )


def _load_model_optimizer(
    path: str, model_container: ModelContainer, optimizer_container: OptimizerContainer | None
) -> None:
    _dcp_load(_ModelOptimizerSaver(model_container, optimizer_container), _get_model_optimizer_path(path))


def _load_unsharded_model_state_dict_from_model_optimizer(path: str) -> dict:
    return _load_without_distributed(_get_model_optimizer_path(path))["model"]
