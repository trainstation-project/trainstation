from __future__ import annotations

import os

from torch.distributed.checkpoint.stateful import Stateful

from trainstation.checkpointing.model import _ModelSaver
from trainstation.checkpointing.optimizer import _OptimizerSaver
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
