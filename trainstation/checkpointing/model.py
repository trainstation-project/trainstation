from __future__ import annotations

import os

from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from torch.distributed.checkpoint.stateful import Stateful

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
