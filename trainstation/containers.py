from __future__ import annotations

import torch.nn as nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from torch.distributed.checkpoint.stateful import Stateful


class _Container(Stateful):
    def __init__(self, model_list: list[nn.Module]) -> _Container:
        self.model_list = model_list

    def __iter__(self):
        for model in self.model_list:
            yield model

    def __getitem__(self, index: int) -> nn.Module:
        return self.model_list[index]

    def __setitem__(self, index: int, model: nn.Module) -> None:
        self.model_list[index] = model

    def __len__(self) -> int:
        return len(self.model_list)

    def __str__(self) -> str:
        return str(self.model_list)


class _SteppableContainer(_Container):
    def step(self) -> None:
        for item in self:
            item.step()


class ModelContainer(_Container):
    def train(self) -> None:
        for model in self:
            model.train()

    def eval(self) -> None:
        for model in self:
            model.eval()

    def state_dict(self) -> dict:
        """the (sharded) state dicts of the models merged, keyed by the parameter names (unique across the models)"""

        state_dict = {}
        for model in self:
            state_dict.update(get_model_state_dict(model))

        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        for model in self:
            set_model_state_dict(model, model_state_dict=state_dict)
