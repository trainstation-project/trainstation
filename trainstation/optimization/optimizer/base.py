from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from trainstation.config_utils import BuildableArgs


class Optimizer:
    class Config(BuildableArgs):
        # learning rate
        lr: float

        def model_post_init(self, __context: Any) -> None:
            assert self.lr >= 0, f"invalid learning rate ({self.lr})"

    def __init__(self, config: Config, params: list[nn.Parameter], param_names: list[str]) -> Optimizer:
        """
        Args:
            config (Config): config of the optimizer
            params (list[nn.Parameter]): the parameters
            param_names (list[str]): the names of the parameters, the keys of their state in the state dict
        """

        assert len(params) == len(param_names), "every parameter needs a name"
        assert len(set(param_names)) == len(param_names), "the names of the parameters should be unique"

        self.config = config
        self.params = list(params)
        self.param_names = list(param_names)
        self.lr = config.lr
        self.state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}

        self.reset_parameters()

    def step(self) -> None:
        raise NotImplementedError()

    def reset_parameters(self) -> None:
        raise NotImplementedError()

    def get_num_flops(self) -> int:
        """FLOPs of a step of the optimizer over every rank (for the HFU), 0 for the elementwise optimizers"""
        return 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for param in self.params:
            if param.grad is None:
                continue

            if set_to_none:
                param.grad = None
            else:
                param.grad.detach_()
                param.grad.zero_()

    def state_dict(self) -> dict[str, Any]:
        """the flat state dict, the tensors are the state of the optimizer (DCP loads into them)"""

        state_dict = {}
        for name, param in zip(self.param_names, self.params):
            for state_name, value in self.state.get(param, {}).items():
                state_dict[f"state.{name}.{state_name}"] = value

            state_dict[f"lr.{name}"] = self.lr

        return state_dict

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """loads a flat state dict (`state_dict`), the keys of parameters the optimizer doesn't own are ignored (so the
        merged state dict of several optimizers can be passed to each)"""

        for name, param in zip(self.param_names, self.params):
            for state_name, value in self.state.get(param, {}).items():
                loaded = state_dict[f"state.{name}.{state_name}"]
                if loaded is not value:
                    value.copy_(loaded)

            self.lr = state_dict[f"lr.{name}"]
