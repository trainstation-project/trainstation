from __future__ import annotations

import math
from functools import partial
from typing import Callable

import torch
import torch.nn as nn
from pydantic import Field

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class ParameterizedLinear(nn.Linear, BaseModule):
    class Config(BuildableArgs):
        in_features: int
        out_features: int
        bias: bool = True
        weight_initializer: Callable[[torch.Tensor], torch.Tensor] = partial(nn.init.kaiming_uniform_, a=math.sqrt(5))
        bias_initializer: Callable[[torch.Tensor], torch.Tensor] = Field(
            default_factory=lambda data: partial(
                nn.init.uniform_, a=-1 / math.sqrt(data["in_features"]), b=1 / math.sqrt(data["in_features"])
            )
        )

    def __init__(self, config: Config) -> ParameterizedLinear:
        self.config = config
        super().__init__(config.in_features, config.out_features, config.bias)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)

        if self.bias is not None:
            self.config.bias_initializer(self.bias)

        mark_parameter_as_initialized(self.weight)
        mark_parameter_as_initialized(self.bias)
