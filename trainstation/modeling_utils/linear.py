from __future__ import annotations

import torch
import torch.nn as nn
from pydantic import Field

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import (
    BaseInit,
    get_torch_linear_bias_initializer,
    get_torch_linear_weight_initializer,
)
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class ParameterizedLinear(nn.Linear, BaseModule):
    class Config(BuildableArgs):
        in_features: int
        out_features: int
        bias: bool = True
        # the defaults are PyTorch's initialization of nn.Linear
        weight_initializer: BaseInit.Config = Field(default_factory=get_torch_linear_weight_initializer)
        bias_initializer: BaseInit.Config = Field(
            default_factory=lambda data: get_torch_linear_bias_initializer(data["in_features"])
        )

    def __init__(self, config: Config) -> ParameterizedLinear:
        self.config = config
        super().__init__(config.in_features, config.out_features, config.bias)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer()(self.weight)

        if self.bias is not None:
            self.config.bias_initializer()(self.bias)

        mark_parameter_as_initialized(self.weight)
        mark_parameter_as_initialized(self.bias)
