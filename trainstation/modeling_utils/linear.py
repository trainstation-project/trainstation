from __future__ import annotations

import torch
import torch.nn as nn
from pydantic import Field, PrivateAttr

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import (
    BaseInit,
    get_depth_scale,
    get_initializer,
    get_torch_linear_bias_initializer,
    get_torch_linear_weight_initializer,
    get_width_scale,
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
        # number of layers of the model (inferred by the Transformer), passed to the initializers
        _num_layers: int | None = PrivateAttr(None)
        # m_width of the model (inferred by the Transformer), passed to the initializers
        _m_width: float | None = PrivateAttr(None)

    def __init__(self, config: Config) -> ParameterizedLinear:
        self.config = config
        super().__init__(config.in_features, config.out_features, config.bias)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        get_initializer(
            self.config.weight_initializer,
            depth_scale=get_depth_scale(self.config._num_layers),
            width_scale=get_width_scale(self.config._m_width),
            fan_in=self.config.in_features,
        )(self.weight)

        if self.bias is not None:
            get_initializer(
                self.config.bias_initializer,
                depth_scale=get_depth_scale(self.config._num_layers),
                width_scale=get_width_scale(self.config._m_width),
            )(self.bias)

        mark_parameter_as_initialized(self.weight)
        mark_parameter_as_initialized(self.bias)
