from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.normalization.base import Normalization
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class LayerNorm(nn.LayerNorm, BaseModule):
    class Config(Normalization.Config):
        elementwise_affine: bool = True
        bias: bool = True
        weight_initializer: Callable[[torch.Tensor], torch.Tensor] = nn.init.ones_
        bias_initializer: Callable[[torch.Tensor], torch.Tensor] = nn.init.zeros_

    def __init__(self, config: Config) -> LayerNorm:
        self.config = config
        super().__init__(
            config.normalized_shape, eps=config.eps, elementwise_affine=config.elementwise_affine, bias=config.bias
        )

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.weight is not None:
            self.config.weight_initializer(self.weight)

        if self.bias is not None:
            self.config.bias_initializer(self.bias)

        mark_parameter_as_initialized(self.weight)
        mark_parameter_as_initialized(self.bias)
