from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from trainstation.config_utils import Buildable
from trainstation.modeling_utils.normalization.base import Normalization
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class RMSNorm(nn.RMSNorm, Buildable):
    class Config(Normalization.Config):
        elementwise_affine: bool = True
        weight_initializer: Callable[[torch.Tensor], torch.Tensor] = nn.init.ones_

    def __init__(self, config: Config) -> RMSNorm:
        self.config = config
        super().__init__(config.normalized_shape, eps=config.eps, elementwise_affine=config.elementwise_affine)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.weight is not None:
            self.config.weight_initializer(self.weight)

        mark_parameter_as_initialized(self.weight)
