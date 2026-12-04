from __future__ import annotations

import torch
import torch.nn as nn

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import BaseInit, OnesInit, get_initializer
from trainstation.modeling_utils.normalization.base import Normalization
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class RMSNorm(nn.RMSNorm, BaseModule):
    class Config(Normalization.Config):
        elementwise_affine: bool = True
        weight_initializer: BaseInit.Config = OnesInit.Config()

    def __init__(self, config: Config) -> RMSNorm:
        self.config = config
        super().__init__(config.normalized_shape, eps=config.eps, elementwise_affine=config.elementwise_affine)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.weight is not None:
            get_initializer(self.config.weight_initializer)(self.weight)

        mark_parameter_as_initialized(self.weight)
