from __future__ import annotations

import torch
import torch.nn as nn

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import BaseInit, OnesInit
from trainstation.modeling_utils.normalization.base import Normalization


class RMSNorm(nn.RMSNorm, BaseModule):
    class Config(Normalization.Config):
        elementwise_affine: bool = True
        weight_initializer: BaseInit.Config = OnesInit.Config()

        def get_num_parameters(self, active: bool) -> int:
            return self.normalized_shape if self.elementwise_affine else 0

    def __init__(self, config: Config) -> RMSNorm:
        self.config = config
        super().__init__(config.normalized_shape, eps=config.eps, elementwise_affine=config.elementwise_affine)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.weight is not None:
            self.config.weight_initializer(self.weight)
