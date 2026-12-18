from __future__ import annotations

import torch
import torch.nn as nn

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import BaseInit, OnesInit, ZerosInit
from trainstation.modeling_utils.normalization.base import Normalization


class LayerNorm(nn.LayerNorm, BaseModule):
    class Config(Normalization.Config):
        elementwise_affine: bool = True
        bias: bool = True
        weight_initializer: BaseInit.Config = OnesInit.Config()
        bias_initializer: BaseInit.Config = ZerosInit.Config()

        def get_num_parameters(self, active: bool) -> int:
            return (1 + int(self.bias)) * self.normalized_shape if self.elementwise_affine else 0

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
