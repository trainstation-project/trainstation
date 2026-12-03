from __future__ import annotations

from typing import Callable, Literal

import torch
import torch.nn as nn

from trainstation.arguments.base import Buildable, BuildableArgs


class RMSNorm(nn.RMSNorm, Buildable):
    class Config(BuildableArgs):
        normalization_type: Literal["rmsnorm"] = "rmsnorm"
        normalized_shape: int
        eps: float = 1e-5
        elementwise_affine: bool = True
        weight_initializer: Callable[[torch.Tensor], torch.Tensor] = nn.init.ones_

    def __init__(self, config: Config) -> RMSNorm:
        self.config = config
        super().__init__(config.normalized_shape, eps=config.eps, elementwise_affine=config.elementwise_affine)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.weight is not None:
            self.config.weight_initializer(self.weight)
