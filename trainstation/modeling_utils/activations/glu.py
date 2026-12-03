from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from trainstation.arguments.base import Buildable
from trainstation.modeling_utils.activations.base import Activation


class GLU(nn.Module, Buildable):
    class Config(Activation.Config):
        activation: Activation.Config

        def model_post_init(self, __context: Any) -> None:
            assert not isinstance(self.activation, GLU.Config), "the activation of a GLU can't be a GLU"

    def __init__(self, config: Config) -> GLU:
        super().__init__()

        self.config = config
        self.activation = config.activation()

    def forward(
        self, x: torch.Tensor | None, u: torch.Tensor | None = None, g: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x is None:
            assert u is not None
            assert g is not None
        else:
            assert u is None
            assert g is None

            u = x[..., 1::2]
            g = x[..., ::2]

        return u * self.activation(g)
