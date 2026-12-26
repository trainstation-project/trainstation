from __future__ import annotations

import math
from typing import Any, Literal

import torch

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import InitContext


# 1 / sqrt(2 * num_layers) (Depth-μP's multiplier of the residual branches, 2 branches per block)
RESIDUAL_MULTIPLIER_DEPTH_METHOD = "1 / sqrt(2 * num_layers)"


class AdditiveResidual(BaseModule):
    """adds the output of a branch (the sequence mixer or the MLP block of a block) to the residual, scaled by the
    multiplier"""

    class Config(BuildableArgs):
        # multiplier of the output of the branch before it is added to the residual
        multiplier: float | None = None
        # computes the multiplier from the model when the config is resolved (`resolve`), instead of `multiplier`
        multiplier_method: Literal["1 / sqrt(2 * num_layers)"] | None = None

        def model_post_init(self, __context: Any) -> None:
            assert (
                self.multiplier is None or self.multiplier_method is None
            ), "give either multiplier or multiplier_method"

        def resolve(self, context: InitContext) -> AdditiveResidual.Config:
            if self.multiplier_method is None:
                return self

            assert self.multiplier_method == RESIDUAL_MULTIPLIER_DEPTH_METHOD
            assert context.num_layers is not None, "the residual multiplier needs the number of layers of the model"

            return self.model_copy(
                update=dict(multiplier=1 / math.sqrt(2 * context.num_layers), multiplier_method=None)
            )

    def __init__(self, config: Config) -> AdditiveResidual:
        super().__init__()

        assert config.multiplier_method is None, "the multiplier_method is computed by resolving the config"
        self.config = config

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): output of the branch
            residual (torch.Tensor): input of the branch (before its pre-norm)

        Returns:
            torch.Tensor: the updated residual
        """

        if self.config.multiplier is not None:
            x = x * self.config.multiplier

        return x + residual
