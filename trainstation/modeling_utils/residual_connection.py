from __future__ import annotations

import torch

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule


class ResidualConnection(BaseModule):
    """adds the output of a branch (the sequence mixer or the MLP block of a block) to the residual, scaled by the
    multiplier"""

    class Config(BuildableArgs):
        # multiplier of the output of the branch before it is added to the residual
        multiplier: float | None = None

    def __init__(self, config: Config) -> ResidualConnection:
        super().__init__()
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
