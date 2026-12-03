from __future__ import annotations

import torch
import torch.nn.functional as F

from trainstation.modeling_utils.embedding import ParameterizedEmbedding


class LMHead(ParameterizedEmbedding):
    class Config(ParameterizedEmbedding.Config):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight=self.weight)
