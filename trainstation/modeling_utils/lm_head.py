from __future__ import annotations

import torch
import torch.nn.functional as F

from trainstation.modeling_utils.embedding import Embedding


class LMHead(Embedding):
    class Config(Embedding.Config):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight=self.weight)
