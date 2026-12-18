from __future__ import annotations

import torch
import torch.nn.functional as F

from trainstation.modeling_utils.embedding import Embedding
from trainstation.modeling_utils.linear import get_linear_flops_per_token


class LMHead(Embedding):
    class Config(Embedding.Config):
        def get_num_flops_per_token(self, sequence_length: int) -> float:
            return get_linear_flops_per_token(self.embedding_dim, self.num_embeddings)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight=self.weight)
