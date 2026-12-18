from __future__ import annotations

import torch
import torch.nn.functional as F

from trainstation.modeling_utils.embedding import Embedding
from trainstation.modeling_utils.linear import get_linear_flops


class LMHead(Embedding):
    class Config(Embedding.Config):
        def get_num_flops(self, sequence_length: int, backward: bool) -> float:
            return get_linear_flops(sequence_length, self.embedding_dim, self.num_embeddings, backward=backward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight=self.weight)
