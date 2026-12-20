from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import BaseInit, InitContext, NormalInit
from trainstation.modeling_utils.position_embedding.base import PositionEmbedding


class LearnedPositionEmbedding(BaseModule):
    """learned absolute position embedding, added to the token embedding"""

    class Config(PositionEmbedding.Config):
        embedding_dim: int
        # the default is PyTorch's initialization of nn.Embedding
        weight_initializer: BaseInit.Config = NormalInit.Config()

        def resolve(self, context: InitContext) -> LearnedPositionEmbedding.Config:
            # the fan-in of a row is the embedding size
            return self.model_copy(
                update=dict(weight_initializer=self.weight_initializer.resolve(context, fan_in=self.embedding_dim))
            )

        def get_num_parameters(self, active: bool) -> int:
            return self.max_position_embeddings * self.embedding_dim

    def __init__(self, config: Config) -> LearnedPositionEmbedding:
        super().__init__()

        self.config = config
        self.weight = nn.Parameter(torch.empty(config.max_position_embeddings, config.embedding_dim))

        self.reset_parameters()

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(position_ids, weight=self.weight)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)

    def extra_repr(self) -> str:
        return f"{self.config.max_position_embeddings}, {self.config.embedding_dim}"
