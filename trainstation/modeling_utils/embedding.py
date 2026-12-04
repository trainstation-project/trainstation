from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import BaseInit, NormalInit, get_initializer
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class ParameterizedEmbedding(BaseModule):
    class Config(BuildableArgs):
        num_embeddings: int
        embedding_dim: int
        # the default is PyTorch's initialization of nn.Embedding
        weight_initializer: BaseInit.Config = NormalInit.Config()

    def __init__(self, config: Config) -> ParameterizedEmbedding:
        super().__init__()

        self.config = config
        self.weight = nn.Parameter(torch.empty(config.num_embeddings, config.embedding_dim))

        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, weight=self.weight)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        get_initializer(self.config.weight_initializer, fan_in=self.config.embedding_dim)(self.weight)
        mark_parameter_as_initialized(self.weight)

    def extra_repr(self) -> str:
        return f"{self.config.num_embeddings}, {self.config.embedding_dim}"
