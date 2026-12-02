from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer


class MLPBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> MLPBlock:
        super().__init__()

        self.norm = nn.LayerNorm(hidden_size)
        self.up_proj = nn.Linear(hidden_size, intermediate_size)
        self.down_proj = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down_proj(F.gelu(self.up_proj(self.norm(x))))


class MLP(nn.Module):
    """token-wise MLP language model, a placeholder until real models are ported

    every token is processed independently (there is no mixing across the sequence), so it can only learn unigram
    / bigram statistics but exercises the full training loop
    """

    _no_split_modules = ["MLPBlock"]

    def __init__(self, vocab_size: int, hidden_size: int, intermediate_size: int, num_layers: int) -> MLP:
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList([MLPBlock(hidden_size, intermediate_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids (torch.Tensor): token ids of shape (batch_size, sequence_length)

        Returns:
            torch.Tensor: logits of shape (batch_size, sequence_length, vocab_size)
        """

        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)

        return self.lm_head(self.norm(x))


def get_model_container(args: TrainingArgs) -> ModelContainer:
    config = dict(args.model_args.pretrained_config)
    model_type = config.pop("model_type", None)
    assert model_type == "mlp", f"only model_type = mlp is supported at the moment, got ({model_type})"

    # with efficient initialization, the parameters are materialized after the model is sharded
    with torch.device("meta") if args.model_args.efficient_initialization else nullcontext():
        model = MLP(**config)

    return ModelContainer([model])
