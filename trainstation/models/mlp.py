from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer


class _MLPBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> _MLPBlock:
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

    def __init__(self, vocab_size: int, hidden_size: int, intermediate_size: int, num_layers: int) -> MLP:
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.blocks = nn.ModuleList([_MLPBlock(hidden_size, intermediate_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, batch: dict, lm_loss_multiplier: float = 1) -> dict:
        """computes the language modeling loss

        Args:
            batch (dict): batch with "text" of shape (batch_size, sequence_length + 1) as produced by the megatron
                dataloader
            lm_loss_multiplier (float, optional): the summed loss is multiplied by this. Defaults to 1.

        Returns:
            dict: {"loss": loss}
        """

        text = torch.as_tensor(batch["text"], device=self.embedding.weight.device).long()
        input_ids, labels = text[:, :-1], text[:, 1:]

        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm(x))

        loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction="sum")

        return {"loss": loss * lm_loss_multiplier}


def get_model_container(args: TrainingArgs) -> ModelContainer:
    config = dict(args.model_args.pretrained_config)
    model_type = config.pop("model_type", None)
    assert model_type == "mlp", f"only model_type = mlp is supported at the moment, got ({model_type})"

    return ModelContainer([MLP(**config)])
