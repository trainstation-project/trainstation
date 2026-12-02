import torch
import torch.nn.functional as F

from trainstation.accelerator import Accelerator


def get_input_ids_and_labels(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """splits a megatron batch into inputs and next token labels on the current device

    Args:
        batch (dict): batch with "text" of shape (batch_size, sequence_length + 1)

    Returns:
        tuple[torch.Tensor, torch.Tensor]: input_ids and labels, both of shape (batch_size, sequence_length)
    """

    text = batch["text"].to(Accelerator.get_current_device(), dtype=torch.long)
    return text[:, :-1], text[:, 1:]


def get_autoregressive_language_modeling_loss(
    logits: torch.Tensor, labels: torch.Tensor, lm_loss_multiplier: float = 1
) -> torch.Tensor:
    """summed next token cross entropy (computed in fp32), multiplied by lm_loss_multiplier

    Args:
        logits (torch.Tensor): logits of shape (batch_size, sequence_length, vocab_size)
        labels (torch.Tensor): labels of shape (batch_size, sequence_length)
        lm_loss_multiplier (float, optional): the summed loss is multiplied by this. Defaults to 1.

    Returns:
        torch.Tensor: scalar loss
    """

    loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction="sum")
    return loss * lm_loss_multiplier
