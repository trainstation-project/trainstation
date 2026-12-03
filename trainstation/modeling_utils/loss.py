import torch
import torch.nn.functional as F

from trainstation.accelerator import Accelerator
from trainstation.parallel import ProcessGroupManager


# labels with this value are not trained on
IGNORE_INDEX = -100


def get_input_ids_and_labels(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """splits a megatron batch into inputs and next token labels on the current device

    Args:
        batch (dict): batch with "text" of shape (batch_size, sequence_length + 1)

    Returns:
        tuple[torch.Tensor, torch.Tensor]: input_ids and labels, both of shape (batch_size, sequence_length)
    """

    text = batch["text"].to(Accelerator.get_current_device(), dtype=torch.long)
    return text[:, :-1], text[:, 1:]


def get_global_num_tokens(labels_list: list[torch.Tensor]) -> torch.Tensor:
    """number of trained (not ignored) tokens in the labels, summed across the data parallel ranks

    the loss is normalized by this (instead of a per rank count) so every token has the same weight, even when the
    ranks have different numbers of trained tokens

    Args:
        labels_list (list[torch.Tensor]): labels of every micro batch in the step

    Returns:
        torch.Tensor: scalar number of tokens
    """

    num_tokens = sum((labels != IGNORE_INDEX).sum() for labels in labels_list)

    if ProcessGroupManager.get_data_parallel_world_size() > 1:
        torch.distributed.all_reduce(num_tokens, group=ProcessGroupManager.get_data_parallel_group())

    return num_tokens


def get_autoregressive_language_modeling_loss(
    logits: torch.Tensor, labels: torch.Tensor, lm_loss_multiplier: float | torch.Tensor = 1
) -> torch.Tensor:
    """summed next token cross entropy (computed in fp32), multiplied by lm_loss_multiplier

    Args:
        logits (torch.Tensor): logits of shape (batch_size, sequence_length, vocab_size)
        labels (torch.Tensor): labels of shape (batch_size, sequence_length), IGNORE_INDEX labels are skipped
        lm_loss_multiplier (float | torch.Tensor, optional): the summed loss is multiplied by this. Defaults to 1.

    Returns:
        torch.Tensor: scalar loss
    """

    loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=IGNORE_INDEX, reduction="sum")
    return loss * lm_loss_multiplier
