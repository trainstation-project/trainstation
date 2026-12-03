import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper


def block_checkpointing(model: nn.Module, num_blocks: int | None = None, use_reentrant: bool = False) -> None:
    """wraps the first `num_blocks` blocks (all of them if None) of `model.blocks` with activation checkpointing"""

    checkpoint_impl = CheckpointImpl.REENTRANT if use_reentrant else CheckpointImpl.NO_REENTRANT
    num_blocks = len(model.blocks) if num_blocks is None else min(num_blocks, len(model.blocks))

    for i in range(num_blocks):
        model.blocks[i] = checkpoint_wrapper(model.blocks[i], checkpoint_impl=checkpoint_impl)
