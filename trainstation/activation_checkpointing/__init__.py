from enum import Enum

import torch.nn as nn

from trainstation.activation_checkpointing.block import block_checkpointing
from trainstation.activation_checkpointing.selective import selective_checkpointing
from trainstation.config_utils import BuildableArgs


class ActivationCheckpointingMethod(Enum):
    block = "block"
    selective = "selective"


_ACTIVATION_CHECKPOINTING_METHODS = {
    ActivationCheckpointingMethod.block: block_checkpointing,
    ActivationCheckpointingMethod.selective: selective_checkpointing,
}


def apply_activation_checkpointing(
    model: nn.Module, activation_checkpointing_method: ActivationCheckpointingMethod, **kwargs
) -> None:
    checkpointing_function = _ACTIVATION_CHECKPOINTING_METHODS[activation_checkpointing_method]
    checkpointing_function(model, **kwargs)


def get_num_recomputed_flops(
    model_config: BuildableArgs,
    activation_checkpointing_method: ActivationCheckpointingMethod,
    sequence_length: int,
    num_blocks: int | None = None,
    **kwargs,
) -> float | None:
    """FLOPs of a sequence recomputed in backward by activation checkpointing: the forward of the checkpointed
    blocks, None with selective checkpointing (its policy recomputes some of the ops of every block)

    Args:
        model_config (BuildableArgs): config of the model (with `blocks`)
        activation_checkpointing_method (ActivationCheckpointingMethod): activation checkpointing method
        sequence_length (int): number of tokens of a sequence
        num_blocks (int | None): number of checkpointed blocks of block checkpointing (all of them if None)

    Returns:
        float | None: FLOPs
    """

    if activation_checkpointing_method != ActivationCheckpointingMethod.block:
        return None

    blocks = model_config.blocks if num_blocks is None else model_config.blocks[:num_blocks]
    return sum(block.get_num_flops(sequence_length, backward=False) for block in blocks)
