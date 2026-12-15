from enum import Enum

import torch.nn as nn

from trainstation.activation_checkpointing.block import block_checkpointing
from trainstation.activation_checkpointing.selective import selective_checkpointing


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
