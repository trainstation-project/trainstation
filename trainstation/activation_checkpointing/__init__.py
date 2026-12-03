import torch.nn as nn

from trainstation.activation_checkpointing.block import block_checkpointing
from trainstation.enums import ActivationCheckpointingMethod


_ACTIVATION_CHECKPOINTING_METHODS = {ActivationCheckpointingMethod.block: block_checkpointing}


def apply_activation_checkpointing(
    model: nn.Module, activation_checkpointing_method: ActivationCheckpointingMethod, **kwargs
) -> None:
    checkpointing_function = _ACTIVATION_CHECKPOINTING_METHODS[activation_checkpointing_method]
    checkpointing_function(model, **kwargs)
