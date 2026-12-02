import torch.nn as nn

from trainstation.modeling_utils.activations.base import get_base_activation
from trainstation.modeling_utils.activations.glu import get_glu_activation, is_glu
from trainstation.modeling_utils.activations.utils import clip_gradients, sigmoid, silu, tanh


def get_activation_function(name: str | None) -> nn.Module:
    if name is None:
        return nn.Identity()

    if is_glu(name):
        return get_glu_activation(name)

    return get_base_activation(name)
