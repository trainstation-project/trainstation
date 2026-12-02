from __future__ import annotations

import torch
import torch.nn as nn

from trainstation.modeling_utils.activations.base import get_base_activation


_GLU_BASE_MAPPING = {
    "glu": "sigmoid",
    "sigmoid_glu": "sigmoid",
    "ceglu": "celu",
    "eglu": "elu",
    "geglu": "gelu",
    "miglu": "mish",
    "mishglu": "mish",
    "preglu": "prelu",
    "reglu": "relu",
    "rreglu": "rrelu",
    "seglu": "selu",
    "swiglu": "swish",
}


class GLUActivation(nn.Module):
    def __init__(self, base_activation: nn.Module) -> GLUActivation:
        super().__init__()
        self.base_activation = base_activation

    def forward(
        self, x: torch.Tensor | None, u: torch.Tensor | None = None, g: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x is None:
            assert u is not None
            assert g is not None
        else:
            assert u is None
            assert g is None

            # the up and gate projections are interleaved (see `interleave_up_gate_tensor_for_mlp`)
            u = x[..., 1::2]
            g = x[..., ::2]

        return u * self.base_activation(g)


def get_glu_activation(name: str) -> GLUActivation:
    if name in _GLU_BASE_MAPPING:
        name = _GLU_BASE_MAPPING[name]
    elif name.endswith("_glu"):
        name = name.removesuffix("_glu")
    else:
        raise ValueError("invalid activation function")

    return GLUActivation(get_base_activation(name))


def is_glu(name: str) -> bool:
    return name.endswith("glu")
