from __future__ import annotations

from typing import Any

import torch
from pydantic import PrivateAttr

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.activations import GLU, Activation
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.linear import ParameterizedLinear


class MLP(BaseModule):
    class Config(BuildableArgs):
        up_projection: ParameterizedLinear.Config
        down_projection: ParameterizedLinear.Config
        activation: Activation.Config
        dropout: Dropout.Config = Dropout.Config()
        # number of layers of the model (inferred by the Transformer), passed to the initializers
        _num_layers: int | None = PrivateAttr(None)
        # m_width of the model (inferred by the Transformer), passed to the initializers
        _m_width: float | None = PrivateAttr(None)

        def model_post_init(self, __context: Any) -> None:
            intermediate_size = self.down_projection.in_features
            if isinstance(self.activation, GLU.Config):
                intermediate_size *= 2

            assert (
                self.up_projection.out_features == intermediate_size
            ), "up_projection should output the input size of down_projection"
            assert (
                self.down_projection.out_features == self.up_projection.in_features
            ), "the MLP should output its input size"

    def __init__(self, config: Config) -> MLP:
        super().__init__()

        self.config = config
        self.up_projection = config.up_projection.with_inferred(
            num_layers=config._num_layers, m_width=config._m_width
        )()
        self.activation = config.activation()
        self.down_projection = config.down_projection.with_inferred(
            num_layers=config._num_layers, m_width=config._m_width
        )()
        self.dropout = config.dropout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_projection(x)
        x = self.activation(x)
        x = self.down_projection(x)
        x = self.dropout(x)
        return x


def interleave_up_gate_tensor_for_mlp(
    up_weight: torch.Tensor, gate_weight: torch.Tensor, dim: int = 0
) -> torch.Tensor:
    if dim == 0:
        W = torch.empty(2 * up_weight.size(0), *up_weight.size()[1:], dtype=up_weight.dtype, device=up_weight.device)
        W[1::2] = up_weight
        W[::2] = gate_weight
    elif dim == 1:
        W = torch.empty(
            up_weight.size(0),
            2 * up_weight.size(1),
            *up_weight.size()[2:],
            dtype=up_weight.dtype,
            device=up_weight.device,
        )
        W[:, 1::2] = up_weight
        W[:, ::2] = gate_weight
    else:
        raise ValueError("dim >= 2 is not supported")

    return W


def split_up_gate_tensor_for_mlp(
    up_projection_weight: torch.Tensor, dim: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    if dim == 0:
        u = up_projection_weight[1::2].contiguous()
        g = up_projection_weight[::2].contiguous()
    elif dim == 1:
        u = up_projection_weight[:, 1::2].contiguous()
        g = up_projection_weight[:, ::2].contiguous()
    else:
        raise ValueError(f"Unsupported dim: {dim}. Only dim=0 or dim=1 are supported.")

    return u, g
