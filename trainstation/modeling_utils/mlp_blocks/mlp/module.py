from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

from trainstation.arguments.base import Buildable, BuildableArgs
from trainstation.modeling_utils.activations import get_activation_function, is_glu
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.linear import ParameterizedLinear


class MLP(nn.Module, Buildable):
    class Config(BuildableArgs):
        mlp_type: Literal["MLP"] = "MLP"
        up_projection: ParameterizedLinear.Config
        down_projection: ParameterizedLinear.Config
        activation_function: str
        dropout: float = 0

        def model_post_init(self, __context: Any) -> None:
            intermediate_size = self.down_projection.in_features
            if is_glu(self.activation_function):
                intermediate_size *= 2

            assert (
                self.up_projection.out_features == intermediate_size
            ), "up_projection should output the input size of down_projection"
            assert (
                self.down_projection.out_features == self.up_projection.in_features
            ), "the MLP should output its input size"

    def __init__(self, config: Config) -> MLP:
        super().__init__()

        self.up_projection = config.up_projection()
        self.activation = get_activation_function(config.activation_function)
        self.down_projection = config.down_projection()
        self.dropout = Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_projection(x)
        x = self.activation(x)
        x = self.down_projection(x)
        x = self.dropout(x)
        return x
