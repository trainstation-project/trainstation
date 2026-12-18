from __future__ import annotations

import torch
import torch.nn as nn
from pydantic import Field

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import (
    BaseInit,
    InitContext,
    get_torch_linear_bias_initializer,
    get_torch_linear_weight_initializer,
)


def get_linear_flops(num_tokens: int, in_features: int, out_features: int, backward: bool) -> int:
    # a multiply-add (2) per token and weight in forward, the backward computes the gradients of the input and of the
    # weight (twice the forward)
    num_flops = 2 * num_tokens * in_features * out_features
    if backward:
        num_flops *= 2

    return num_flops


class Linear(nn.Linear, BaseModule):
    """linear that applies the initializers of its config, the model resolves them (`resolve`)"""

    class Config(BuildableArgs):
        in_features: int
        out_features: int
        bias: bool = True
        # the defaults are PyTorch's initialization of nn.Linear
        weight_initializer: BaseInit.Config = Field(default_factory=get_torch_linear_weight_initializer)
        bias_initializer: BaseInit.Config = Field(
            default_factory=lambda data: get_torch_linear_bias_initializer(data["in_features"])
        )

        def resolve(self, context: InitContext) -> Linear.Config:
            return self.model_copy(
                update=dict(
                    weight_initializer=self.weight_initializer.resolve(context, fan_in=self.in_features),
                    bias_initializer=self.bias_initializer.resolve(context),
                )
            )

        def get_num_parameters(self, active: bool) -> int:
            return self.out_features * (self.in_features + int(self.bias))

        def get_num_flops(self, sequence_length: int, backward: bool) -> float:
            return get_linear_flops(sequence_length, self.in_features, self.out_features, backward=backward)

    def __init__(self, config: Config) -> Linear:
        # nn.Linear's __init__ calls reset_parameters, which reads the config
        self.config = config
        super().__init__(config.in_features, config.out_features, config.bias)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)

        if self.bias is not None:
            self.config.bias_initializer(self.bias)
