from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import Field

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.activations import GLU, Activation
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import (
    BaseInit,
    InitContext,
    get_torch_linear_bias_initializer,
    get_torch_linear_weight_initializer,
)


def _apply_mask_to_padding_states(x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """
    Tunes out the hidden states for padding tokens, see https://github.com/state-spaces/mamba/issues/66
    """
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = x.dtype
        x = (x * attention_mask[:, :, None]).to(dtype)

    return x


def _get_last_state(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Return the convolution carry as the latest kernel_size - 1 raw inputs (the state size used throughout
    this module - kernel_size taps need only kernel_size - 1 history positions plus the current input)."""

    # last (kernel_size - 1) columns of x as passed, not of the original block.
    kernel_size -= 1

    if x.size(-1) < kernel_size:
        return F.pad(x, (kernel_size - x.size(-1), 0))

    return x[..., -kernel_size:]


class DepthwiseCausalConvolution(nn.Conv1d, BaseModule):
    class Config(BuildableArgs):
        hidden_size: int
        kernel_size: int
        activation: Activation.Config | None = None
        bias: bool = True
        # the defaults are PyTorch's initialization of nn.Conv1d (the fan-in of a depthwise kernel is its size)
        weight_initializer: BaseInit.Config = Field(default_factory=get_torch_linear_weight_initializer)
        bias_initializer: BaseInit.Config = Field(
            default_factory=lambda data: get_torch_linear_bias_initializer(data["kernel_size"])
        )

        def model_post_init(self, __context: Any) -> None:
            assert self.kernel_size > 1, "kernel_size should be more than 1"
            assert not isinstance(self.activation, GLU.Config), "the convolution can't use a GLU"

        def resolve(self, context: InitContext) -> DepthwiseCausalConvolution.Config:
            # every channel has its own kernel, the fan-in is the kernel size
            return self.model_copy(
                update=dict(
                    weight_initializer=self.weight_initializer.resolve(context, fan_in=self.kernel_size),
                    bias_initializer=self.bias_initializer.resolve(context),
                )
            )

        def get_num_parameters(self, active: bool) -> int:
            num_parameters = self.hidden_size * (self.kernel_size + int(self.bias))
            return num_parameters + super().get_num_parameters(active=active)

    def __init__(self, config: Config) -> DepthwiseCausalConvolution:
        self.config = config

        super().__init__(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=config.kernel_size,
            padding=config.kernel_size - 1,
            groups=config.hidden_size,
            bias=config.bias,
        )

        self.activation = nn.Identity() if config.activation is None else config.activation()

    def forward(
        self,
        x: torch.Tensor,
        input_state: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        output_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x (torch.Tensor): input of shape (B, S, H)
            input_state (torch.Tensor | None): last (kernel_size - 1) inputs of shape (B, H, kernel_size - 1)
            attention_mask (torch.Tensor | None): padding mask of shape (B, S)
            output_state (bool): whether to return the state for the next call

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: output of shape (B, S, H) and the state
        """

        S = x.size(1)
        final_state = None

        x = _apply_mask_to_padding_states(x, attention_mask)

        if input_state is None:
            x = x.transpose(-1, -2)

            if output_state:
                final_state = _get_last_state(x, self.kernel_size[0])

            x = super().forward(x)
            # removes padding on the right side of the sequence
            x = x[..., : 1 - self.kernel_size[0]]
            x = self.activation(x)

            x = x.transpose(-1, -2)
        elif S == 1:
            # input_state: (B, H, K - 1); window: (B, H, K) = input_state's K - 1 history positions
            # followed by the one new position, i.e. the exact K raw taps this output depends on.
            window = torch.cat([input_state, x[:, 0][..., None]], dim=-1)

            x = (window * self.weight.squeeze(1)).sum(dim=-1)
            x = x[:, None, :]
            if self.bias is not None:
                x = x + self.bias

            # drop the now-oldest position (was input_state[..., 0]) to get back to (B, H, K - 1)
            final_state = window[..., 1:] if output_state else None

            x = self.activation(x)
        else:
            x = x.transpose(-1, -2)
            x = torch.cat([input_state, x], dim=-1)

            if output_state:
                final_state = _get_last_state(x, self.kernel_size[0])

            x = super().forward(x)
            x = x[..., : 1 - self.kernel_size[0]]
            x = x[..., -S:]
            x = self.activation(x)

            x = x.transpose(-1, -2)

        x = _apply_mask_to_padding_states(x, attention_mask)

        return x, final_state

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)

        if self.bias is not None:
            self.config.bias_initializer(self.bias)
