from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from pydantic import PrivateAttr
from torch.distributed.tensor import DTensor, Replicate

from trainstation.config_utils import BuildableArgs
from trainstation.generation_cache import ConstantCache, GenerationCache, GenerationState
from trainstation.math import divide_if_divisible
from trainstation.modeling_utils.activations import silu
from trainstation.modeling_utils.attention_mask_info import AttentionMaskInfo, resolve_attention_and_position_info
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.depthwise_causal_convolution import DepthwiseCausalConvolution
from trainstation.modeling_utils.init_utils import InitContext
from trainstation.modeling_utils.linear import Linear
from trainstation.modeling_utils.normalization import Normalization
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized
from trainstation.modeling_utils.position_embedding import PositionInfo
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.op import m2rnn
from trainstation.modeling_utils.softplus_decay_gate import SoftplusDecayGate


class M2RNN(BaseModule):
    """the M2RNN sequence mixer: a non-linear recurrence over a matrix state

    `h_s = f_s * h_{s - 1} + (1 - f_s) * tanh(h_{s - 1} @ W + k_s (x) v_s)` and `y_s = q_s @ h_s`, the forget gate
    `f_s` of every head is a `SoftplusDecayGate` of the input projection's forget channels, and the output is gated
    by `silu(g)`, normalized and projected back to the input size

    the queries, keys, values, the forget gate and the transition weight can each have fewer heads than the state
    (grouped query attention style), their heads are repeated to the state's
    """

    class Config(BuildableArgs):
        # queries, keys and values (convolved together), the forget gate's input and the output gate, in that order
        input_projection: Linear.Config
        # output projection, back to the input size
        output_projection: Linear.Config
        # the forget gate of every head, it has no projection of its own (the input projection computes its input)
        decay_gate: SoftplusDecayGate.Config
        # short depthwise convolution over the queries, keys and values, None for no convolution
        convolution: DepthwiseCausalConvolution.Config | None = None
        # norm of the gated output, before the output projection
        norm: Normalization.Config
        # size of every query and key head, and of every value head (the state is k_head_dim x v_head_dim)
        k_head_dim: int
        v_head_dim: int
        num_q_heads: int
        num_k_heads: int
        num_v_heads: int
        num_f_heads: int
        num_g_heads: int
        num_weight_heads: int
        # whether to add `D * v` to the output of the recurrence (a per head and channel residual)
        use_residual: bool = True
        # clips the gradient of the state in the backward to +- its value, None doesn't clip
        gradient_clipping: float | None = None
        # index of the layer in the generation cache (inferred by the Transformer), only needed to generate with a cache
        _layer_idx: int | None = PrivateAttr(None)

        def model_post_init(self, __context: Any) -> None:
            num_heads = self.get_num_state_heads()

            for name in ["num_q_heads", "num_k_heads", "num_v_heads", "num_f_heads", "num_g_heads"]:
                num = getattr(self, name)
                divide_if_divisible(num_heads, num, f"`{name}` ({num}) should divide the {num_heads} state heads")

            hidden_size = self.input_projection.in_features
            state_size = num_heads * self.v_head_dim

            assert self.input_projection.out_features == self.get_input_projection_size(), (
                "input_projection should output the queries, keys and values of every head, the forget gate's input "
                "and the output gate"
            )
            assert self.output_projection.in_features == state_size, "output_projection should take every head"
            assert self.output_projection.out_features == hidden_size, "the M2RNN should output its input size"

            assert (
                self.decay_gate.output_size == self.num_f_heads
            ), "decay_gate should output the forget gate of every head"
            assert self.decay_gate.projection is None, "decay_gate takes the input projection's forget channels"

            if self.convolution is not None:
                assert (
                    self.convolution.hidden_size == self.get_convolution_size()
                ), "convolution should be over the queries, keys and values"

            assert self.norm.normalized_shape == state_size, "norm should be of the size of every head's output"

        def resolve(self, context: InitContext) -> M2RNN.Config:
            return self.model_copy(
                update=dict(
                    input_projection=self.input_projection.resolve(context),
                    output_projection=self.output_projection.resolve(context),
                    decay_gate=self.decay_gate.resolve(context),
                    convolution=None if self.convolution is None else self.convolution.resolve(context),
                    norm=self.norm.resolve(context),
                )
            )

        def get_num_parameters(self, active: bool) -> int:
            # the transition weight, and D of the residual
            num_parameters = self.num_weight_heads * self.v_head_dim**2
            if self.use_residual:
                num_parameters += self.get_num_state_heads() * self.v_head_dim

            return num_parameters + super().get_num_parameters(active=active)

        def get_num_flops(self, sequence_length: int, backward: bool) -> float:
            K, V = self.k_head_dim, self.v_head_dim

            if backward:
                # dh @ W^T and h^T @ dx, and dq, q (x) dy, dv and dk, a multiply-add (2) per element
                recurrence_flops = 2 * (2 * K * V * V) + 4 * (2 * K * V)
            else:
                # h @ W, the outer product k (x) v (a multiply per element) and q @ h
                recurrence_flops = 2 * K * V * V + K * V + 2 * K * V

            recurrence_flops *= sequence_length * self.get_num_state_heads()

            return super().get_num_flops(sequence_length, backward=backward) + recurrence_flops

        def get_num_state_heads(self) -> int:
            """the heads of the state, the output gate's are repeated to them like the other tensors' but it isn't
            part of the recurrence, so it doesn't widen the state"""

            return max(self.num_q_heads, self.num_k_heads, self.num_v_heads, self.num_f_heads, self.num_weight_heads)

        def get_convolution_size(self) -> int:
            """the channels the convolution runs over: the queries, keys and values"""

            return (self.num_q_heads + self.num_k_heads) * self.k_head_dim + self.num_v_heads * self.v_head_dim

        def get_input_projection_size(self) -> int:
            return self.get_convolution_size() + self.num_f_heads + self.num_g_heads * self.v_head_dim

    def __init__(self, config: Config) -> M2RNN:
        super().__init__()

        self.config = config
        self.layer_idx = config._layer_idx

        self.k_head_dim = config.k_head_dim
        self.v_head_dim = config.v_head_dim

        self.num_q_heads = config.num_q_heads
        self.num_k_heads = config.num_k_heads
        self.num_v_heads = config.num_v_heads
        self.num_f_heads = config.num_f_heads
        self.num_g_heads = config.num_g_heads
        self.num_weight_heads = config.num_weight_heads
        self.num_heads = config.get_num_state_heads()

        self.q_size = self.num_q_heads * self.k_head_dim
        self.k_size = self.num_k_heads * self.k_head_dim
        self.v_size = self.num_v_heads * self.v_head_dim
        self.g_size = self.num_g_heads * self.v_head_dim
        self.convolution_size = config.get_convolution_size()

        self.use_residual = config.use_residual
        self.gradient_clipping = config.gradient_clipping

        self.input_projection = config.input_projection()
        self.decay_gate = config.decay_gate()
        self.convolution = None if config.convolution is None else config.convolution()
        self.norm = config.norm()
        self.output_projection = config.output_projection()

        self.state_weight = nn.Parameter(torch.empty(self.num_weight_heads, self.v_head_dim, self.v_head_dim))
        if self.use_residual:
            self.D = nn.Parameter(torch.empty(self.num_heads, self.v_head_dim))

        self.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        cache_params: GenerationCache | None = None,
        attention_mask_info: AttentionMaskInfo | None = None,
        position_info: PositionInfo | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input of shape (batch_size, sequence_length, hidden_size)
            cache_params (GenerationCache | None): generation cache, updated in place
            attention_mask_info (AttentionMaskInfo | None): padding mask
            position_info (PositionInfo | None): unused, the recurrence has no position embedding

        Returns:
            torch.Tensor: output of shape (batch_size, sequence_length, hidden_size)
        """

        attention_mask_info, _ = resolve_attention_and_position_info(attention_mask_info, position_info)

        B, S = x.size()[:2]

        # the mask holds the key length, the recurrence only sees the query positions (the last ones with a cache)
        attention_mask = attention_mask_info.attention_mask
        if attention_mask is not None:
            attention_mask = attention_mask[:, -S:]

        convolution_state = state = None
        if cache_params is not None:
            assert self.layer_idx is not None, "`layer_idx` is needed to generate with a cache"
            convolution_state, state = cache_params.get_cache(layer_idx=self.layer_idx, empty_value=(None, None))

        x = self.input_projection(x)
        x, f, g = x.split((self.convolution_size, self.num_f_heads, self.g_size), dim=-1)

        f, _ = self.decay_gate(f, final_exponential=True, output_dtype=f.dtype)

        if self.convolution is not None:
            x, convolution_state = self.convolution(
                x=x,
                input_state=convolution_state,
                attention_mask=attention_mask,
                output_state=cache_params is not None,
            )

        q, k, v = x.split((self.q_size, self.k_size, self.v_size), dim=-1)

        q = q.view(B, S, self.num_q_heads, self.k_head_dim)
        k = k.view(B, S, self.num_k_heads, self.k_head_dim)
        v = v.view(B, S, self.num_v_heads, self.v_head_dim)

        if attention_mask is not None:
            # a padded position leaves the state untouched: f = 1 is `h_s = h_{s - 1}` whatever the keys and values
            # are, so the padding of a left padded sequence can't reach the tokens after it
            f = f.masked_fill(attention_mask[..., None] == 0, 1)

        x, state = m2rnn(
            query=q,
            key=k,
            value=v,
            weight=self.state_weight,
            forget_input=f,
            input_state=state,
            gradient_clipping=self.gradient_clipping,
        )

        if self.use_residual:
            x = x + v.repeat_interleave(self.num_heads // self.num_v_heads, dim=-2) * self.D

        if cache_params is not None:
            cache_params.update(
                states=(
                    GenerationState(state=convolution_state, method=ConstantCache, num_tokens_added=S),
                    GenerationState(state=state, method=ConstantCache, num_tokens_added=S),
                ),
                layer_idx=self.layer_idx,
            )

        g = g.view(B, S, self.num_g_heads, self.v_head_dim)
        g = g.repeat_interleave(self.num_heads // self.num_g_heads, dim=-2)

        x = x.flatten(-2, -1)
        x = x * silu(g.flatten(-2, -1))
        x = self.norm(x)
        x = self.output_projection(x)

        return x

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # the state starts out carried over unchanged: every head's transition weight is the identity
        weight = self.state_weight
        identity = torch.eye(self.v_head_dim, dtype=weight.dtype, device=weight.device)
        identity = identity.expand(self.num_weight_heads, -1, -1)

        if isinstance(weight, DTensor):
            # FSDP can shard the parameter along any of its dimensions, and a shard of the identity isn't one, so the
            # identity is built whole and redistributed to the parameter's placements (which only slices it)
            identity = DTensor.from_local(
                identity.contiguous(), weight.device_mesh, [Replicate()] * len(weight.placements), run_check=False
            ).redistribute(device_mesh=weight.device_mesh, placements=weight.placements)

        weight.copy_(identity)
        mark_parameter_as_initialized(self.state_weight)

        if self.use_residual:
            nn.init.ones_(self.D)
            mark_parameter_as_initialized(self.D)

    def extra_repr(self) -> str:
        return f"gradient_clipping={self.gradient_clipping}, state_weight={tuple(self.state_weight.shape)}"
