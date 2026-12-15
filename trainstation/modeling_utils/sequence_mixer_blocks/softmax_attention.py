from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import PrivateAttr
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.experimental import register_sharding

from trainstation.config_utils import BuildableArgs
from trainstation.generation_cache import GenerationCache, GenerationState, LinearCache
from trainstation.math import divide_if_divisible
from trainstation.modeling_utils.activations import sigmoid
from trainstation.modeling_utils.attention_mask_info import (
    AttentionMaskInfo,
    _prepare_causal_attention_mask,
    resolve_attention_and_position_info,
)
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.init_utils import InitContext
from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.position_embedding import PositionInfo, apply_rotary_pos_emb


ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD = "1 / sqrt(head_dim)"
ATTENTION_MULTIPLIER_INVERSE_METHOD = "1 / head_dim"


# DTensor has sharding strategies for the CUDA kernels of SDPA but not for the CPU one: every sequence of the batch is
# attended on its own, so the batch can be sharded (the arguments are in (batch, heads, sequence, head_dim) layout),
# or everything replicated
def _get_sdpa_strategies(num_tensors: int, num_non_tensors: int, attn_mask: Any, num_outputs: int) -> list:
    strategies = []
    for placement in [Shard(0), Replicate()]:
        inputs = [placement] * num_tensors + [None] * num_non_tensors
        if attn_mask is not None:
            inputs.append(placement)

        strategies.append(([placement] * num_outputs, inputs))

    return strategies


@register_sharding(torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default)
def _sdpa_for_cpu_sharding(
    query, key, value, dropout_p: float = 0, is_causal: bool = False, attn_mask=None, scale: float | None = None
) -> list:
    # (query, key, value), (dropout_p, is_causal) -> (output, logsumexp)
    return _get_sdpa_strategies(num_tensors=3, num_non_tensors=2, attn_mask=attn_mask, num_outputs=2)


@register_sharding(torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default)
def _sdpa_for_cpu_backward_sharding(
    grad_out, query, key, value, out, logsumexp, dropout_p: float, is_causal: bool, attn_mask=None, scale=None
) -> list:
    # (grad_out, query, key, value, out, logsumexp), (dropout_p, is_causal) -> (grad_query, grad_key, grad_value)
    return _get_sdpa_strategies(num_tensors=6, num_non_tensors=2, attn_mask=attn_mask, num_outputs=3)


class SoftmaxAttention(BaseModule):
    class Config(BuildableArgs):
        # query, key and value projection (and the attention gate's if `attention_gate`), the query heads of a group
        # are stored next to the key and value heads of the group (see `interleave_query_key_value_tensor_for_attention`)
        input_projection: ParameterizedLinear.Config
        # output projection, back to the input size
        output_projection: ParameterizedLinear.Config
        num_attention_heads: int
        num_key_value_heads: int
        # None is the input size divided by the number of heads
        head_dim: int | None = None
        softmax_dropout: float = 0
        dropout: Dropout.Config = Dropout.Config()
        attention_multiplier: float | None = None
        attention_multiplier_method: str | None = ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD
        attention_gate: bool = False
        exclusive_self_attention: bool = False
        sliding_window: int | None = None
        # rotate the queries and keys with the cos / sin of `position_info`
        use_rope: bool = True
        # whether a token only attends to the previous tokens (a causal language model), False is bidirectional
        causal: bool = True
        # index of the layer in the generation cache (inferred by the Transformer), only needed to generate with a cache
        _layer_idx: int | None = PrivateAttr(None)

        def model_post_init(self, __context: Any) -> None:
            assert self.attention_multiplier_method in [
                ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD,
                ATTENTION_MULTIPLIER_INVERSE_METHOD,
                None,
            ]

            if self.attention_multiplier_method in [
                ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD,
                ATTENTION_MULTIPLIER_INVERSE_METHOD,
            ]:
                assert self.attention_multiplier is None
            else:
                assert self.attention_multiplier is not None

            # SDPA has no sliding window, it needs flash attention
            assert self.sliding_window is None, "sliding window attention is not supported yet"

            divide_if_divisible(
                self.num_attention_heads,
                self.num_key_value_heads,
                f"`num_attention_heads` ({self.num_attention_heads}) should be a multiple of `num_key_value_heads` "
                f"({self.num_key_value_heads})",
            )

            hidden_size = self.input_projection.in_features
            head_dim = self.get_head_dim()

            input_projection_size = (self.num_attention_heads + 2 * self.num_key_value_heads) * head_dim
            if self.attention_gate:
                input_projection_size += self.num_attention_heads * head_dim

            assert (
                self.input_projection.out_features == input_projection_size
            ), "input_projection should output the queries, keys and values (and the attention gate) of every head"
            assert (
                self.output_projection.in_features == self.num_attention_heads * head_dim
            ), "output_projection should take every head"
            assert self.output_projection.out_features == hidden_size, "the attention should output its input size"

        def resolve(self, context: InitContext) -> SoftmaxAttention.Config:
            return self.model_copy(
                update=dict(
                    input_projection=self.input_projection.resolve(context),
                    output_projection=self.output_projection.resolve(context),
                )
            )

        def get_head_dim(self) -> int:
            if self.head_dim is not None:
                return self.head_dim

            return divide_if_divisible(
                self.input_projection.in_features,
                self.num_attention_heads,
                "the input size should be divisible by `num_attention_heads` when `head_dim` is None",
            )

    def __init__(self, config: Config) -> SoftmaxAttention:
        super().__init__()

        self.config = config

        self.causal = config.causal
        self.hidden_size = config.input_projection.in_features
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.get_head_dim()
        self.attention_gate = config.attention_gate
        self.exclusive_self_attention = config.exclusive_self_attention
        self.use_rope = config.use_rope
        self.layer_idx = config._layer_idx

        if config.attention_multiplier_method == ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD:
            self.attention_multiplier = 1 / math.sqrt(self.head_dim)
        elif config.attention_multiplier_method == ATTENTION_MULTIPLIER_INVERSE_METHOD:
            self.attention_multiplier = 1 / self.head_dim
        else:
            self.attention_multiplier = config.attention_multiplier

        self.input_projection = config.input_projection()
        self.output_projection = config.output_projection()

        self.softmax_dropout_p = config.softmax_dropout
        self.dropout = config.dropout()

    def forward(
        self,
        x: torch.Tensor,
        cache_params: GenerationCache | None = None,
        attention_mask_info: AttentionMaskInfo | None = None,
        position_info: PositionInfo | None = None,
    ) -> torch.Tensor:
        attention_mask_info, position_info = resolve_attention_and_position_info(attention_mask_info, position_info)

        B, S = x.size()[:-1]

        x = self.input_projection(x)
        x = x.view(B, S, self.num_key_value_heads, -1)

        if self.attention_gate:
            q, k, v, g = x.split(
                (self.num_groups * self.head_dim, self.head_dim, self.head_dim, self.num_groups * self.head_dim),
                dim=-1,
            )

            g = g.reshape(B, S, -1, self.head_dim)
        else:
            q, k, v = x.split((self.num_groups * self.head_dim, self.head_dim, self.head_dim), dim=-1)

        q = q.reshape(B, S, -1, self.head_dim)

        if self.exclusive_self_attention:
            v_xsa = v

        if self.use_rope:
            q, k = [apply_rotary_pos_emb(i, cos_sin=position_info.rope_cos_sin) for i in (q, k)]

        if cache_params is not None:
            assert self.layer_idx is not None, "`layer_idx` is needed to generate with a cache"

            k, v = cache_params.update(
                states=(
                    GenerationState(state=k, method=LinearCache),
                    GenerationState(state=v, method=LinearCache),
                ),
                layer_idx=self.layer_idx,
            )

        query_length = q.size(1)
        key_length = k.size(1)

        attention_mask = attention_mask_info.get_causal_mask(
            query_length=query_length, key_length=key_length, dtype=q.dtype
        )
        is_causal = self.causal and attention_mask is None

        # SDPA aligns the causal mask to the top left, with a generation cache the queries are the last positions so
        # the mask needs to be aligned to the bottom right
        if is_causal and query_length != key_length:
            attention_mask = _prepare_causal_attention_mask(
                attention_mask=None, batch_size=B, query_length=query_length, key_length=key_length, device=q.device
            )
            is_causal = False

        x = F.scaled_dot_product_attention(
            query=q.transpose(1, 2),
            key=k.transpose(1, 2),
            value=v.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=self.softmax_dropout_p if self.training else 0,
            is_causal=is_causal,
            scale=self.attention_multiplier,
            enable_gqa=True,
        )

        x = x.transpose(1, 2)

        if self.exclusive_self_attention:
            x = self._compute_xsa_output(x=x, v=v_xsa)

        if self.attention_gate:
            x = x * sigmoid(g)

        x = x.flatten(-2, -1)
        x = self.output_projection(x)
        x = self.dropout(x)

        return x

    def _compute_xsa_output(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if v.size(-2) != x.size(-2):
            v = v.repeat_interleave(x.size(-2) // v.size(-2), dim=-2)

        v = v.float()
        proj_scalar = (x * v).sum(dim=-1, keepdim=True) / (v * v).sum(dim=-1, keepdim=True)

        return (x - proj_scalar * v).type_as(x)


def interleave_query_key_value_tensor_for_attention(
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    value_weight: torch.Tensor,
    num_heads: int,
    num_key_value_heads: int,
    head_dim: int,
) -> torch.Tensor:
    query_heads_per_group = num_heads // num_key_value_heads

    interleaved = []
    for i in range(num_key_value_heads):
        start_index = i * query_heads_per_group * head_dim
        end_index = start_index + query_heads_per_group * head_dim
        interleaved.append(query_weight[start_index:end_index])

        start_index = i * head_dim
        end_index = start_index + head_dim
        interleaved.append(key_weight[start_index:end_index])
        interleaved.append(value_weight[start_index:end_index])

    return torch.cat(interleaved)


def split_query_key_value_tensor_for_attention(
    query_key_value_weight: torch.Tensor, num_heads: int, num_key_value_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_heads_per_group = num_heads // num_key_value_heads
    original_shape = query_key_value_weight.shape

    query_key_value_weight = query_key_value_weight.view(num_key_value_heads, (query_heads_per_group + 2), -1)

    query_weight, key_weight, value_weight = query_key_value_weight.split((query_heads_per_group, 1, 1), 1)

    query_weight = query_weight.reshape(-1, *original_shape[1:])
    key_weight = key_weight.reshape(-1, *original_shape[1:])
    value_weight = value_weight.reshape(-1, *original_shape[1:])

    return query_weight, key_weight, value_weight
