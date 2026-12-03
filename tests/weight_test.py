import torch

from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.sequence_mixer_blocks.softmax_attention import (
    SoftmaxAttention,
    interleave_query_key_value_tensor_for_attention,
    split_query_key_value_tensor_for_attention,
)


# the attention of lm-engine's dense test config (`tests/utils.py::get_dense_test_config`)
_HIDDEN_SIZE = 32
_NUM_ATTENTION_HEADS = 4
_NUM_KEY_VALUE_HEADS = 2


def _split_and_interleave(
    input_projection_tensor: torch.Tensor, num_heads: int, num_key_value_heads: int, head_dim: int
) -> torch.Tensor:
    query_weight, key_weight, value_weight = split_query_key_value_tensor_for_attention(
        input_projection_tensor, num_heads, num_key_value_heads
    )

    query_key_value_weight = interleave_query_key_value_tensor_for_attention(
        query_weight, key_weight, value_weight, num_heads, num_key_value_heads, head_dim
    )

    return query_key_value_weight


def test_query_key_value_weight_loading_and_saving() -> None:
    # lm-engine's test config uses learned absolute position embeddings, so no RoPE in the attention
    head_dim = _HIDDEN_SIZE // _NUM_ATTENTION_HEADS

    attention = SoftmaxAttention.Config(
        input_projection=ParameterizedLinear.Config(
            in_features=_HIDDEN_SIZE, out_features=(_NUM_ATTENTION_HEADS + 2 * _NUM_KEY_VALUE_HEADS) * head_dim
        ),
        output_projection=ParameterizedLinear.Config(in_features=_HIDDEN_SIZE, out_features=_HIDDEN_SIZE),
        num_attention_heads=_NUM_ATTENTION_HEADS,
        num_key_value_heads=_NUM_KEY_VALUE_HEADS,
        use_rope=False,
        layer_idx=1,
    )()

    state_dict = attention.state_dict()

    input_projection_weight = state_dict["input_projection.weight"]
    query_key_value_weight = _split_and_interleave(
        input_projection_weight, _NUM_ATTENTION_HEADS, _NUM_KEY_VALUE_HEADS, head_dim
    )
    assert (input_projection_weight == query_key_value_weight).all()

    input_projection_bias = state_dict["input_projection.bias"]
    query_key_value_bias = _split_and_interleave(
        input_projection_bias, _NUM_ATTENTION_HEADS, _NUM_KEY_VALUE_HEADS, head_dim
    )
    assert (input_projection_bias == query_key_value_bias).all()
