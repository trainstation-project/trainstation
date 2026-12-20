import pytest
import torch
from pydantic import ValidationError

from trainstation.generation_cache import GenerationCache
from trainstation.modeling_utils import (
    AttentionMaskInfo,
    Linear,
    NormalInit,
    PositionInfo,
    RoPE,
    SoftmaxAttention,
    interleave_query_key_value_tensor_for_attention,
    split_query_key_value_tensor_for_attention,
)


_HIDDEN_SIZE = 16
_NUM_HEADS = 4
_NUM_KEY_VALUE_HEADS = 2
_HEAD_DIM = 4


def _attention_config(layer_idx: int | None = 0, causal: bool = True, **kwargs) -> SoftmaxAttention.Config:
    attention_gate = kwargs.get("attention_gate", False)
    input_size = (_NUM_HEADS + 2 * _NUM_KEY_VALUE_HEADS + (_NUM_HEADS if attention_gate else 0)) * _HEAD_DIM

    return SoftmaxAttention.Config(
        **{
            "input_projection": Linear.Config(
                in_features=_HIDDEN_SIZE, out_features=input_size, weight_initializer=NormalInit.Config(std=0.3)
            ),
            "output_projection": Linear.Config(in_features=_NUM_HEADS * _HEAD_DIM, out_features=_HIDDEN_SIZE),
            "num_attention_heads": _NUM_HEADS,
            "num_key_value_heads": _NUM_KEY_VALUE_HEADS,
            "head_dim": _HEAD_DIM,
            "causal": causal,
            **kwargs,
        }
    ).with_inferred(layer_idx=layer_idx)


def _get_position_info(sequence_length: int, offset: int = 0) -> PositionInfo:
    cos, sin = RoPE.Config(max_position_embeddings=32, base=10000).with_inferred(head_dim=_HEAD_DIM)()(
        offset + sequence_length
    )
    return PositionInfo(rope_cos_sin=(cos[offset:].double(), sin[offset:].double()))


def _reference(attention: SoftmaxAttention, x: torch.Tensor, causal: bool, attention_gate: bool) -> torch.Tensor:
    """attention computed head by head"""

    B, S, _ = x.size()
    group = _NUM_HEADS // _NUM_KEY_VALUE_HEADS

    # every key / value head is stored after its group of query heads (and the attention gate after them)
    h = attention.input_projection(x).view(B, S, _NUM_KEY_VALUE_HEADS, -1)
    q = h[..., : group * _HEAD_DIM].reshape(B, S, _NUM_HEADS, _HEAD_DIM)
    k = h[..., group * _HEAD_DIM : (group + 1) * _HEAD_DIM]
    v = h[..., (group + 1) * _HEAD_DIM : (group + 2) * _HEAD_DIM]
    if attention_gate:
        g = h[..., (group + 2) * _HEAD_DIM :].reshape(B, S, _NUM_HEADS, _HEAD_DIM)

    outputs = []
    for head in range(_NUM_HEADS):
        scores = q[:, :, head] @ k[:, :, head // group].transpose(1, 2) / _HEAD_DIM**0.5
        if causal:
            scores = scores.masked_fill(~torch.ones(S, S, dtype=torch.bool).tril(), float("-inf"))

        output = scores.softmax(-1) @ v[:, :, head // group]
        if attention_gate:
            output = output * torch.sigmoid(g[:, :, head])

        outputs.append(output)

    return attention.output_projection(torch.cat(outputs, dim=-1))


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("attention_gate", [False, True])
def test_attention_matches_reference(causal: bool, attention_gate: bool) -> None:
    torch.manual_seed(0)
    attention = _attention_config(causal=causal, attention_gate=attention_gate, use_rope=False)().double()
    x = torch.randn(2, 5, _HIDDEN_SIZE, dtype=torch.float64)

    assert torch.allclose(attention(x), _reference(attention, x, causal, attention_gate))


@pytest.mark.parametrize("exclusive_self_attention", [False, True])
def test_attention_forward_backward(exclusive_self_attention: bool) -> None:
    attention = _attention_config(exclusive_self_attention=exclusive_self_attention)().double()
    x = torch.randn(2, 7, _HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)

    y = attention(x, position_info=_get_position_info(7))
    y.sum().backward()

    assert y.size() == x.size()
    assert all(torch.isfinite(p.grad).all() for p in [x, *attention.parameters()])


def test_attention_is_causal() -> None:
    attention = _attention_config()().double()
    x = torch.randn(1, 7, _HIDDEN_SIZE, dtype=torch.float64)

    x_changed = x.clone()
    x_changed[:, 4:] += 1

    y = attention(x, position_info=_get_position_info(7))
    y_changed = attention(x_changed, position_info=_get_position_info(7))

    assert torch.allclose(y[:, :4], y_changed[:, :4])
    assert not torch.allclose(y[:, 4:], y_changed[:, 4:])


def test_attention_generation_matches_full_sequence() -> None:
    attention = _attention_config()().double()
    x = torch.randn(2, 6, _HIDDEN_SIZE, dtype=torch.float64)

    full = attention(x, position_info=_get_position_info(6))

    cache_params = GenerationCache()
    outputs = [
        attention(x[:, s : s + 1], cache_params=cache_params, position_info=_get_position_info(1, offset=s))
        for s in range(6)
    ]

    assert torch.allclose(torch.cat(outputs, dim=1), full)


def test_attention_padding_mask() -> None:
    attention = _attention_config(use_rope=False)().double()
    x = torch.randn(2, 5, _HIDDEN_SIZE, dtype=torch.float64)

    # the first sequence is left padded by 2 tokens
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    padded = attention(x, attention_mask_info=AttentionMaskInfo(attention_mask=attention_mask))

    assert torch.allclose(padded[0, 2:], attention(x[:1, 2:])[0])
    assert torch.allclose(padded[1], attention(x[1:])[0])


def test_attention_generation_needs_layer_idx() -> None:
    attention = _attention_config(layer_idx=None)().double()
    x = torch.randn(1, 1, _HIDDEN_SIZE, dtype=torch.float64)

    with pytest.raises(AssertionError, match="layer_idx"):
        attention(x, cache_params=GenerationCache(), position_info=_get_position_info(1))


@pytest.mark.parametrize(
    "update,match",
    [
        ({"input_projection": {"out_features": 24}}, "input_projection should output"),
        ({"attention_gate": True}, "input_projection should output"),
        ({"output_projection": {"in_features": 8}}, "output_projection should take every head"),
        ({"output_projection": {"out_features": 8}}, "the attention should output its input size"),
        ({"num_key_value_heads": 3}, "should be a multiple of"),
        ({"sliding_window": 4}, "sliding window"),
    ],
)
def test_attention_config_checks_the_sizes(update: dict, match: str) -> None:
    config = _attention_config().model_dump()

    for key, value in update.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value

    with pytest.raises(ValidationError, match=match):
        SoftmaxAttention.Config(**config)


def test_attention_from_yaml() -> None:
    attention = SoftmaxAttention.Config(
        **{
            "input_projection": {"in_features": _HIDDEN_SIZE, "out_features": 32, "bias": False},
            "output_projection": {"in_features": 16, "out_features": _HIDDEN_SIZE, "bias": False},
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
        }
    )()

    assert attention.head_dim == 4
    assert attention.input_projection.bias is None


def test_attention_efficient_initialization() -> None:
    config = _attention_config()

    with torch.device("meta"):
        attention = config()

    attention = attention.to_empty(device="cpu")
    for module in attention.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()

    assert all(torch.isfinite(p).all() for p in attention.parameters())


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
    head_dim = _HIDDEN_SIZE // _NUM_HEADS

    attention = SoftmaxAttention.Config(
        input_projection=Linear.Config(
            in_features=_HIDDEN_SIZE, out_features=(_NUM_HEADS + 2 * _NUM_KEY_VALUE_HEADS) * head_dim
        ),
        output_projection=Linear.Config(in_features=_HIDDEN_SIZE, out_features=_HIDDEN_SIZE),
        num_attention_heads=_NUM_HEADS,
        num_key_value_heads=_NUM_KEY_VALUE_HEADS,
        head_dim=head_dim,
        use_rope=False,
    )()

    state_dict = attention.state_dict()

    input_projection_weight = state_dict["input_projection.weight"]
    query_key_value_weight = _split_and_interleave(input_projection_weight, _NUM_HEADS, _NUM_KEY_VALUE_HEADS, head_dim)
    assert (input_projection_weight == query_key_value_weight).all()

    input_projection_bias = state_dict["input_projection.bias"]
    query_key_value_bias = _split_and_interleave(input_projection_bias, _NUM_HEADS, _NUM_KEY_VALUE_HEADS, head_dim)
    assert (input_projection_bias == query_key_value_bias).all()


@pytest.mark.parametrize("causal,sliding_window", [(False, None), (True, None), (True, 3), (True, 100)])
@pytest.mark.parametrize("backward", [False, True])
def test_softmax_attention_flops(causal: bool, sliding_window: int | None, backward: bool) -> None:
    sequence_length = 8
    config = _attention_config(causal=causal)
    # SDPA has no sliding window, the config is copied without validation
    config = config.model_copy(update={"sliding_window": sliding_window})

    # a multiply-add per weight and token in forward, twice that in backward
    projection_flops = _HIDDEN_SIZE * (_NUM_HEADS + 2 * _NUM_KEY_VALUE_HEADS) * _HEAD_DIM
    projection_flops += _NUM_HEADS * _HEAD_DIM * _HIDDEN_SIZE
    projection_flops *= (4 if backward else 2) * sequence_length

    # the keys every query attends to
    window = sequence_length if sliding_window is None else sliding_window
    num_attended_pairs = sum(min(window, i + 1) if causal else sequence_length for i in range(sequence_length))

    # q @ k^T and the attention weights @ v in forward, 5 / 2 of that in backward
    attention_flops = 2 * 2 * num_attended_pairs * _NUM_HEADS * _HEAD_DIM
    if backward:
        attention_flops = attention_flops * 5 / 2

    assert config.get_num_flops(sequence_length, backward=backward) == projection_flops + attention_flops
