import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ValidationError

from trainstation.constants import MOE_ROUTER_AUX_LOSS
from trainstation.generation_cache import GenerationCache
from trainstation.modeling_utils import (
    GELU,
    GLU,
    M2RNN,
    MLP,
    AdditiveResidual,
    AttentionMaskInfo,
    DepthwiseCausalConvolution,
    Dropout,
    Embedding,
    Experts,
    LearnedPositionEmbedding,
    Linear,
    LMHead,
    MoE,
    NormalInit,
    PositionInfo,
    RMSNorm,
    RoPE,
    SiLU,
    SoftmaxAttention,
    SoftplusDecayGate,
    SwitchLossLoadBalancer,
    Transformer,
    TransformerBlock,
    YaRNScaledRoPE,
    get_autoregressive_language_modeling_loss,
)


_VOCAB_SIZE = 32
_HIDDEN_SIZE = 16
_NUM_HEADS = 4
_NUM_KEY_VALUE_HEADS = 2
_HEAD_DIM = 4
_NUM_LAYERS = 2

_NORMAL = NormalInit.Config(std=0.1)


def _attention_config(use_rope: bool = True, **kwargs) -> SoftmaxAttention.Config:
    return SoftmaxAttention.Config(
        input_projection=Linear.Config(
            in_features=_HIDDEN_SIZE,
            out_features=(_NUM_HEADS + 2 * _NUM_KEY_VALUE_HEADS) * _HEAD_DIM,
            weight_initializer=_NORMAL,
        ),
        output_projection=Linear.Config(
            in_features=_NUM_HEADS * _HEAD_DIM, out_features=_HIDDEN_SIZE, weight_initializer=_NORMAL
        ),
        num_attention_heads=_NUM_HEADS,
        num_key_value_heads=_NUM_KEY_VALUE_HEADS,
        head_dim=_HEAD_DIM,
        use_rope=use_rope,
        **kwargs,
    )


def _m2rnn_config() -> M2RNN.Config:
    """an M2RNN of 4 heads of every kind, so it mixes the sequence like the attention does"""

    convolution_size = 3 * _NUM_HEADS * _HEAD_DIM

    return M2RNN.Config(
        input_projection=Linear.Config(
            in_features=_HIDDEN_SIZE,
            out_features=convolution_size + _NUM_HEADS + _NUM_HEADS * _HEAD_DIM,
            weight_initializer=_NORMAL,
        ),
        output_projection=Linear.Config(
            in_features=_NUM_HEADS * _HEAD_DIM, out_features=_HIDDEN_SIZE, weight_initializer=_NORMAL
        ),
        decay_gate=SoftplusDecayGate.Config(output_size=_NUM_HEADS),
        convolution=DepthwiseCausalConvolution.Config(hidden_size=convolution_size, kernel_size=4),
        norm=RMSNorm.Config(normalized_shape=_NUM_HEADS * _HEAD_DIM),
        k_head_dim=_HEAD_DIM,
        v_head_dim=_HEAD_DIM,
        num_q_heads=_NUM_HEADS,
        num_k_heads=_NUM_HEADS,
        num_v_heads=_NUM_HEADS,
        num_f_heads=_NUM_HEADS,
        num_g_heads=_NUM_HEADS,
        num_weight_heads=_NUM_HEADS,
    )


def _mlp_config() -> MLP.Config:
    return MLP.Config(
        up_projection=Linear.Config(in_features=_HIDDEN_SIZE, out_features=24, weight_initializer=_NORMAL),
        down_projection=Linear.Config(in_features=12, out_features=_HIDDEN_SIZE, weight_initializer=_NORMAL),
        activation=GLU.Config(activation=SiLU.Config()),
    )


def _moe_config() -> MoE.Config:
    return MoE.Config(
        router=Linear.Config(in_features=_HIDDEN_SIZE, out_features=4, bias=False),
        up_projection=Experts.Config(num_experts=4, in_features=_HIDDEN_SIZE, out_features=16),
        down_projection=Experts.Config(num_experts=4, in_features=8, out_features=_HIDDEN_SIZE),
        activation=GLU.Config(activation=SiLU.Config()),
        num_experts_per_tok=2,
        load_balancer=SwitchLossLoadBalancer.Config(),
    )


def _block_config(mlp_block: MLP.Config | MoE.Config | None = None, **kwargs) -> TransformerBlock.Config:
    return TransformerBlock.Config(
        sequence_mixer_norm=RMSNorm.Config(normalized_shape=_HIDDEN_SIZE),
        sequence_mixer=_attention_config(**kwargs),
        mlp_block_norm=RMSNorm.Config(normalized_shape=_HIDDEN_SIZE),
        mlp_block=_mlp_config() if mlp_block is None else mlp_block,
    )


def _transformer_config(block: TransformerBlock.Config | None = None, **kwargs) -> Transformer.Config:
    block = _block_config() if block is None else block

    return Transformer.Config(
        **{
            "embedding": Embedding.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_HIDDEN_SIZE),
            # a single block config shared by every layer
            "blocks": [block] * _NUM_LAYERS,
            "norm": RMSNorm.Config(normalized_shape=_HIDDEN_SIZE),
            "position_embedding": RoPE.Config(max_position_embeddings=64, base=10000),
            **kwargs,
        }
    )


def _get_transformer(**kwargs) -> Transformer:
    torch.manual_seed(0)
    return _transformer_config(**kwargs)().double()


def _reference(transformer: Transformer, input_ids: torch.Tensor) -> torch.Tensor:
    """the transformer computed from its modules"""

    position_info = PositionInfo(rope_cos_sin=transformer.rope(input_ids.size(1)))

    x = transformer.embedding(input_ids)
    for block in transformer.blocks:
        x = x + block.sequence_mixer(block.sequence_mixer_norm(x), position_info=position_info)
        x = x + block.mlp_block(block.mlp_block_norm(x))

    return F.linear(transformer.norm(x), transformer.embedding.weight)


def test_transformer_matches_reference() -> None:
    transformer = _get_transformer()
    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 7))

    output = transformer(input_ids)

    assert output.logits.size() == (2, 7, _VOCAB_SIZE)
    assert torch.allclose(output.logits, _reference(transformer, input_ids))


def test_transformer_forward_backward() -> None:
    transformer = _get_transformer(
        lm_head=LMHead.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_HIDDEN_SIZE),
        embedding_dropout=Dropout.Config(p=0.1),
        m_emb=2,
        m_width=4,
    )
    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 7))

    transformer(input_ids).logits.sum().backward()

    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in transformer.parameters())


def test_transformer_tied_lm_head() -> None:
    tied = _get_transformer()
    assert not hasattr(tied, "lm_head")

    untied = _get_transformer(lm_head=LMHead.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_HIDDEN_SIZE))
    assert untied.lm_head.weight.size() == untied.embedding.weight.size()

    input_ids = torch.randint(0, _VOCAB_SIZE, (1, 5))
    output = untied(input_ids)
    assert torch.allclose(output.logits, untied.lm_head(output.last_hidden_state))


def test_transformer_multipliers() -> None:
    transformer = _get_transformer()
    scaled = _get_transformer(m_width=4)
    input_ids = torch.randint(0, _VOCAB_SIZE, (1, 5))

    assert torch.allclose(scaled(input_ids).logits, transformer(input_ids).logits / 4)

    # the residual multiplier scales the sequence mixer and MLP block outputs
    residual_connection = AdditiveResidual.Config(multiplier=0)
    block = _block_config().model_copy(
        update={
            "sequence_mixer_residual_connection": residual_connection,
            "mlp_residual_connection": residual_connection,
        }
    )
    transformer = _get_transformer(block=block)

    output = transformer(input_ids)
    assert torch.allclose(output.last_hidden_state, transformer.norm(transformer.embedding(input_ids)))


def test_transformer_is_causal() -> None:
    transformer = _get_transformer()
    input_ids = torch.randint(0, _VOCAB_SIZE, (1, 7))

    changed = input_ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % _VOCAB_SIZE

    logits = transformer(input_ids).logits
    changed_logits = transformer(changed).logits

    assert torch.allclose(logits[:, :4], changed_logits[:, :4])
    assert not torch.allclose(logits[:, 4:], changed_logits[:, 4:])


@pytest.mark.parametrize("position_embedding", [False, True])
def test_transformer_generation_matches_full_sequence(position_embedding: bool) -> None:
    kwargs = {}
    if position_embedding:
        # learned absolute positions instead of RoPE
        kwargs = dict(
            block=_block_config(use_rope=False),
            position_embedding=LearnedPositionEmbedding.Config(max_position_embeddings=16, embedding_dim=_HIDDEN_SIZE),
        )

    transformer = _get_transformer(**kwargs)
    assert hasattr(transformer, "rope") != position_embedding

    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 6))
    full = transformer(input_ids).logits

    # the prompt, then one token at a time from the cache
    cache_params = GenerationCache()
    logits = [transformer(input_ids[:, :3], cache_params=cache_params).logits]
    for s in range(3, 6):
        logits.append(transformer(input_ids[:, s : s + 1], cache_params=cache_params).logits)

    assert torch.allclose(torch.cat(logits, dim=1), full)


def test_transformer_left_padding_matches_unpadded() -> None:
    transformer = _get_transformer()
    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 5))

    # the first sequence is left padded by 2 tokens, its positions start after the padding
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    padded = transformer(input_ids, attention_mask_info=AttentionMaskInfo(attention_mask=attention_mask)).logits

    assert torch.allclose(padded[0, 2:], transformer(input_ids[:1, 2:]).logits[0])
    assert torch.allclose(padded[1], transformer(input_ids[1:]).logits[0])


def test_transformer_blocks_get_their_layer_idx() -> None:
    transformer = _get_transformer(block=_block_config(mlp_block=_moe_config()))

    assert [block.layer_idx for block in transformer.blocks] == list(range(_NUM_LAYERS))
    assert [block.sequence_mixer.layer_idx for block in transformer.blocks] == list(range(_NUM_LAYERS))

    # the shared block config is untouched
    assert transformer.config.blocks[0]._layer_idx is None
    assert transformer.config.blocks[0].sequence_mixer._layer_idx is None

    # the MoE's losses are named by the layer
    extra_metrics = transformer(torch.randint(0, _VOCAB_SIZE, (2, 5))).extra_metrics
    assert {f"{MOE_ROUTER_AUX_LOSS}/layer-{i}" for i in range(_NUM_LAYERS)} <= set(extra_metrics)


def test_layer_idx_cant_be_specified() -> None:
    # inferred by the Transformer, not part of the configuration
    with pytest.raises(ValidationError):
        _attention_config(layer_idx=1)

    with pytest.raises(ValidationError):
        SoftmaxAttention.Config.model_validate({**_attention_config().model_dump(), "_layer_idx": 1})

    assert "layer_idx" not in str(_transformer_config(block=_block_config(mlp_block=_moe_config())).model_dump())

    with pytest.raises(AssertionError, match="isn't inferred"):
        _mlp_config().with_inferred(layer_idx=0)


def test_transformer_from_yaml() -> None:
    norm = {"type": "RMSNorm", "normalized_shape": _HIDDEN_SIZE}
    block = {
        "sequence_mixer_norm": norm,
        "sequence_mixer": {
            "input_projection": {"in_features": _HIDDEN_SIZE, "out_features": 32, "bias": False},
            "output_projection": {"in_features": 16, "out_features": _HIDDEN_SIZE, "bias": False},
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
        },
        "mlp_block_norm": norm,
        "mlp_block": {
            "type": "MLP",
            "up_projection": {"in_features": _HIDDEN_SIZE, "out_features": 24},
            "down_projection": {"in_features": 12, "out_features": _HIDDEN_SIZE},
            "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        },
    }

    # the second block's MLP uses GELU
    gelu_mlp_block = {
        **block["mlp_block"],
        "up_projection": {"in_features": _HIDDEN_SIZE, "out_features": 12},
        "activation": {"type": "GELU"},
    }

    config = Transformer.Config(
        embedding={"num_embeddings": _VOCAB_SIZE, "embedding_dim": _HIDDEN_SIZE},
        blocks=[block, {**block, "mlp_block": gelu_mlp_block}],
        norm=norm,
        position_embedding={
            "type": "YaRNScaledRoPE",
            "max_position_embeddings": 128,
            "base": 10000,
            "scale": 2,
            "original_max_position_embeddings": 64,
            "extrapolation_factor": 1,
            "attn_factor": 1,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    )

    assert Transformer.Config(**config.model_dump()) == config

    transformer = config()
    # the `type` key picked YaRN, its head_dim is inferred from the attentions (and not dumped)
    assert type(transformer.rope) is YaRNScaledRoPE
    assert transformer.rope.head_dim == 4
    assert "head_dim" not in config.model_dump()["position_embedding"]
    assert type(transformer.blocks[0].mlp_block.activation) is GLU
    assert type(transformer.blocks[1].mlp_block.activation) is GELU
    assert transformer(torch.randint(0, _VOCAB_SIZE, (1, 5))).logits.size() == (1, 5, _VOCAB_SIZE)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"norm": RMSNorm.Config(normalized_shape=8)}, "norm should be of the embedding size"),
        ({"embedding": Embedding.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=8)}, "block 0"),
        ({"lm_head": LMHead.Config(num_embeddings=8, embedding_dim=_HIDDEN_SIZE)}, "vocabulary"),
        (
            {
                "block": _block_config(use_rope=False),
                "position_embedding": LearnedPositionEmbedding.Config(max_position_embeddings=16, embedding_dim=8),
            },
            "position_embedding should be of the embedding size",
        ),
        ({"position_embedding": None}, "should be RoPE since an attention uses RoPE"),
        (
            {
                "position_embedding": LearnedPositionEmbedding.Config(
                    max_position_embeddings=16, embedding_dim=_HIDDEN_SIZE
                )
            },
            "should be RoPE since an attention uses RoPE",
        ),
        ({"block": _block_config(use_rope=False)}, "no attention uses RoPE"),
        # a base config builds nothing, the data names the position embedding
        ({"position_embedding": {"max_position_embeddings": 16}}, "`type` is needed"),
        ({"blocks": []}, "needs a block"),
    ],
)
def test_transformer_config_checks(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _transformer_config(**kwargs)


@pytest.mark.parametrize(
    "update,match",
    [
        ({"sequence_mixer_norm": {"type": "RMSNorm", "normalized_shape": 8}}, "sequence_mixer_norm"),
        ({"mlp_block_norm": {"type": "RMSNorm", "normalized_shape": 8}}, "mlp_block_norm"),
        (
            {
                # an MLP of size 8
                "mlp_block": {
                    "type": "MLP",
                    "up_projection": {"in_features": 8, "out_features": 24},
                    "down_projection": {"in_features": 12, "out_features": 8},
                    "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
                }
            },
            "mlp_block should take",
        ),
    ],
)
def test_transformer_block_config_checks(update: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        TransformerBlock.Config(**(_block_config().model_dump() | update))


def test_transformer_efficient_initialization() -> None:
    config = _transformer_config(lm_head=LMHead.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_HIDDEN_SIZE))

    with torch.device("meta"):
        transformer = config()

    transformer = transformer.to_empty(device="cpu")
    for module in transformer.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()

    assert all(torch.isfinite(p).all() for p in transformer.parameters())
    assert torch.isfinite(transformer(torch.randint(0, _VOCAB_SIZE, (1, 5))).logits).all()


_SEQUENCE_LENGTH = 64


def _attention_flops(backward: bool) -> float:
    # q @ k^T and the attention weights @ v for every head and layer, multiply-adds over the causal (query, key) pairs
    # in forward, 5 / 2 of that in backward
    num_attended_pairs = _SEQUENCE_LENGTH * (_SEQUENCE_LENGTH + 1) // 2
    num_flops = _NUM_LAYERS * 2 * 2 * _NUM_HEADS * _HEAD_DIM * num_attended_pairs
    return num_flops * 5 / 2 if backward else num_flops


def _matmul_flops(matmuls: list[nn.Module], backward: bool) -> int:
    """FLOPs of the weights of the matmuls (biases are additions), every token goes through every weight, a
    multiply-add in forward and twice that in backward"""

    return (4 if backward else 2) * _SEQUENCE_LENGTH * sum(matmul.weight.numel() for matmul in matmuls)


def test_transformer_active_parameters_with_moe() -> None:
    transformer = _transformer_config(block=_block_config(mlp_block=_moe_config()))()

    experts = [module for module in transformer.modules() if isinstance(module, Experts)]
    num_expert_parameters = sum(parameter.numel() for module in experts for parameter in module.parameters())
    num_parameters = sum(parameter.numel() for parameter in transformer.parameters())

    # every token goes through 2 of the 4 experts
    assert transformer.config.get_num_parameters(active=False) == num_parameters
    assert transformer.config.get_num_parameters(active=True) == (
        num_parameters - num_expert_parameters + num_expert_parameters * 2 // 4
    )


@pytest.mark.parametrize("backward", [False, True])
def test_transformer_flops(backward: bool) -> None:
    # with a tied LM head, the token embedding is a matmul (the LM head)
    transformer = _transformer_config()()
    linears = [module for module in transformer.modules() if isinstance(module, Linear)]

    assert transformer.config.get_num_flops(_SEQUENCE_LENGTH, backward=backward) == (
        _matmul_flops([*linears, transformer.embedding], backward=backward) + _attention_flops(backward=backward)
    )

    # the embedding lookup of an untied LM head isn't a matmul
    transformer = _transformer_config(lm_head=LMHead.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_HIDDEN_SIZE))()

    assert transformer.config.get_num_flops(_SEQUENCE_LENGTH, backward=backward) == (
        _matmul_flops([*linears, transformer.lm_head], backward=backward) + _attention_flops(backward=backward)
    )


@pytest.mark.parametrize("backward", [False, True])
def test_transformer_flops_with_moe(backward: bool) -> None:
    transformer = _transformer_config(block=_block_config(mlp_block=_moe_config()))()
    linears = [module for module in transformer.modules() if isinstance(module, Linear)]
    experts = [module for module in transformer.modules() if isinstance(module, Experts)]

    # every token goes through 2 of the 4 experts
    num_flops = _matmul_flops([*linears, transformer.embedding], backward=backward)
    num_flops += _matmul_flops(experts, backward=backward) * 2 // 4

    assert transformer.config.get_num_flops(_SEQUENCE_LENGTH, backward=backward) == (
        num_flops + _attention_flops(backward=backward)
    )


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"lm_head": LMHead.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_HIDDEN_SIZE)}, {"m_width": 4}],
    ids=["tied", "untied", "m_width"],
)
def test_transformer_loss_without_logits_matches_the_loss_of_the_logits(kwargs: dict) -> None:
    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 7))
    labels = torch.randint(0, _VOCAB_SIZE, (2, 7))
    labels[0, :3] = -100

    transformer = _get_transformer(**kwargs)
    output = transformer(input_ids, compute_logits=False)
    assert output.logits is None

    loss = get_autoregressive_language_modeling_loss(
        output.last_hidden_state, transformer.get_lm_head_weight(), labels, num_chunks=3
    )
    loss.backward()

    reference = _get_transformer(**kwargs)
    reference_output = reference(input_ids)

    # the last hidden state is the input of the LM head
    assert torch.allclose(
        reference_output.logits, F.linear(reference_output.last_hidden_state, reference.get_lm_head_weight())
    )

    reference_loss = F.cross_entropy(
        reference_output.logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum"
    )
    reference_loss.backward()

    assert torch.allclose(loss, reference_loss)

    for (name, parameter), reference_parameter in zip(transformer.named_parameters(), reference.parameters()):
        assert torch.allclose(parameter.grad, reference_parameter.grad), name


def _hybrid_transformer_config() -> Transformer.Config:
    """the first block mixes the sequence with an M2RNN, the second with a softmax attention"""

    m2rnn_block = _block_config().model_copy(update={"sequence_mixer": _m2rnn_config()})

    return _transformer_config().model_copy(update={"blocks": [m2rnn_block, _block_config()]})


def test_hybrid_transformer_forward_backward() -> None:
    torch.manual_seed(0)
    transformer = _hybrid_transformer_config()().double()
    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 8))

    assert [type(block.sequence_mixer).__name__ for block in transformer.blocks] == ["M2RNN", "SoftmaxAttention"]
    # the M2RNN has no position embedding, the attention still uses RoPE
    assert transformer.config.get_rope_dim() == _HEAD_DIM

    output = transformer(input_ids)
    output.logits.sum().backward()

    assert output.logits.size() == (2, 8, _VOCAB_SIZE)
    assert all(torch.isfinite(parameter.grad).all() for parameter in transformer.parameters())


def test_hybrid_transformer_generation_matches_full_sequence() -> None:
    torch.manual_seed(0)
    transformer = _hybrid_transformer_config()().double()
    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 6))

    full = transformer(input_ids).logits

    cache_params = GenerationCache()
    outputs = [transformer(input_ids[:, s : s + 1], cache_params=cache_params).logits for s in range(6)]

    assert torch.allclose(torch.cat(outputs, dim=1), full)


def test_transformer_without_an_attention_has_no_rope() -> None:
    m2rnn_block = _block_config().model_copy(update={"sequence_mixer": _m2rnn_config()})
    config = _transformer_config().model_copy(update={"blocks": [m2rnn_block] * _NUM_LAYERS})

    with pytest.raises(ValidationError, match="no attention uses RoPE"):
        Transformer.Config(**config.model_dump())

    config = Transformer.Config(**{**config.model_dump(), "position_embedding": None})

    assert config.get_rope_dim() is None

    torch.manual_seed(0)
    transformer = config().double()

    assert torch.isfinite(transformer(torch.randint(0, _VOCAB_SIZE, (2, 5))).logits).all()
