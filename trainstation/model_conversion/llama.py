from __future__ import annotations

from typing import Any, Callable

import torch

from trainstation.modeling_utils import (
    GLU,
    MLP,
    RMSNorm,
    RoPE,
    SiLU,
    SoftmaxAttention,
    Transformer,
    interleave_query_key_value_tensor_for_attention,
    interleave_up_gate_tensor_for_mlp,
    split_query_key_value_tensor_for_attention,
    split_up_gate_tensor_for_mlp,
)
from trainstation.modeling_utils.init_utils import InitContext
from trainstation.modeling_utils.sequence_mixer_blocks.softmax_attention import (
    ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD,
)
from trainstation.packages import is_transformers_available


if is_transformers_available():
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedConfig


def _import_llama_config(original_config: LlamaConfig) -> dict:
    assert original_config.hidden_act == "silu", "only SwiGLU MLPs are supported"
    assert original_config.mlp_bias == original_config.attention_bias

    return _get_transformer_config(original_config)


def _get_transformer_config(
    original_config: PreTrainedConfig,
    attention_multiplier: float | None = None,
    m_emb: float | None = None,
    m_residual: float | None = None,
    m_width: float | None = None,
) -> dict:
    """config of the trainstation Transformer of a llama-like HF model (RMSNorm, RoPE, attention and SwiGLU MLP)"""

    rope_parameters = original_config.rope_parameters
    assert rope_parameters["rope_type"] == "default", f"rope_type ({rope_parameters['rope_type']}) isn't supported"

    hidden_size = original_config.hidden_size
    num_attention_heads = original_config.num_attention_heads
    num_key_value_heads = original_config.num_key_value_heads
    head_dim = getattr(original_config, "head_dim", None) or hidden_size // num_attention_heads
    intermediate_size = original_config.intermediate_size
    bias = original_config.attention_bias

    norm = {"type": RMSNorm.__name__, "normalized_shape": hidden_size, "eps": original_config.rms_norm_eps}

    attention = {
        "input_projection": {
            "in_features": hidden_size,
            "out_features": (num_attention_heads + 2 * num_key_value_heads) * head_dim,
            "bias": bias,
        },
        "output_projection": {
            "in_features": num_attention_heads * head_dim,
            "out_features": hidden_size,
            "bias": bias,
        },
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "softmax_dropout": original_config.attention_dropout,
    }

    if attention_multiplier is not None:
        attention["attention_multiplier_method"] = None
        attention["attention_multiplier"] = attention_multiplier

    block = {
        "sequence_mixer_norm": norm,
        "sequence_mixer": attention,
        "mlp_block_norm": norm,
        "mlp_block": {
            "type": MLP.__name__,
            # the up and gate projections of the GLU are interleaved
            "up_projection": {"in_features": hidden_size, "out_features": 2 * intermediate_size, "bias": bias},
            "down_projection": {"in_features": intermediate_size, "out_features": hidden_size, "bias": bias},
            "activation": {"type": GLU.__name__, "activation": {"type": SiLU.__name__}},
        },
        "sequence_mixer_residual_connection": {"multiplier": m_residual},
        "mlp_residual_connection": {"multiplier": m_residual},
    }

    embedding = {"num_embeddings": original_config.vocab_size, "embedding_dim": hidden_size}

    return {
        "model_type": "transformer",
        "embedding": embedding,
        "m_emb": m_emb,
        "blocks": [block] * original_config.num_hidden_layers,
        "norm": norm,
        "lm_head": None if original_config.tie_word_embeddings else embedding,
        "m_width": m_width,
        "position_embedding": {
            "type": RoPE.__name__,
            "max_position_embeddings": original_config.max_position_embeddings,
            "base": rope_parameters["rope_theta"],
        },
    }


def _import_llama_state_dict(config: dict, original_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    attention = config["blocks"][0]["sequence_mixer"]
    num_attention_heads = attention["num_attention_heads"]
    num_key_value_heads = attention["num_key_value_heads"]
    head_dim = attention["head_dim"]

    state_dict = {
        "embedding.weight": original_state_dict["model.embed_tokens.weight"],
        "norm.weight": original_state_dict["model.norm.weight"],
    }

    if config["lm_head"] is not None:
        state_dict["lm_head.weight"] = original_state_dict["lm_head.weight"]

    for layer_idx in range(len(config["blocks"])):
        prefix = f"blocks.{layer_idx}."
        original_prefix = f"model.layers.{layer_idx}."

        state_dict[f"{prefix}sequence_mixer_norm.weight"] = original_state_dict[
            f"{original_prefix}input_layernorm.weight"
        ]
        state_dict[f"{prefix}mlp_block_norm.weight"] = original_state_dict[
            f"{original_prefix}post_attention_layernorm.weight"
        ]

        for name in ["weight", "bias"]:
            if f"{original_prefix}self_attn.q_proj.{name}" not in original_state_dict:
                continue

            state_dict[f"{prefix}sequence_mixer.input_projection.{name}"] = (
                interleave_query_key_value_tensor_for_attention(
                    original_state_dict[f"{original_prefix}self_attn.q_proj.{name}"],
                    original_state_dict[f"{original_prefix}self_attn.k_proj.{name}"],
                    original_state_dict[f"{original_prefix}self_attn.v_proj.{name}"],
                    num_attention_heads,
                    num_key_value_heads,
                    head_dim,
                )
            )
            state_dict[f"{prefix}sequence_mixer.output_projection.{name}"] = original_state_dict[
                f"{original_prefix}self_attn.o_proj.{name}"
            ]

            state_dict[f"{prefix}mlp_block.up_projection.{name}"] = interleave_up_gate_tensor_for_mlp(
                original_state_dict[f"{original_prefix}mlp.up_proj.{name}"],
                original_state_dict[f"{original_prefix}mlp.gate_proj.{name}"],
            )
            state_dict[f"{prefix}mlp_block.down_projection.{name}"] = original_state_dict[
                f"{original_prefix}mlp.down_proj.{name}"
            ]

    return state_dict


def _export_llama_config(config: Transformer.Config) -> LlamaConfig:
    assert config.m_emb is None, "llama has no embedding multiplier, export to granite"
    assert config.m_width is None, "llama has no logits scaling, export to granite"
    assert _get_residual_multiplier(config) is None, "llama has no residual multiplier, export to granite"
    assert (
        _get_attention_multiplier(config) is None
    ), "llama's attention multiplier is 1 / sqrt(head_dim), export to granite"

    return LlamaConfig(**_get_llama_config_kwargs(config), architectures=[LlamaForCausalLM.__name__])


def _get_llama_config_kwargs(config: Transformer.Config) -> dict:
    """kwargs of the HF config of a llama-like model, checks that the Transformer is one"""

    # a subclass of RoPE (YaRN scaling) isn't supported
    assert type(config.position_embedding) is RoPE.Config, "llama uses RoPE"

    _check_norm(config.norm)
    eps = config.norm.eps

    for block in config.blocks:
        _check_norm(block.sequence_mixer_norm)
        _check_norm(block.mlp_block_norm)
        assert block.sequence_mixer_norm.eps == block.mlp_block_norm.eps == eps, "every norm should have the same eps"

        attention = block.sequence_mixer
        assert type(attention) is SoftmaxAttention.Config, "llama only has attention"
        assert attention.use_rope, "llama uses RoPE in every attention"
        assert attention.causal, "llama's attention is causal"
        assert not attention.attention_gate, "llama has no attention gate"
        assert not attention.exclusive_self_attention, "llama has no exclusive self attention"
        assert attention.dropout.p == 0, "llama has no dropout after the attention"

        mlp = block.mlp_block
        assert type(mlp) is MLP.Config, "llama only has MLPs"
        assert (
            type(mlp.activation) is GLU.Config and type(mlp.activation.activation) is SiLU.Config
        ), "llama's MLP is a SwiGLU"
        assert mlp.dropout.p == 0, "llama has no dropout after the MLP"

        assert (
            attention.input_projection.bias
            == attention.output_projection.bias
            == mlp.up_projection.bias
            == mlp.down_projection.bias
        ), "every linear should have a bias or none"

    assert config.embedding_dropout.p == 0, "llama has no dropout after the embedding"

    num_attention_heads = _get_equal(config, lambda block: block.sequence_mixer.num_attention_heads, "heads")

    return dict(
        vocab_size=config.embedding.num_embeddings,
        max_position_embeddings=config.position_embedding.max_position_embeddings,
        hidden_size=config.embedding.embedding_dim,
        num_hidden_layers=len(config.blocks),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=_get_equal(config, lambda block: block.sequence_mixer.num_key_value_heads, "kv heads"),
        head_dim=_get_equal(config, lambda block: block.sequence_mixer.head_dim, "head_dim"),
        intermediate_size=_get_equal(config, lambda block: block.mlp_block.down_projection.in_features, "MLP size"),
        hidden_act="silu",
        rms_norm_eps=eps,
        attention_bias=_get_equal(config, lambda block: block.sequence_mixer.input_projection.bias, "bias"),
        mlp_bias=_get_equal(config, lambda block: block.mlp_block.up_projection.bias, "bias"),
        attention_dropout=_get_equal(config, lambda block: block.sequence_mixer.softmax_dropout, "softmax_dropout"),
        tie_word_embeddings=config.lm_head is None,
        rope_parameters={"rope_type": "default", "rope_theta": config.position_embedding.base},
    )


def _export_llama_state_dict(
    config: Transformer.Config, state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    num_attention_heads = config.blocks[0].sequence_mixer.num_attention_heads
    num_key_value_heads = config.blocks[0].sequence_mixer.num_key_value_heads

    original_state_dict = {
        "model.embed_tokens.weight": state_dict["embedding.weight"],
        "model.norm.weight": state_dict["norm.weight"],
    }

    if config.lm_head is not None:
        original_state_dict["lm_head.weight"] = state_dict["lm_head.weight"]

    for layer_idx in range(len(config.blocks)):
        prefix = f"blocks.{layer_idx}."
        original_prefix = f"model.layers.{layer_idx}."

        original_state_dict[f"{original_prefix}input_layernorm.weight"] = state_dict[
            f"{prefix}sequence_mixer_norm.weight"
        ]
        original_state_dict[f"{original_prefix}post_attention_layernorm.weight"] = state_dict[
            f"{prefix}mlp_block_norm.weight"
        ]

        for name in ["weight", "bias"]:
            if f"{prefix}sequence_mixer.input_projection.{name}" not in state_dict:
                continue

            query, key, value = split_query_key_value_tensor_for_attention(
                state_dict[f"{prefix}sequence_mixer.input_projection.{name}"], num_attention_heads, num_key_value_heads
            )
            original_state_dict[f"{original_prefix}self_attn.q_proj.{name}"] = query
            original_state_dict[f"{original_prefix}self_attn.k_proj.{name}"] = key
            original_state_dict[f"{original_prefix}self_attn.v_proj.{name}"] = value
            original_state_dict[f"{original_prefix}self_attn.o_proj.{name}"] = state_dict[
                f"{prefix}sequence_mixer.output_projection.{name}"
            ]

            up, gate = split_up_gate_tensor_for_mlp(state_dict[f"{prefix}mlp_block.up_projection.{name}"])
            original_state_dict[f"{original_prefix}mlp.up_proj.{name}"] = up
            original_state_dict[f"{original_prefix}mlp.gate_proj.{name}"] = gate
            original_state_dict[f"{original_prefix}mlp.down_proj.{name}"] = state_dict[
                f"{prefix}mlp_block.down_projection.{name}"
            ]

    return original_state_dict


def _get_attention_multiplier(config: Transformer.Config) -> float | None:
    """the attention multiplier of every attention, None for 1 / sqrt(head_dim)"""

    def _get(block) -> float | None:
        attention = block.sequence_mixer
        if attention.attention_multiplier_method == ATTENTION_MULTIPLIER_INVERSE_SQRT_METHOD:
            return None

        assert (
            attention.attention_multiplier_method is None
        ), "only 1 / sqrt(head_dim) or a fixed multiplier is supported"
        return attention.attention_multiplier

    return _get_equal(config, _get, "attention multiplier")


def _get_residual_multiplier(config: Transformer.Config) -> float | None:
    """the multiplier of the residual connections of every block (llama and granite have one for both branches)"""

    # a multiplier_method gives its multiplier for the number of blocks of the model
    context = InitContext(num_layers=len(config.blocks))

    def _get(block) -> float | None:
        multiplier = block.sequence_mixer_residual_connection.resolve(context).multiplier
        assert (
            block.mlp_residual_connection.resolve(context).multiplier == multiplier
        ), "the sequence mixer and the MLP block should have the same residual multiplier"
        return multiplier

    return _get_equal(config, _get, "residual multiplier")


def _get_equal(config: Transformer.Config, get: Callable[[Any], Any], name: str) -> Any:
    values = {get(block) for block in config.blocks}
    assert len(values) == 1, f"every block should have the same {name}, got {values}"
    return values.pop()


def _check_norm(norm: RMSNorm.Config) -> None:
    assert type(norm) is RMSNorm.Config, "the norms should be RMSNorms"
    assert norm.elementwise_affine, "the norms should have a weight"
