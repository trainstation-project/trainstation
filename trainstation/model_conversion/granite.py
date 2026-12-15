from __future__ import annotations

import math

from trainstation.model_conversion.llama import (
    _get_attention_multiplier,
    _get_equal,
    _get_llama_config_kwargs,
    _get_transformer_config,
)
from trainstation.modeling_utils import Transformer
from trainstation.packages import is_transformers_available


if is_transformers_available():
    from transformers import GraniteConfig, GraniteForCausalLM


def _import_granite_config(original_config: GraniteConfig) -> dict:
    assert original_config.hidden_act == "silu", "only SwiGLU MLPs are supported"
    assert original_config.mlp_bias == original_config.attention_bias

    # the multipliers of 1 are no multiplier
    return _get_transformer_config(
        original_config,
        attention_multiplier=original_config.attention_multiplier,
        m_emb=None if original_config.embedding_multiplier == 1 else original_config.embedding_multiplier,
        m_residual=None if original_config.residual_multiplier == 1 else original_config.residual_multiplier,
        m_width=None if original_config.logits_scaling == 1 else original_config.logits_scaling,
    )


def _export_granite_config(config: Transformer.Config) -> GraniteConfig:
    kwargs = _get_llama_config_kwargs(config)

    # granite's head size is the hidden size divided by the number of heads
    head_dim = kwargs.pop("head_dim")
    assert head_dim * kwargs["num_attention_heads"] == kwargs["hidden_size"], "granite has no head_dim"

    attention_multiplier = _get_attention_multiplier(config)
    if attention_multiplier is None:
        attention_multiplier = 1 / math.sqrt(head_dim)

    m_residual = _get_equal(config, lambda block: block.m_residual, "m_residual")

    return GraniteConfig(
        **kwargs,
        attention_multiplier=attention_multiplier,
        embedding_multiplier=1 if config.m_emb is None else config.m_emb,
        residual_multiplier=1 if m_residual is None else m_residual,
        logits_scaling=1 if config.m_width is None else config.m_width,
        architectures=[GraniteForCausalLM.__name__],
    )
