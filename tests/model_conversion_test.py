import os

import pytest
import torch

from trainstation.model_conversion import (
    export_to_huggingface,
    import_from_huggingface,
    load_pretrained,
    save_pretrained,
)
from trainstation.modeling_utils import Transformer


transformers = pytest.importorskip("transformers")

_VOCAB_SIZE = 32
_HIDDEN_SIZE = 16
_NUM_HEADS = 4
_NUM_KEY_VALUE_HEADS = 2
_HEAD_DIM = 4
_INTERMEDIATE_SIZE = 24
_NUM_LAYERS = 2


def _config(
    bias: bool = False,
    tied: bool = True,
    attention_multiplier: float | None = None,
    m_emb: float | None = None,
    m_residual: float | None = None,
    m_width: float | None = None,
) -> dict:
    """config of a llama-like trainstation Transformer"""

    norm = {"type": "RMSNorm", "normalized_shape": _HIDDEN_SIZE, "eps": 1e-5}
    attention = {
        "input_projection": {
            "in_features": _HIDDEN_SIZE,
            "out_features": (_NUM_HEADS + 2 * _NUM_KEY_VALUE_HEADS) * _HEAD_DIM,
            "bias": bias,
        },
        "output_projection": {"in_features": _NUM_HEADS * _HEAD_DIM, "out_features": _HIDDEN_SIZE, "bias": bias},
        "num_attention_heads": _NUM_HEADS,
        "num_key_value_heads": _NUM_KEY_VALUE_HEADS,
        "head_dim": _HEAD_DIM,
    }

    if attention_multiplier is not None:
        attention["attention_multiplier_method"] = None
        attention["attention_multiplier"] = attention_multiplier

    block = {
        "sequence_mixer_norm": norm,
        "sequence_mixer": attention,
        "mlp_block_norm": norm,
        "mlp_block": {
            "type": "MLP",
            "up_projection": {"in_features": _HIDDEN_SIZE, "out_features": 2 * _INTERMEDIATE_SIZE, "bias": bias},
            "down_projection": {"in_features": _INTERMEDIATE_SIZE, "out_features": _HIDDEN_SIZE, "bias": bias},
            "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        },
        "sequence_mixer_residual_connection": {"multiplier": m_residual},
        "mlp_residual_connection": {"multiplier": m_residual},
    }
    embedding = {"num_embeddings": _VOCAB_SIZE, "embedding_dim": _HIDDEN_SIZE}

    return {
        "model_type": "transformer",
        "embedding": embedding,
        "m_emb": m_emb,
        "blocks": [block] * _NUM_LAYERS,
        "norm": norm,
        "lm_head": None if tied else embedding,
        "m_width": m_width,
        "position_embedding": {"type": "RoPE", "max_position_embeddings": 64, "base": 10000},
    }


def _build(config: dict) -> Transformer:
    config = dict(config)
    config.pop("model_type")

    torch.manual_seed(0)
    model = Transformer.Config(**config)()

    # random norm weights and biases, so a swapped tensor changes the outputs
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith(".bias"):
                parameter.normal_(mean=1 if name.endswith("norm.weight") else 0, std=0.1)

    return model.eval()


def _check_round_trip(tmp_path, config: dict, model_type: str, hf_model_class: type) -> None:
    model = _build(config)
    save_pretrained(f"{tmp_path}/trainstation", config, model.state_dict())

    export_to_huggingface(f"{tmp_path}/trainstation", model_type, f"{tmp_path}/hf")
    hf_model = hf_model_class.from_pretrained(f"{tmp_path}/hf").eval()

    input_ids = torch.randint(0, _VOCAB_SIZE, (2, 7))
    with torch.no_grad():
        expected = model(input_ids).logits
        torch.testing.assert_close(hf_model(input_ids).logits, expected)

    import_from_huggingface(f"{tmp_path}/hf", f"{tmp_path}/imported")
    imported_config, imported_state_dict = load_pretrained(f"{tmp_path}/imported")

    assert imported_state_dict.keys() == model.state_dict().keys()
    for name, tensor in model.state_dict().items():
        assert torch.equal(imported_state_dict[name], tensor), name

    imported_model = _build(imported_config)
    imported_model.load_state_dict(imported_state_dict)

    with torch.no_grad():
        torch.testing.assert_close(imported_model(input_ids).logits, expected)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("tied", [True, False])
def test_llama_round_trip(tmp_path, bias: bool, tied: bool) -> None:
    _check_round_trip(tmp_path, _config(bias=bias, tied=tied), "llama", transformers.LlamaForCausalLM)


@pytest.mark.parametrize("attention_multiplier", [None, 0.1])
def test_granite_round_trip(tmp_path, attention_multiplier: float | None) -> None:
    config = _config(attention_multiplier=attention_multiplier, m_emb=2, m_residual=0.5, m_width=4)
    _check_round_trip(tmp_path, config, "granite", transformers.GraniteForCausalLM)


def test_granite_round_trip_of_the_depth_residual_multiplier(tmp_path) -> None:
    # 1 / sqrt(2 * num_layers) is exported as granite's residual multiplier (0.5 for the 2 blocks)
    config = _config()
    residual = {"multiplier_method": "1 / sqrt(2 * num_layers)"}
    block = {
        **config["blocks"][0],
        "sequence_mixer_residual_connection": residual,
        "mlp_residual_connection": residual,
    }
    config["blocks"] = [block] * _NUM_LAYERS

    _check_round_trip(tmp_path, config, "granite", transformers.GraniteForCausalLM)
    assert transformers.GraniteConfig.from_pretrained(f"{tmp_path}/hf").residual_multiplier == pytest.approx(0.5)


def test_llama_export_rejects_the_multipliers(tmp_path) -> None:
    config = _config(m_emb=2)
    save_pretrained(f"{tmp_path}/trainstation", config, _build(config).state_dict())

    with pytest.raises(AssertionError, match="export to granite"):
        export_to_huggingface(f"{tmp_path}/trainstation", "llama", f"{tmp_path}/hf")


def test_unsupported_model_types_are_rejected(tmp_path) -> None:
    with pytest.raises(NotImplementedError, match="isn't supported"):
        export_to_huggingface(f"{tmp_path}/trainstation", "mixtral", f"{tmp_path}/hf")

    os.makedirs(f"{tmp_path}/hf")
    transformers.MistralConfig(
        hidden_size=_HIDDEN_SIZE, num_attention_heads=_NUM_HEADS, num_hidden_layers=1, vocab_size=_VOCAB_SIZE
    ).save_pretrained(f"{tmp_path}/hf")

    with pytest.raises(NotImplementedError, match="isn't supported"):
        import_from_huggingface(f"{tmp_path}/hf", f"{tmp_path}/imported")
