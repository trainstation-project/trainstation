import pytest
import torch
import torch.nn as nn

from tests.helpers import get_toy_transformer_config
from trainstation.modeling_utils import (
    Embedding,
    LearnedPositionEmbedding,
    LMHead,
    MoE,
    PReLU,
    RMSNorm,
    RoPE,
    SoftplusDecayGate,
    Transformer,
)
from trainstation.modeling_utils.depthwise_causal_convolution import DepthwiseCausalConvolution
from trainstation.modeling_utils.normalization import LayerNorm, PNorm
from trainstation.modeling_utils.parameter import (
    assert_parameters_initialized,
    get_initialized_marker_map,
    is_parameter_initialized,
    mark_parameter_as_initialized,
    set_initialized_marker_map,
    unmark_parameters,
)


def _toy_transformer(mlp_type: str = "MLP", use_rope: bool = True, **kwargs) -> Transformer:
    config = get_toy_transformer_config(vocab_size=16)
    config.pop("model_type")

    if not use_rope:
        block = dict(config["blocks"][0])
        block["sequence_mixer"] = {**block["sequence_mixer"], "use_rope": False}
        config["blocks"] = [block, block]

    if mlp_type == "MoE":
        block = dict(config["blocks"][0])
        block["mlp_block"] = {
            "type": "MoE",
            "router": {"in_features": 16, "out_features": 4, "bias": False},
            "up_projection": {"num_experts": 4, "in_features": 16, "out_features": 32},
            "down_projection": {"num_experts": 4, "in_features": 16, "out_features": 16},
            "shared_expert": block["mlp_block"],
            "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
            "num_experts_per_tok": 2,
            "load_balancer": {"type": "SwitchLossLoadBalancer"},
        }
        config["blocks"] = [block, block]

    return Transformer.Config(**{**config, **kwargs})()


@pytest.mark.parametrize(
    "module",
    [
        lambda: Embedding.Config(num_embeddings=8, embedding_dim=4)(),
        lambda: LMHead.Config(num_embeddings=8, embedding_dim=4)(),
        lambda: LayerNorm.Config(normalized_shape=4)(),
        lambda: RMSNorm.Config(normalized_shape=4)(),
        lambda: PNorm.Config(normalized_shape=4, p=2)(),
        lambda: PReLU.Config(num_parameters=4)(),
        lambda: SoftplusDecayGate.Config(output_size=4)(),
        lambda: DepthwiseCausalConvolution.Config(hidden_size=4, kernel_size=3)(),
        lambda: RoPE.Config(max_position_embeddings=8, base=10000).with_inferred(head_dim=4)(),
        lambda: LearnedPositionEmbedding.Config(max_position_embeddings=8, embedding_dim=4)(),
    ],
    ids=[
        "embedding",
        "lm-head",
        "layernorm",
        "rmsnorm",
        "p-norm",
        "prelu",
        "decay-gate",
        "convolution",
        "rope",
        "learned-position-embedding",
    ],
)
def test_components_mark_their_parameters(module) -> None:
    assert_parameters_initialized(module())


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"mlp_type": "MoE"},
        {
            "lm_head": {"num_embeddings": 16, "embedding_dim": 16},
            # learned absolute positions instead of RoPE
            "use_rope": False,
            "position_embedding": {
                "type": "LearnedPositionEmbedding",
                "max_position_embeddings": 64,
                "embedding_dim": 16,
            },
        },
    ],
    ids=["dense", "moe", "untied-lm-head-and-position-embedding"],
)
def test_transformer_is_initialized(kwargs: dict) -> None:
    transformer = _toy_transformer(**kwargs)

    assert_parameters_initialized(transformer)
    assert any(isinstance(module, MoE) for module in transformer.modules()) == (kwargs.get("mlp_type") == "MoE")


def test_rope_marks_a_grown_cache() -> None:
    rope = RoPE.Config(max_position_embeddings=8, base=10000).with_inferred(head_dim=4)()
    rope(16)

    assert rope.max_seq_len_cached == 16
    assert_parameters_initialized(rope)


def test_efficient_initialization_marks_the_parameters() -> None:
    with torch.device("meta"):
        transformer = _toy_transformer(mlp_type="MoE")

    # nothing is initialized on the meta device
    unmark_parameters(transformer)
    with pytest.raises(AssertionError, match="is not initialized"):
        assert_parameters_initialized(transformer)

    transformer = transformer.to_empty(device="cpu")
    for module in transformer.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()

    assert_parameters_initialized(transformer)


def test_uninitialized_parameter_is_reported() -> None:
    transformer = _toy_transformer()
    transformer.blocks[1].register_parameter("extra", nn.Parameter(torch.empty(4)))

    with pytest.raises(AssertionError, match="blocks.1.extra is not initialized"):
        assert_parameters_initialized(transformer)


def test_marker_map_restores_replaced_tensors() -> None:
    transformer = _toy_transformer()
    marker_map = get_initialized_marker_map(transformer)

    # converting the model replaces its buffers (the RoPE caches) with new tensors
    transformer = transformer.double()
    assert not is_parameter_initialized(transformer.rope.cos_cached)

    set_initialized_marker_map(transformer, marker_map)
    assert_parameters_initialized(transformer)


def test_mark_parameter_as_initialized() -> None:
    parameter = nn.Parameter(torch.empty(2))
    assert not is_parameter_initialized(parameter)

    assert mark_parameter_as_initialized(parameter) is parameter
    assert is_parameter_initialized(parameter)

    # a missing parameter (e.g. a bias without bias) is skipped
    assert mark_parameter_as_initialized(None) is None
