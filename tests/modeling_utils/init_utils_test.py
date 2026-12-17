import math

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from tests.modeling_utils.transformer_test import _block_config, _transformer_config
from trainstation.modeling_utils import (
    BaseInit,
    ConstantInit,
    DepthwiseCausalConvolution,
    InitContext,
    InitScaling,
    KaimingUniformInit,
    NormalInit,
    OnesInit,
    ParameterizedEmbedding,
    ParameterizedExperts,
    ParameterizedLinear,
    TruncatedNormalInit,
    UniformInit,
    ZerosInit,
)


@pytest.mark.parametrize(
    "config,reference",
    [
        (NormalInit.Config(mean=1, std=0.5), lambda x: nn.init.normal_(x, mean=1, std=0.5)),
        # truncated at mean +- 3 stds
        (
            TruncatedNormalInit.Config(mean=1, std=0.5, cutoff=3),
            lambda x: nn.init.trunc_normal_(x, mean=1, std=0.5, a=1 - 1.5, b=1 + 1.5),
        ),
        (UniformInit.Config(a=-2, b=3), lambda x: nn.init.uniform_(x, a=-2, b=3)),
        (ConstantInit.Config(value=0.25), lambda x: nn.init.constant_(x, 0.25)),
        (ZerosInit.Config(), nn.init.zeros_),
        (OnesInit.Config(), nn.init.ones_),
        (
            KaimingUniformInit.Config(a=1, mode="fan_out", nonlinearity="relu"),
            lambda x: nn.init.kaiming_uniform_(x, a=1, mode="fan_out", nonlinearity="relu"),
        ),
    ],
    ids=lambda value: type(value).__qualname__ if isinstance(value, BaseInit.Config) else "",
)
def test_initializer_matches_torch(config: BaseInit.Config, reference) -> None:
    tensor, expected = torch.empty(8, 16), torch.empty(8, 16)

    torch.manual_seed(0)
    config(tensor)
    torch.manual_seed(0)
    reference(expected)

    assert torch.equal(tensor, expected)


def test_initializer_picked_by_type() -> None:
    config = BaseInit.Config.model_validate({"type": "KaimingUniformInit", "mode": "fan_out"})
    assert config == KaimingUniformInit.Config(mode="fan_out")
    assert config.model_dump() == {
        "type": "KaimingUniformInit",
        "a": 0,
        "mode": "fan_out",
        "nonlinearity": "leaky_relu",
    }

    with pytest.raises(ValidationError, match="`type` is needed"):
        BaseInit.Config.model_validate({"std": 0.02})

    with pytest.raises(ValidationError, match="is not a BaseInit.Config"):
        BaseInit.Config.model_validate({"type": "RMSNorm", "normalized_shape": 8})

    # from the data of a linear (like YAML)
    linear = ParameterizedLinear.Config.model_validate(
        {"in_features": 8, "out_features": 4, "weight_initializer": {"type": "NormalInit", "std": 0.02}}
    )
    assert linear.weight_initializer == NormalInit.Config(std=0.02)


@pytest.mark.parametrize(
    "scale_by,expected_std",
    [
        ([], 0.5),
        ([InitScaling.depth], 0.5 / math.sqrt(2 * 6)),
        ([InitScaling.width], 0.5 / math.sqrt(4)),
        ([InitScaling.fan_in], 0.5 / math.sqrt(16)),
        ([InitScaling.depth, InitScaling.width], 0.5 / math.sqrt(2 * 6) / math.sqrt(4)),
    ],
    ids=lambda value: "-".join(factor.value for factor in value) if isinstance(value, list) else "",
)
def test_normal_init_is_scaled_by_the_model(scale_by: list[InitScaling], expected_std: float) -> None:
    config = NormalInit.Config(mean=1, std=0.5, scale_by=scale_by)
    assert NormalInit.Config.model_validate(config.model_dump()) == config

    resolved = config.resolve(InitContext(num_layers=6, m_width=4), fan_in=16)
    assert (resolved.mean, resolved.scale_by) == (1, [])
    assert resolved.std == pytest.approx(expected_std)
    # the config is unchanged
    assert config.scale_by == scale_by

    if len(scale_by) > 0:
        # an initializer is resolved by the model before it is applied
        with pytest.raises(AssertionError, match="resolved by the model"):
            config(torch.empty(4))


@pytest.mark.parametrize(
    "scale_by,context,fan_in,match",
    [
        ([InitScaling.depth], InitContext(), None, "number of layers"),
        ([InitScaling.width], InitContext(num_layers=6), None, "m_width"),
        # the bias of a linear and the weight of a norm have no fan-in
        ([InitScaling.fan_in], InitContext(num_layers=6, m_width=4), None, "fan-in"),
    ],
)
def test_normal_init_needs_the_values_it_is_scaled_by(
    scale_by: list[InitScaling], context: InitContext, fan_in: int | None, match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        NormalInit.Config(std=0.5, scale_by=scale_by).resolve(context, fan_in=fan_in)


def test_normal_init_rejects_duplicate_factors() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        NormalInit.Config(scale_by=[InitScaling.depth, InitScaling.depth])

    with pytest.raises(ValidationError):
        NormalInit.Config(scale_by=["height"])


def test_scale_by_is_read_from_yaml_strings() -> None:
    # the factors are written by name in YAML
    config = BaseInit.Config.model_validate({"type": "NormalInit", "std": 0.1, "scale_by": ["depth", "width"]})

    assert config.scale_by == [InitScaling.depth, InitScaling.width]
    assert BaseInit.Config.model_validate(config.model_dump()) == config


def test_transformer_resolves_the_initializers() -> None:
    hidden_initializer = NormalInit.Config(std=0.1, scale_by=[InitScaling.width])
    output_initializer = NormalInit.Config(std=0.1, scale_by=[InitScaling.depth, InitScaling.width])

    block = _block_config()
    attention = block.sequence_mixer
    attention = attention.model_copy(
        update={
            "input_projection": attention.input_projection.model_copy(
                update={"weight_initializer": hidden_initializer}
            ),
            "output_projection": attention.output_projection.model_copy(
                update={"weight_initializer": output_initializer}
            ),
        }
    )
    block = block.model_copy(update={"sequence_mixer": attention})

    config = _transformer_config(blocks=[block] * 6, m_width=4)
    transformer = config()

    assert len(transformer.blocks) == 6
    for block in transformer.blocks:
        # the linears are built from the resolved config
        assert block.sequence_mixer.input_projection.config.weight_initializer == NormalInit.Config(std=0.1 / 2)
        output_std = block.sequence_mixer.output_projection.config.weight_initializer.std
        assert output_std == pytest.approx(0.1 / 2 / math.sqrt(12))

    # the config is unchanged
    assert transformer.config is config
    assert config.blocks[0].sequence_mixer.output_projection.weight_initializer == output_initializer

    input_weights = torch.stack([block.sequence_mixer.input_projection.weight for block in transformer.blocks])
    assert input_weights.std().item() == pytest.approx(0.1 / 2, rel=0.1)

    output_weights = torch.stack([block.sequence_mixer.output_projection.weight for block in transformer.blocks])
    assert output_weights.std().item() == pytest.approx(0.1 / 2 / math.sqrt(12), rel=0.1)


def test_width_scaling_needs_m_width() -> None:
    block = _block_config()
    attention = block.sequence_mixer
    attention = attention.model_copy(
        update={
            "input_projection": attention.input_projection.model_copy(
                update={"weight_initializer": NormalInit.Config(std=0.1, scale_by=[InitScaling.width])}
            )
        }
    )

    with pytest.raises(AssertionError, match="m_width"):
        _transformer_config(block=block.model_copy(update={"sequence_mixer": attention}))()


@pytest.mark.parametrize(
    "config,parameter_name,fan_in",
    [
        (ParameterizedLinear.Config(in_features=64, out_features=16), "weight", 64),
        (ParameterizedExperts.Config(num_experts=4, in_features=64, out_features=16), "weight", 64),
        (ParameterizedEmbedding.Config(num_embeddings=16, embedding_dim=64), "weight", 64),
        (DepthwiseCausalConvolution.Config(hidden_size=8, kernel_size=4), "weight", 4),
    ],
    ids=["linear", "experts", "embedding", "convolution"],
)
def test_fan_in_scaling(config, parameter_name: str, fan_in: int) -> None:
    config = config.model_copy(update={"weight_initializer": NormalInit.Config(mean=1, scale_by=[InitScaling.fan_in])})

    # a module built outside a model resolves its config itself
    torch.manual_seed(0)
    parameter = getattr(config.resolve(InitContext())(), parameter_name)

    expected = torch.empty_like(parameter)
    torch.manual_seed(0)
    nn.init.normal_(expected, mean=1, std=1 / math.sqrt(fan_in))

    assert torch.equal(parameter, expected)


def test_modules_apply_the_resolved_initializers() -> None:
    config = ParameterizedLinear.Config(
        in_features=64,
        out_features=16,
        weight_initializer=NormalInit.Config(std=0.1, scale_by=[InitScaling.depth, InitScaling.width]),
    )

    # the linear doesn't know the model, the model resolves its config
    with pytest.raises(AssertionError, match="resolved by the model"):
        config()

    resolved = config.resolve(InitContext(num_layers=2, m_width=4))
    assert resolved.weight_initializer == NormalInit.Config(std=0.1 / 2 / 2)
    assert config.weight_initializer.scale_by == [InitScaling.depth, InitScaling.width]

    torch.manual_seed(0)
    assert resolved().weight.std().item() == pytest.approx(0.1 / 4, rel=0.1)

    # the bias of a linear has no fan-in
    with pytest.raises(AssertionError, match="fan-in"):
        ParameterizedLinear.Config(
            in_features=8, out_features=4, bias_initializer=NormalInit.Config(scale_by=[InitScaling.fan_in])
        ).resolve(InitContext())


def test_truncated_normal_init_bounds_follow_the_scaled_std() -> None:
    config = TruncatedNormalInit.Config(std=0.1, cutoff=2, scale_by=[InitScaling.width])

    # resolving scales the std and keeps the type and the cutoff, so the bounds are 2 stds of the scaled std
    resolved = config.resolve(InitContext(m_width=4))
    assert resolved == TruncatedNormalInit.Config(std=0.05, cutoff=2)

    tensor = torch.empty(64, 64)
    resolved(tensor)
    assert tensor.abs().max() <= 2 * 0.05
    # most of the values are within 1 std, so the bounds are far from collapsing the distribution
    assert tensor.std().item() == pytest.approx(0.05 * 0.88, rel=0.1)

    assert BaseInit.Config.model_validate({"type": "TruncatedNormalInit", "cutoff": 3}) == TruncatedNormalInit.Config(
        cutoff=3
    )

    with pytest.raises(ValidationError, match="cutoff should be positive"):
        TruncatedNormalInit.Config(cutoff=0)
