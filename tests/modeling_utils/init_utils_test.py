import math

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from tests.modeling_utils.transformer_test import _block_config, _transformer_config
from trainstation.modeling_utils import (
    BaseInit,
    ConstantInit,
    KaimingUniformInit,
    NormalInit,
    OnesInit,
    ParameterizedLinear,
    ScaledNormalInit,
    UniformInit,
    ZerosInit,
)
from trainstation.modeling_utils.init_utils import get_initializer


@pytest.mark.parametrize(
    "config,reference",
    [
        (NormalInit.Config(mean=1, std=0.5), lambda x: nn.init.normal_(x, mean=1, std=0.5)),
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
    config()(tensor)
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


def test_scaled_normal_init_builds_a_normal_init() -> None:
    config = ScaledNormalInit.Config(mean=1, std=0.5)

    # inferred by the Transformer, it can't be set and isn't dumped
    with pytest.raises(ValidationError):
        ScaledNormalInit.Config(std=0.5, _scale=0.25)

    assert config.model_dump() == {"type": "ScaledNormalInit", "mean": 1, "std": 0.5}

    # a linear built outside a Transformer doesn't know the number of layers
    with pytest.raises(AssertionError, match="inferred by the Transformer"):
        ParameterizedLinear.Config(in_features=8, out_features=4, weight_initializer=config)()

    initializer = config.with_inferred(scale=0.25)()
    assert isinstance(initializer, NormalInit)
    assert initializer.config == NormalInit.Config(mean=1, std=0.5 * 0.25)

    assert get_initializer(config, scale=0.25).config == NormalInit.Config(mean=1, std=0.5 * 0.25)


def test_transformer_infers_the_number_of_layers_of_the_initializers() -> None:
    initializer = ScaledNormalInit.Config(std=0.02)

    block = _block_config()
    attention = block.sequence_mixer
    attention = attention.model_copy(
        update={
            "output_projection": attention.output_projection.model_copy(update={"weight_initializer": initializer})
        }
    )
    block = block.model_copy(update={"sequence_mixer": attention})

    config = _transformer_config(blocks=[block] * 6)
    transformer = config()

    assert len(transformer.blocks) == 6
    for block in transformer.blocks:
        # passed down by the block and the attention, the linear passes it to its initializers
        assert block.config._num_layers == 6
        assert block.sequence_mixer.config._num_layers == 6
        assert block.sequence_mixer.output_projection.config._num_layers == 6
        assert block.mlp_block.down_projection.config._num_layers == 6

    # the config is unchanged
    assert config.blocks[0]._num_layers is None
    assert config.blocks[0].sequence_mixer.output_projection._num_layers is None
    assert initializer._scale is None

    weights = torch.stack([block.sequence_mixer.output_projection.weight for block in transformer.blocks])
    assert weights.std().item() == pytest.approx(0.02 / math.sqrt(12), rel=0.1)
