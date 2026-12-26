import math

import pytest
import torch
from pydantic import ValidationError

from tests.helpers import get_toy_transformer_config
from trainstation.modeling_utils import AdditiveResidual, Transformer, TransformerBlock
from trainstation.modeling_utils.init_utils import InitContext


def test_residual_connection_adds_the_branch_to_the_residual() -> None:
    x = torch.randn(2, 3, 4)
    residual = torch.randn(2, 3, 4)

    assert torch.equal(AdditiveResidual.Config()()(x, residual=residual), x + residual)


@pytest.mark.parametrize("multiplier", [0, 0.5, 2])
def test_residual_connection_scales_the_branch(multiplier: float) -> None:
    x = torch.randn(2, 3, 4)
    residual = torch.randn(2, 3, 4)
    residual_connection = AdditiveResidual.Config(multiplier=multiplier)()

    assert torch.allclose(residual_connection(x, residual=residual), multiplier * x + residual)


def test_every_branch_of_a_block_has_its_own_residual_connection() -> None:
    norm = {"type": "RMSNorm", "normalized_shape": 4}
    block = TransformerBlock.Config(
        sequence_mixer_norm=norm,
        sequence_mixer={
            "input_projection": {"in_features": 4, "out_features": 12},
            "output_projection": {"in_features": 4, "out_features": 4},
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 2,
        },
        mlp_block_norm=norm,
        mlp_block={
            "type": "MLP",
            "up_projection": {"in_features": 4, "out_features": 8},
            "down_projection": {"in_features": 8, "out_features": 4},
            "activation": {"type": "SiLU"},
        },
        sequence_mixer_residual_connection={"multiplier": 0.5},
        mlp_residual_connection={"multiplier": 2},
    )()

    assert block.sequence_mixer_residual_connection.config.multiplier == 0.5
    assert block.mlp_residual_connection.config.multiplier == 2


def test_multiplier_method_is_resolved_with_the_number_of_layers() -> None:
    config = AdditiveResidual.Config(multiplier_method="1 / sqrt(2 * num_layers)")
    resolved = config.resolve(InitContext(num_layers=8))

    assert resolved.multiplier == pytest.approx(0.25)
    assert resolved.multiplier_method is None
    # the given config is unchanged
    assert config.multiplier is None


def test_config_without_multiplier_method_is_unchanged_by_resolving() -> None:
    config = AdditiveResidual.Config(multiplier=0.5)

    assert config.resolve(InitContext(num_layers=8)) == config


def test_multiplier_and_multiplier_method_are_exclusive() -> None:
    with pytest.raises(ValidationError, match="either multiplier or multiplier_method"):
        AdditiveResidual.Config(multiplier=0.5, multiplier_method="1 / sqrt(2 * num_layers)")


def test_unresolved_multiplier_method_fails_to_build() -> None:
    with pytest.raises(AssertionError, match="computed by resolving"):
        AdditiveResidual.Config(multiplier_method="1 / sqrt(2 * num_layers)")()


def test_transformer_resolves_the_residual_multiplier_with_its_depth() -> None:
    config = get_toy_transformer_config(8, num_layers=3)
    config.pop("model_type")
    residual = {"multiplier_method": "1 / sqrt(2 * num_layers)"}
    block = {
        **config["blocks"][0],
        "sequence_mixer_residual_connection": residual,
        "mlp_residual_connection": residual,
    }
    model = Transformer.Config(**{**config, "blocks": [block] * 3})()

    for module in model.blocks:
        assert module.sequence_mixer_residual_connection.config.multiplier == pytest.approx(1 / math.sqrt(6))
        assert module.mlp_residual_connection.config.multiplier == pytest.approx(1 / math.sqrt(6))

    # the model keeps the config as given
    assert model.config.blocks[0].mlp_residual_connection.multiplier_method == "1 / sqrt(2 * num_layers)"
