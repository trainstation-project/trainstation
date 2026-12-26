import pytest
import torch

from trainstation.modeling_utils import ResidualConnection, TransformerBlock


def test_residual_connection_adds_the_branch_to_the_residual() -> None:
    x = torch.randn(2, 3, 4)
    residual = torch.randn(2, 3, 4)

    assert torch.equal(ResidualConnection.Config()()(x, residual=residual), x + residual)


@pytest.mark.parametrize("multiplier", [0, 0.5, 2])
def test_residual_connection_scales_the_branch(multiplier: float) -> None:
    x = torch.randn(2, 3, 4)
    residual = torch.randn(2, 3, 4)
    residual_connection = ResidualConnection.Config(multiplier=multiplier)()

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
