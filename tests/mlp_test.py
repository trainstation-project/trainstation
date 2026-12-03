from functools import partial

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import TypeAdapter, ValidationError

from trainstation.modeling_utils.activations import GELU, GLU, SiLU
from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.mlp_blocks import (
    MLP,
    MLPBlockConfig,
    interleave_up_gate_tensor_for_mlp,
    split_up_gate_tensor_for_mlp,
)


_HIDDEN_SIZE = 16


_ACTIVATIONS = {"gelu": GELU.Config(), "swiglu": GLU.Config(activation=SiLU.Config())}


def _mlp_config(activation_function: str, intermediate_size: int = 12) -> MLP.Config:
    return MLP.Config(
        up_projection=ParameterizedLinear.Config(
            in_features=_HIDDEN_SIZE,
            out_features=(2 if activation_function == "swiglu" else 1) * intermediate_size,
            bias=False,
            weight_initializer=partial(nn.init.normal_, std=0.1),
        ),
        down_projection=ParameterizedLinear.Config(
            in_features=intermediate_size, out_features=_HIDDEN_SIZE, bias=False
        ),
        activation=_ACTIVATIONS[activation_function],
    )


@pytest.mark.parametrize("activation_function", ["gelu", "swiglu"])
def test_mlp(activation_function: str) -> None:
    torch.manual_seed(0)
    mlp = _mlp_config(activation_function)()

    x = torch.randn(2, 3, _HIDDEN_SIZE)
    h = mlp.up_projection(x)

    if activation_function == "swiglu":
        # the up and gate projections are interleaved in up_projection
        u, g = split_up_gate_tensor_for_mlp(mlp.up_projection.weight)
        expected = (x @ u.T) * F.silu(x @ g.T)
    else:
        expected = F.gelu(h)

    assert torch.allclose(mlp.activation(h), expected, atol=1e-6)
    assert torch.allclose(mlp(x), mlp.down_projection(expected), atol=1e-6)


@pytest.mark.parametrize("activation_function", ["gelu", "swiglu"])
def test_mlp_linear_sizes_must_match(activation_function: str) -> None:
    config = _mlp_config(activation_function).model_dump()

    config["down_projection"]["in_features"] = 8
    with pytest.raises(ValidationError, match="up_projection should output the input size of down_projection"):
        MLP.Config(**config)

    config = _mlp_config(activation_function).model_dump()
    config["down_projection"]["out_features"] = _HIDDEN_SIZE + 1
    with pytest.raises(ValidationError, match="the MLP should output its input size"):
        MLP.Config(**config)


def test_mlp_from_yaml() -> None:
    # sizes and initialization of the linears come from their configs, so the MLP needs nothing else to be built
    mlp = MLP.Config(
        **{
            "up_projection": {"in_features": _HIDDEN_SIZE, "out_features": 16},
            "down_projection": {"in_features": 8, "out_features": _HIDDEN_SIZE, "bias": False},
            "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        }
    )()

    assert mlp.up_projection.weight.size() == (16, _HIDDEN_SIZE)
    assert mlp.down_projection.bias is None


def test_glu_interleaving_round_trip() -> None:
    up, gate = torch.randn(3, 5), torch.randn(3, 5)
    assert all(
        torch.equal(a, b)
        for a, b in zip(split_up_gate_tensor_for_mlp(interleave_up_gate_tensor_for_mlp(up, gate)), (up, gate))
    )


def test_mlp_block_config_picked_by_mlp_type() -> None:
    config = TypeAdapter(MLPBlockConfig).validate_python(
        {
            "mlp_type": "MLP",
            "up_projection": {"in_features": _HIDDEN_SIZE, "out_features": 16},
            "down_projection": {"in_features": 8, "out_features": _HIDDEN_SIZE},
            "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        }
    )

    assert type(config()) is MLP
