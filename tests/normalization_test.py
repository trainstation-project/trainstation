from functools import partial

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ValidationError

from trainstation.arguments.base import BaseArgs
from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.normalization import (
    LayerNorm,
    Normalization,
    PNorm,
    RMSNorm,
)


def test_layernorm_matches_pytorch() -> None:
    norm = LayerNorm.Config(normalized_shape=8, eps=1e-6)()
    reference = nn.LayerNorm(8, eps=1e-6)

    assert torch.equal(norm.weight, reference.weight)
    assert torch.equal(norm.bias, reference.bias)

    x = torch.randn(2, 3, 8)
    assert torch.equal(norm(x), reference(x))

    assert LayerNorm.Config(normalized_shape=8, bias=False)().bias is None


def test_rmsnorm_matches_pytorch() -> None:
    norm = RMSNorm.Config(normalized_shape=8, eps=1e-6)()
    reference = nn.RMSNorm(8, eps=1e-6)

    assert torch.equal(norm.weight, reference.weight)

    x = torch.randn(2, 3, 8)
    assert torch.equal(norm(x), reference(x))


@pytest.mark.parametrize("p", [1, 2, 3])
def test_p_norm(p: int) -> None:
    norm = PNorm.Config(normalized_shape=8, p=p, weight_initializer=partial(nn.init.constant_, val=2))()
    x = torch.randn(2, 3, 8)

    assert torch.allclose(norm(x), 2 * F.normalize(x, p=p, dim=-1, eps=1e-5))


@pytest.mark.parametrize(
    "config,reference",
    [
        (LayerNorm.Config(normalized_shape=8, elementwise_affine=False), nn.LayerNorm(8, elementwise_affine=False)),
        (
            RMSNorm.Config(normalized_shape=8, elementwise_affine=False),
            nn.RMSNorm(8, eps=1e-5, elementwise_affine=False),
        ),
        (PNorm.Config(normalized_shape=8, p=2, elementwise_affine=False), None),
    ],
)
def test_normalization_without_elementwise_affine(config, reference: nn.Module | None) -> None:
    norm = config()

    assert list(norm.parameters()) == []

    x = torch.randn(2, 3, 8)
    expected = F.normalize(x, p=2, dim=-1, eps=1e-5) if reference is None else reference(x)
    assert torch.equal(norm(x), expected)

    # meta-device initialization has nothing to initialize
    norm.reset_parameters()


def test_normalization_initializers() -> None:
    norm = LayerNorm.Config(
        normalized_shape=8,
        weight_initializer=partial(nn.init.constant_, val=0.5),
        bias_initializer=partial(nn.init.constant_, val=0.1),
    )()

    assert torch.equal(norm.weight, torch.full((8,), 0.5))
    assert torch.equal(norm.bias, torch.full((8,), 0.1))


class _Mixer(BaseArgs):
    norm: Normalization.Config | None


@pytest.mark.parametrize(
    "config,normalization_class",
    [
        ({"type": "LayerNorm", "normalized_shape": 8}, LayerNorm),
        ({"type": "RMSNorm", "normalized_shape": 8}, RMSNorm),
        ({"type": "PNorm", "normalized_shape": 8, "p": 2}, PNorm),
    ],
)
def test_normalization_config_picked_by_type(config: dict, normalization_class: type[nn.Module]) -> None:
    mixer = _Mixer(norm=config)
    assert type(mixer.norm) is normalization_class.Config

    # PNorm's config subclasses RMSNorm's, calling it still builds a PNorm
    assert type(mixer.norm()) is normalization_class

    # dumping adds the type, so the dump loads back to the same config
    assert mixer.model_dump()["norm"]["type"] == normalization_class.__name__
    assert _Mixer(**mixer.model_dump()) == mixer


def test_normalization_config_object() -> None:
    # a config object is kept as is (like torchtitan's configs written in Python)
    config = PNorm.Config(normalized_shape=8, p=3)
    assert _Mixer(norm=config).norm is config


@pytest.mark.parametrize(
    "type_name,match",
    [("BatchNorm", "unexpected type"), (ParameterizedLinear.__name__, "is not a Normalization.Config")],
)
def test_normalization_config_rejects_other_types(type_name: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _Mixer(norm={"type": type_name, "normalized_shape": 8})


def test_normalization_efficient_initialization() -> None:
    config = LayerNorm.Config(normalized_shape=8, weight_initializer=partial(nn.init.constant_, val=0.5))

    with torch.device("meta"):
        norm = config()

    norm = norm.to_empty(device="cpu")
    norm.reset_parameters()

    assert torch.equal(norm.weight, torch.full((8,), 0.5))
    assert torch.equal(norm.bias, torch.zeros(8))
