import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from trainstation.modeling_utils.activations import GELU
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.mlp_blocks import MLP


def test_dropout_without_probability_is_identity() -> None:
    assert type(Dropout.Config()()) is nn.Identity
    assert type(Dropout.Config(p=0)()) is nn.Identity


def test_dropout() -> None:
    config = Dropout.Config(p=0.5)
    dropout = config()

    assert type(dropout) is Dropout
    assert dropout.config is config
    assert dropout.p == 0.5

    x = torch.ones(1000)

    # in training, the kept elements are scaled by 1 / (1 - p)
    y = dropout(x)
    assert set(y.unique().tolist()) <= {0, 2}
    assert 0 < (y == 0).sum() < 1000

    dropout.eval()
    assert torch.equal(dropout(x), x)


@pytest.mark.parametrize("p", [-0.1, 1.5])
def test_dropout_rejects_invalid_probability(p: float) -> None:
    with pytest.raises(ValidationError, match="dropout probability"):
        Dropout.Config(p=p)


def test_blocks_without_dropout_use_identity() -> None:
    mlp = MLP.Config(
        up_projection=ParameterizedLinear.Config(in_features=4, out_features=8),
        down_projection=ParameterizedLinear.Config(in_features=8, out_features=4),
        activation=GELU.Config(),
    )

    assert type(mlp().dropout) is nn.Identity
    assert type(mlp.model_copy(update={"dropout": Dropout.Config(p=0.1)})().dropout) is Dropout

    # the dropout is picked by its probability in YAML
    config = MLP.Config(**(mlp.model_dump() | {"dropout": {"p": 0.1}}))
    assert config.dropout == Dropout.Config(p=0.1)
    assert MLP.Config(**config.model_dump()) == config
