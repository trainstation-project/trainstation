import pytest
import torch

from tests.train_test import _VOCAB_SIZE, _training_config
from trainstation.arguments import TrainingArgs
from trainstation.modeling_utils import (
    Transformer,
    get_model_container,
)


def test_get_model_container_only_supports_transformer() -> None:
    config = _training_config("unused")

    (model,) = get_model_container(TrainingArgs(**config))
    assert isinstance(model, Transformer)
    assert model(torch.randint(0, _VOCAB_SIZE, (2, 5))).logits.shape == (2, 5, _VOCAB_SIZE)

    config["model_args"]["pretrained_config"] = {"model_type": "gpt_base"}
    with pytest.raises(AssertionError, match="only model_type = transformer is supported"):
        get_model_container(TrainingArgs(**config))
