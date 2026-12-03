import pytest
import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.tensor import Shard

from tests.utils import get_toy_transformer
from trainstation.accelerator import Accelerator
from trainstation.activation_checkpointing import apply_activation_checkpointing
from trainstation.distributed import _get_sharding_function
from trainstation.enums import ActivationCheckpointingMethod


@pytest.mark.parametrize(
    "shape,world_size,expected_dim",
    [
        ((8, 4), 2, 0),  # dim 0 is larger than the world size
        ((5,), 8, 0),  # 1D parameters are always sharded on dim 0
        ((2, 16), 4, 1),  # dim 0 is too small, dim 1 is divisible
        ((2, 3), 4, 0),  # no dim is suitable, falls back to dim 0
    ],
)
def test_sharding_function(shape: tuple[int, ...], world_size: int, expected_dim: int) -> None:
    sharding_function = _get_sharding_function(world_size)
    assert sharding_function(nn.Parameter(torch.empty(shape))) == Shard(expected_dim)


@pytest.mark.parametrize("num_blocks,expected", [(None, 3), (2, 2)])
def test_block_activation_checkpointing(num_blocks: int | None, expected: int) -> None:
    model = get_toy_transformer(vocab_size=16, num_layers=3)
    input_ids = torch.randint(0, 16, (2, 5))
    reference = model(input_ids).logits

    apply_activation_checkpointing(model, ActivationCheckpointingMethod.block, num_blocks=num_blocks)

    assert [isinstance(block, CheckpointWrapper) for block in model.blocks] == [True] * expected + [False] * (
        3 - expected
    )
    assert torch.allclose(model(input_ids).logits, reference)


def test_torch_compile_backend() -> None:
    expected = "neuron" if Accelerator.get_accelerator() == Accelerator.trainium else "inductor"
    assert Accelerator.get_torch_compile_backend() == expected
