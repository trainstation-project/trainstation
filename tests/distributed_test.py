import pytest
import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.tensor import Shard

from trainstation.accelerator import Accelerator
from trainstation.distributed import _get_sharding_function
from trainstation.enums import GradientCheckpointingMethod
from trainstation.gradient_checkpointing import apply_gradient_checkpointing
from trainstation.models import MLP
from trainstation.models.mlp import MLPBlock
from trainstation.utils import get_module_class_from_name


def _mlp(num_layers: int = 3) -> MLP:
    return MLP(vocab_size=16, hidden_size=8, intermediate_size=16, num_layers=num_layers)


def test_get_module_class_from_name() -> None:
    model = _mlp()

    assert get_module_class_from_name(model, "MLPBlock") is MLPBlock
    assert get_module_class_from_name(model, "MLP") is MLP
    assert get_module_class_from_name(model, "LayerNorm") is nn.LayerNorm
    assert get_module_class_from_name(model, "Missing") is None


def test_mlp_no_split_modules_are_its_blocks() -> None:
    model = _mlp()
    assert [get_module_class_from_name(model, name) for name in model._no_split_modules] == [MLPBlock]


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
def test_block_gradient_checkpointing(num_blocks: int | None, expected: int) -> None:
    model = _mlp(num_layers=3)
    input_ids = torch.randint(0, 16, (2, 5))
    reference = model(input_ids)

    apply_gradient_checkpointing(
        model, GradientCheckpointingMethod.block, block_name="MLPBlock", num_blocks=num_blocks
    )

    assert sum(isinstance(block, CheckpointWrapper) for block in model.blocks) == expected
    assert torch.allclose(model(input_ids), reference)


def test_torch_compile_backend() -> None:
    expected = "neuron" if Accelerator.get_accelerator() == Accelerator.trainium else "inductor"
    assert Accelerator.get_torch_compile_backend() == expected
