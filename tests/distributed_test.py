import pytest
import torch
import torch._inductor.config
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.tensor import Shard
from torch.utils.checkpoint import CheckpointPolicy

from tests.utils import get_toy_transformer, get_toy_transformer_config
from trainstation.accelerator import Accelerator
from trainstation.activation_checkpointing import apply_activation_checkpointing
from trainstation.activation_checkpointing.selective import _get_policy, _get_save_ops
from trainstation.distributed import (
    _enable_communication_bucketing_and_overlap,
    _get_sharding_function,
    _schedule_overlap_bucketing,
)
from trainstation.enums import ActivationCheckpointingMethod
from trainstation.modeling_utils import Transformer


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


def _toy_moe_transformer(num_layers: int) -> Transformer:
    config = get_toy_transformer_config(vocab_size=16, num_layers=num_layers)
    config.pop("model_type")

    block = dict(config["blocks"][0])
    block["mlp_block"] = {
        "mlp_type": "MoE",
        "router": {"in_features": 16, "out_features": 4, "bias": False},
        "up_projection": {"num_experts": 4, "in_features": 16, "out_features": 32},
        "down_projection": {"num_experts": 4, "in_features": 16, "out_features": 16},
        "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        "num_experts_per_tok": 2,
    }
    config["blocks"] = [block] * num_layers

    return Transformer.Config(**config)()


@pytest.mark.parametrize("mlp_type", ["MLP", "MoE"])
@pytest.mark.parametrize("num_blocks,expected", [(None, 3), (2, 2)])
def test_selective_activation_checkpointing(mlp_type: str, num_blocks: int | None, expected: int) -> None:
    torch.manual_seed(0)
    model = get_toy_transformer(vocab_size=16, num_layers=3) if mlp_type == "MLP" else _toy_moe_transformer(3)
    input_ids = torch.randint(0, 16, (2, 5))

    reference = model(input_ids).logits
    reference.sum().backward()
    reference_gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
    model.zero_grad()

    apply_activation_checkpointing(model, ActivationCheckpointingMethod.selective, num_blocks=num_blocks)

    assert [isinstance(block, CheckpointWrapper) for block in model.blocks] == [True] * expected + [False] * (
        3 - expected
    )

    # the recomputation gives the same outputs and gradients
    logits = model(input_ids).logits
    logits.sum().backward()

    assert torch.allclose(logits, reference)
    for name, parameter in model.named_parameters():
        name = name.replace("_checkpoint_wrapped_module.", "")
        assert torch.allclose(parameter.grad, reference_gradients[name], atol=1e-6), name


class _Context:
    def __init__(self, is_recompute: bool) -> None:
        self.is_recompute = is_recompute


def test_selective_activation_checkpointing_policy() -> None:
    aten = torch.ops.aten
    x, weight, router_weight = torch.randn(4, 8), torch.randn(8, 16), torch.randn(8, 3)

    # the router's linear is (out=3, in=8), its matmuls are (in=8, out=3)
    policy = _get_policy(_get_save_ops(), mm_recompute_shapes={(8, 3)})
    forward = _Context(is_recompute=False)

    # every second matmul is recomputed
    assert [policy(forward, aten.mm.default, x, weight) for _ in range(4)] == [
        CheckpointPolicy.MUST_SAVE,
        CheckpointPolicy.PREFER_RECOMPUTE,
    ] * 2

    # the router's matmuls are always recomputed (and not counted)
    assert policy(forward, aten.mm.default, x, router_weight) == CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(forward, aten.mm.default, x, weight) == CheckpointPolicy.MUST_SAVE

    # the recomputation counts its own matmuls
    assert policy(_Context(is_recompute=True), aten.mm.default, x, weight) == CheckpointPolicy.MUST_SAVE

    # attention and communication are saved, cheap ops are recomputed
    assert policy(forward, aten._scaled_dot_product_cudnn_attention.default) == CheckpointPolicy.MUST_SAVE
    assert policy(forward, torch.ops._c10d_functional.reduce_scatter_tensor.default) == CheckpointPolicy.MUST_SAVE
    assert policy(forward, aten.mul.Tensor, x, x) == CheckpointPolicy.PREFER_RECOMPUTE


def test_torch_compile_backend() -> None:
    expected = "neuron" if Accelerator.get_accelerator() == Accelerator.trainium else "inductor"
    assert Accelerator.get_torch_compile_backend() == expected


@pytest.mark.parametrize("bucket_cap_mb", [None, 25.0])
def test_communication_bucketing_and_overlap(monkeypatch: pytest.MonkeyPatch, bucket_cap_mb: float | None) -> None:
    config = torch._inductor.config
    distributed_config = config.aten_distributed_optimizations

    # restored after the test (inductor's config is global)
    for module, name in [
        (distributed_config, "pre_bucketing_fsdp_collectives_bucket_cap_mb"),
        (distributed_config, "collective_bucketing"),
        (distributed_config, "insert_overlap_deps"),
        (config, "allow_buffer_reuse"),
        (config, "reorder_for_peak_memory"),
        (config, "reorder_for_compute_comm_overlap"),
        (config, "post_grad_custom_post_pass"),
    ]:
        monkeypatch.setattr(module, name, getattr(module, name))

    _enable_communication_bucketing_and_overlap(bucket_cap_mb)

    # None lets inductor pick the bucket size
    assert distributed_config.pre_bucketing_fsdp_collectives_bucket_cap_mb == bucket_cap_mb
    assert distributed_config.collective_bucketing
    # the ordering dependencies cost memory, inductor keeps the scheduled order without them
    assert not distributed_config.insert_overlap_deps

    # the overlap scheduling pass replaces inductor's reordering
    assert not config.allow_buffer_reuse and not config.reorder_for_peak_memory
    assert not config.reorder_for_compute_comm_overlap
    assert config.post_grad_custom_post_pass is _schedule_overlap_bucketing
