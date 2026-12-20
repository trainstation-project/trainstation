import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.utils.checkpoint import CheckpointPolicy

from tests.helpers import get_toy_transformer, get_toy_transformer_config
from trainstation.activation_checkpointing import (
    ActivationCheckpointingMethod,
    apply_activation_checkpointing,
    get_num_recomputed_flops,
)
from trainstation.activation_checkpointing.selective import _get_policy, _get_save_ops
from trainstation.modeling_utils import Transformer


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
        "type": "MoE",
        "router": {"in_features": 16, "out_features": 4, "bias": False},
        "up_projection": {"num_experts": 4, "in_features": 16, "out_features": 32},
        "down_projection": {"num_experts": 4, "in_features": 16, "out_features": 16},
        "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        "num_experts_per_tok": 2,
        "load_balancer": {"type": "SwitchLossLoadBalancer"},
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


@pytest.mark.parametrize("num_blocks,expected", [(None, 3), (2, 2), (5, 3)])
def test_block_activation_checkpointing_recomputed_flops(num_blocks: int | None, expected: int) -> None:
    config = get_toy_transformer(vocab_size=16, num_layers=3).config
    block_flops = config.blocks[0].get_num_flops(8, backward=False)

    # the forward of the checkpointed blocks is recomputed in backward
    num_recomputed_flops = get_num_recomputed_flops(
        config, ActivationCheckpointingMethod.block, 8, num_blocks=num_blocks, use_reentrant=False
    )
    assert block_flops > 0 and num_recomputed_flops == expected * block_flops

    # selective checkpointing recomputes some of the ops of every block
    assert get_num_recomputed_flops(config, ActivationCheckpointingMethod.selective, 8) is None
