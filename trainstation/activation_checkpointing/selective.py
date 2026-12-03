import torch
import torch.nn as nn
from torch._functorch.partitioners import get_default_op_list
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts


# matmuls (torch.ops.aten.mm.default etc) are counted to recompute every second one, some backends register linear
# as a leaf op instead of decomposing it into mm
_MM_OPS = (torch.ops.aten.mm.default, torch.ops.aten.mm.dtype, torch.ops.aten.linear.default)


def _resolve_ops(op_specs: list) -> set:
    """an op spec is an op or a (root, dotted path) pair for an op that may not be registered (skipped then)"""

    ops = set()
    for spec in op_specs:
        if isinstance(spec, tuple):
            op, path = spec
            try:
                for part in path.split("."):
                    op = getattr(op, part)
            except AttributeError:
                continue

        else:
            op = spec

        ops.add(op)

    return ops


def _get_save_ops() -> set:
    """ops whose outputs are saved (torchtitan's): the compute intensive ops (expensive to recompute) and the
    communication ops (not to communicate again)"""

    compute_ops = [
        # SDPA variants (the flash and efficient attention are compute intensive ops of the partitioner)
        torch.ops.aten._scaled_dot_product_cudnn_attention.default,
        torch.ops.aten._scaled_dot_product_attention_math.default,
        torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default,
        # for low precision training, the absolute maximum used to compute the scaling factor
        torch.ops.aten.max.default,
        torch._higher_order_ops.flex_attention,
        torch.ops.aten.linear.default,
        torch.ops.aten.mm.dtype,
        # topk can be non deterministic, saved to keep the MoE's expert assignments between forward and recompute
        torch.ops.aten.topk.default,
        # inductor compiled code (with torch.compile)
        (torch._higher_order_ops, "inductor_compiled_code"),
    ]

    communication_ops = [
        torch.ops._c10d_functional.reduce_scatter_tensor.default,
        torch.ops._c10d_functional.all_to_all_single.default,
    ]

    save_ops = {op.default for op in get_default_op_list().compute_intensive_ops}
    save_ops.update(_resolve_ops(compute_ops))
    save_ops.update(_resolve_ops(communication_ops))

    return save_ops


def _get_policy(save_ops: set, mm_recompute_shapes: set):
    counts = {"forward": 0, "recompute": 0}

    def _policy(ctx, func, *args, **kwargs) -> CheckpointPolicy:
        # always save the accelerator to CPU copies (e.g. a sync for the MoE's all to all metadata)
        if (
            func == torch.ops.aten._to_copy.default
            and "cuda" in str(args[0].device)
            and str(kwargs.get("device")) == "cpu"
        ):
            return CheckpointPolicy.MUST_SAVE

        mode = "recompute" if ctx.is_recompute else "forward"

        if func in _MM_OPS:
            weight_shape = args[1].shape
            # the linear's weight is (out, in), normalized to the mm's (in, out)
            if func == torch.ops.aten.linear.default:
                weight_shape = torch.Size((weight_shape[1], weight_shape[0]))

            if weight_shape in mm_recompute_shapes:
                return CheckpointPolicy.PREFER_RECOMPUTE

            counts[mode] += 1

        # save the compute and communication ops, except every second matmul
        if func in save_ops:
            if func in _MM_OPS and counts[mode] % 2 == 0:
                return CheckpointPolicy.PREFER_RECOMPUTE

            return CheckpointPolicy.MUST_SAVE

        return CheckpointPolicy.PREFER_RECOMPUTE

    return _policy


def selective_checkpointing(
    model: nn.Module,
    num_blocks: int | None = None,
    force_recompute_mm_shapes_by_names: list[str] = ["mlp_block.router"],
    preserve_rng_state: bool = True,
) -> None:
    """wraps the first `num_blocks` blocks (all of them if None) of `model.blocks` with torchtitan's selective
    activation checkpointing: the outputs of the compute intensive ops (matmuls, attention, ...) and of the
    communication ops are saved, except every second matmul, everything else is recomputed in backward

    Args:
        model (nn.Module): model with `blocks`
        num_blocks (int | None, optional): number of blocks to checkpoint. Defaults to None (all of them).
        force_recompute_mm_shapes_by_names (list[str], optional): the matmuls with the shape of the linear layers
            matching these names (in a block) are always recomputed (any matmul of that shape, not only of those
            layers). Defaults to the MoE's router.
        preserve_rng_state (bool, optional): stash and restore the RNG state, so the recomputation is deterministic
            (e.g. with dropout). Defaults to True.
    """

    # workaround for an interaction between SAC and recompilations, the compiled graphs are selected in insertion order
    # instead of the latest one (https://github.com/pytorch/pytorch/issues/166926)
    torch._C._dynamo.eval_frame._set_lru_cache(False)

    save_ops = _get_save_ops()
    num_blocks = len(model.blocks) if num_blocks is None else min(num_blocks, len(model.blocks))

    for i in range(num_blocks):
        block = model.blocks[i]

        # stored as the mm's weight shape (in, out)
        mm_recompute_shapes = set()
        for name, module in block.named_modules():
            if any(pattern in name for pattern in force_recompute_mm_shapes_by_names):
                assert isinstance(module, nn.Linear), f"{name} should be a linear layer to recompute its matmuls"
                out_features, in_features = module.weight.shape
                mm_recompute_shapes.add((in_features, out_features))

        model.blocks[i] = checkpoint_wrapper(
            block,
            context_fn=lambda shapes=mm_recompute_shapes: create_selective_checkpoint_contexts(
                _get_policy(save_ops, shapes)
            ),
            preserve_rng_state=preserve_rng_state,
        )
