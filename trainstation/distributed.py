from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor import Shard

from trainstation.accelerator import Accelerator
from trainstation.activation_checkpointing import apply_activation_checkpointing
from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.logging_utils import log_rank_0
from trainstation.modeling_utils.parameter import (
    assert_parameters_initialized,
    get_initialized_marker_map,
    set_initialized_marker_map,
    unmark_parameters,
)
from trainstation.parallel import ProcessGroupManager
from trainstation.utils import string_to_torch_dtype


# torch._inductor.config.reorder_for_compute_comm_overlap = True


def _get_sharding_function(data_parallel_sharding_world_size: int):
    def _sharding_function(parameter: nn.Parameter) -> Shard:
        if parameter.size(0) > data_parallel_sharding_world_size or parameter.dim() == 1:
            return Shard(0)
        else:
            for dim in range(1, parameter.dim()):
                if (
                    parameter.size(dim) > data_parallel_sharding_world_size
                    and parameter.size(dim) % data_parallel_sharding_world_size == 0
                ):
                    return Shard(dim)

            log_rank_0(logging.WARN, "sharding along dim=0 since no suitable sharding dimension was found")
            return Shard(0)

    return _sharding_function


def _reset_parameters(model: nn.Module, device: int | str) -> nn.Module:
    model = model.to_empty(device=device)

    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            with torch.device(device):
                module.reset_parameters()

    return model


def wrap_model_container_for_distributed_training(
    args: TrainingArgs, model_container: ModelContainer
) -> ModelContainer:
    """shards the models across the data parallel ranks with FSDP-2, models are always wrapped (stage 0 replicates
    them like DDP) so parameters and gradients are always DTensors

    like torchtitan, every block in `model.blocks` is sharded separately so its parameters are gathered (and freed)
    on their own, the embedding is a separate unit and the final norm with the lm head is another one (with a tied lm
    head, the embedding and the final norm are left to the root unit), ZeRO-3 frees the gathered parameters after
    forward, ZeRO-2 keeps them till backward

    only data parallel training is supported at the moment, tensor and pipeline parallel need the model wrappers

    Args:
        args (TrainingArgs): training args
        model_container (ModelContainer): model container

    Returns:
        ModelContainer: the wrapped model container
    """

    stage = args.distributed_args.stage
    cpu_offload = args.distributed_args.cpu_offload
    torch_compile = args.kernel_args.torch_compile
    dtype = args.mixed_precision_args.dtype
    communication_dtype = args.distributed_args.communication_dtype
    efficient_initialization = args.model_args.efficient_initialization
    data_parallel_sharding_world_size = ProcessGroupManager.get_data_parallel_sharding_world_size()

    assert stage in [0, 2, 3]
    assert args.distributed_args.tensor_parallel_world_size == 1, "tensor parallel is not supported yet"
    assert args.distributed_args.num_pipeline_stages == 1, "pipeline parallel is not supported yet"
    assert dtype != "fp8", "fp8 training is not supported yet"
    assert args.model_args.model_name is None, "loading pretrained models is not supported yet"

    if dtype in ["fp16", "bf16"] and communication_dtype != "fp32":
        log_rank_0(
            logging.WARN,
            f"using ({communication_dtype}) with mixed precision training in ({dtype}), recommended is to use "
            f"({torch.float32})",
        )

    if torch_compile:
        log_rank_0(logging.INFO, "using torch compile")

    device = Accelerator.get_current_device()
    dp_mesh = ProcessGroupManager.get_data_parallel_mesh()

    if args.distributed_args.activation_checkpointing_method is not None:
        log_rank_0(logging.INFO, "using activation checkpointing")

        for model in model_container:
            apply_activation_checkpointing(
                model,
                args.distributed_args.activation_checkpointing_method,
                **args.distributed_args.activation_checkpointing_args,
            )

    sharding_function = _get_sharding_function(data_parallel_sharding_world_size)

    fsdp_kwargs = dict(
        mesh=dp_mesh,
        # don't cast the floating point inputs of the sharded modules to the param dtype, the hidden states are
        # already in the param dtype and side inputs that are deliberately kept in fp32 (like the RoPE cos / sin)
        # shouldn't be rounded at every block
        mp_policy=MixedPrecisionPolicy(
            param_dtype=string_to_torch_dtype(dtype),
            reduce_dtype=string_to_torch_dtype(communication_dtype),
            cast_forward_inputs=False,
        ),
        offload_policy=(
            CPUOffloadPolicy(pin_memory=Accelerator.get_accelerator() in [Accelerator.cuda, Accelerator.rocm])
            if cpu_offload
            else OffloadPolicy()
        ),
    )

    for i, model in enumerate(model_container):
        if torch_compile:
            # every block is compiled on its own (like torchtitan), before its markers are taken and it is sharded,
            # so FSDP's hooks run around the compiled blocks: compiling the whole model breaks its graph at the hooks
            # (dynamo skips them) in the loop over the blocks, which makes dynamo run the model's forward eagerly
            # the blocks share their forward's code, which dynamo compiles again for every block whose guards differ
            # (the MoEs write their metrics under their layer index), past the recompile limit it runs them eagerly
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, len(model.blocks))

            for j, block in enumerate(model.blocks):
                model.blocks[j] = torch.compile(block, backend=Accelerator.get_torch_compile_backend())

        if efficient_initialization:
            # the model is on the meta device (its initializations did nothing), it is materialized and initialized
            # after sharding, which marks the parameters it initializes
            unmark_parameters(model)
        else:
            # moving and sharding the model replace its parameters and buffers, their markers are restored after
            marker_map = get_initialized_marker_map(model)
            model = model.to(device)

        # a tied LM head uses the embedding's weight at the end of the forward, so the embedding stays with the root
        # unit (gathered for the whole forward) instead of being resharded right after its own forward
        is_lm_head_tied = not hasattr(model, "lm_head")

        if not is_lm_head_tied:
            fully_shard(
                model.embedding,
                shard_placement_fn=sharding_function,
                reshard_after_forward=stage == 3,
                **fsdp_kwargs,
            )

        for block in model.blocks:
            fully_shard(block, shard_placement_fn=sharding_function, reshard_after_forward=stage == 3, **fsdp_kwargs)

        if not is_lm_head_tied:
            # the last unit is never resharded after forward since backward starts with it and would gather it right
            # back
            fully_shard(
                [model.norm, model.lm_head],
                shard_placement_fn=sharding_function,
                reshard_after_forward=False,
                **fsdp_kwargs,
            )

        # the root drives the forward / backward hooks of the units, with a tied LM head it also holds the embedding
        # and the last norm, it isn't resharded after forward since the loss uses the LM head's weight after the
        # model's forward (and backward starts with it)
        fully_shard(model, shard_placement_fn=sharding_function, reshard_after_forward=False, **fsdp_kwargs)

        # the loss is normalized by the global number of tokens, so FSDP should sum (not average) the gradients,
        # forcing a plain sum avoids PREMUL_SUM (unsupported by gloo) and post-scaling by 1 is skipped
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_gradient_divide_factor(1.0)
                module.set_force_sum_reduction_for_comms(True)

        if efficient_initialization:
            model = _reset_parameters(model, device)
        else:
            set_initialized_marker_map(model, marker_map)

        # every component marks the parameters it initializes
        assert_parameters_initialized(model)

        model_container[i] = model

    return model_container
