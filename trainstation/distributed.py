from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
from torch._inductor.config import aten_distributed_optimizations
from torch._inductor.fx_passes.overlap_scheduling import schedule_overlap_bucketing_from_inductor_configs
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard, distribute_tensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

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


def _distribute(tensor: torch.Tensor, mesh: DeviceMesh, placements: list[Placement]) -> DTensor:
    if tensor.is_meta:
        # nothing to scatter, only the local shard's shape is needed (the parameters are initialized later)
        local_shape, _ = compute_local_shape_and_global_offset(tensor.shape, mesh, placements)
        return DTensor.from_local(
            torch.empty(local_shape, dtype=tensor.dtype, device="meta"),
            mesh,
            placements,
            run_check=False,
            shape=tensor.shape,
            stride=tensor.stride(),
        )

    return distribute_tensor(tensor, mesh, placements)


def _distribute_model(model: nn.Module, mesh: DeviceMesh, shard_parameters: bool) -> None:
    """makes every parameter and buffer a DTensor on the data parallel mesh: the parameters are sharded on the
    `fsdp` dimension (ZeRO-3) or replicated (ZeRO-0), always replicated on the `ddp` dimension, buffers are
    replicated"""

    sharding_function = _get_sharding_function(ProcessGroupManager.get_data_parallel_sharding_world_size())
    replicate = [Replicate()] * mesh.ndim

    distributed = {}
    for module in model.modules():
        for name, parameter in list(module.named_parameters(recurse=False)):
            if id(parameter) not in distributed:
                placements = [Replicate(), sharding_function(parameter) if shard_parameters else Replicate()]
                distributed[id(parameter)] = nn.Parameter(
                    _distribute(parameter.data, mesh, placements), requires_grad=parameter.requires_grad
                )

            module.register_parameter(name, distributed[id(parameter)])

        for name, buffer in list(module.named_buffers(recurse=False)):
            module.register_buffer(
                name, _distribute(buffer, mesh, replicate), persistent=name not in module._non_persistent_buffers_set
            )


# the parameters gathered in the current forward (by the storage of their gathered local tensor), set while a model
# frees its gathered parameters after forward (`_free_gathered_parameters_after_forward`)
_GATHERED_PARAMETERS: dict[int, tuple[weakref.ref, nn.Parameter, torch.dtype | None]] | None = None


@dataclass
class _GatheredParameterView:
    """a gathered parameter (or a view of it) saved for backward, without the gathered tensor, `spec` is None for a
    local view (the MoE's experts run on the local tensors of their gathered weights)"""

    parameter: nn.Parameter
    compute_dtype: torch.dtype | None
    spec: DTensorSpec | None
    local_size: torch.Size
    local_stride: tuple[int, ...]
    local_storage_offset: int


def _pack_gathered_parameter(tensor: torch.Tensor) -> torch.Tensor | _GatheredParameterView:
    if _GATHERED_PARAMETERS is None:
        return tensor

    local_tensor = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    gathered = _GATHERED_PARAMETERS.get(local_tensor.untyped_storage().data_ptr())

    # the storage can only be the gathered parameter's while the gathered tensor is alive
    if gathered is None or gathered[0]() is None:
        return tensor

    _, parameter, compute_dtype = gathered

    return _GatheredParameterView(
        parameter=parameter,
        compute_dtype=compute_dtype,
        spec=tensor._spec if isinstance(tensor, DTensor) else None,
        local_size=local_tensor.size(),
        local_stride=local_tensor.stride(),
        local_storage_offset=local_tensor.storage_offset(),
    )


@torch.no_grad()
def _unpack_gathered_parameter(packed: torch.Tensor | _GatheredParameterView) -> torch.Tensor:
    if not isinstance(packed, _GatheredParameterView):
        return packed

    # gathered again in backward, and viewed like the tensor that was saved
    parameter = packed.parameter
    if packed.compute_dtype is not None:
        parameter = parameter.to(packed.compute_dtype)

    gathered = parameter.redistribute(placements=[Replicate()] * parameter.device_mesh.ndim)
    local_tensor = gathered._local_tensor.as_strided(
        packed.local_size, packed.local_stride, packed.local_storage_offset
    )

    if packed.spec is None:
        return local_tensor

    return DTensor.from_local(
        local_tensor,
        packed.spec.mesh,
        packed.spec.placements,
        run_check=False,
        shape=packed.spec.shape,
        stride=packed.spec.stride,
    )


def _free_gathered_parameters_after_forward(model: nn.Module) -> None:
    """the gathered parameters that backward needs (e.g. the weight of a linear layer) are not kept alive till
    backward, they are gathered again when backward needs them (ZeRO-3), every other tensor saved for backward is
    kept as is"""

    hooks = torch.autograd.graph.saved_tensors_hooks(_pack_gathered_parameter, _unpack_gathered_parameter)

    def _start(module: nn.Module, args: tuple) -> None:
        global _GATHERED_PARAMETERS
        _GATHERED_PARAMETERS = {}
        hooks.__enter__()

    def _end(module: nn.Module, args: tuple, output) -> None:
        global _GATHERED_PARAMETERS
        hooks.__exit__(None, None, None)
        _GATHERED_PARAMETERS = None

    model.register_forward_pre_hook(_start)
    model.register_forward_hook(_end, always_call=True)


def _gather_parameter(
    parameter: DTensor, compute_dtype: torch.dtype | None, communication_dtype: torch.dtype | None
) -> DTensor:
    """the parameter cast to the compute dtype and gathered on every data parallel rank (like SimpleFSDP), in backward
    the gradient is cast to the communication dtype and reduced to the parameter's placements (reduce-scattered on the
    sharded mesh dimensions, all-reduced on the replicated ones), then cast back to the parameter's dtype"""

    gathered = parameter.redistribute(
        placements=[Replicate()] * parameter.device_mesh.ndim,
        forward_dtype=compute_dtype,
        backward_dtype=communication_dtype,
    )

    if _GATHERED_PARAMETERS is not None:
        local_tensor = gathered._local_tensor
        _GATHERED_PARAMETERS[local_tensor.untyped_storage().data_ptr()] = (
            weakref.ref(local_tensor),
            parameter,
            compute_dtype,
        )

    return gathered


def _must_recompute(ctx, op, *args, **kwargs) -> CheckpointPolicy:
    return CheckpointPolicy.MUST_RECOMPUTE


def _gather_parameters_in_forward(
    module: nn.Module,
    compute_dtype: torch.dtype | None,
    communication_dtype: torch.dtype | None,
    recompute_in_backward: bool,
) -> None:
    """reading a parameter of the module (`module.weight`) gives the gathered parameter (like SimpleFSDP), the
    parameter itself stays sharded (it is what `named_parameters`, the optimizer and the state dict see)

    with `recompute_in_backward` (ZeRO-3), a compiled model gathers the parameters again in backward instead of saving
    the gathered parameters (like SimpleFSDP: the gather is checkpointed with a must recompute policy, which the
    compiler's partitioner follows), eager models free them with saved tensor hooks instead (see
    `_free_gathered_parameters_after_forward`)"""

    # a parameter can be None (e.g. a linear layer's bias without bias)
    names = [name for name, parameter in module._parameters.items() if parameter is not None]
    if len(names) == 0:
        return

    def _gather(parameter: nn.Parameter) -> DTensor:
        # without gradients (evaluation) there is no backward to recompute in
        if recompute_in_backward and torch.compiler.is_compiling() and torch.is_grad_enabled():
            return checkpoint(
                _gather_parameter,
                parameter,
                compute_dtype,
                communication_dtype,
                use_reentrant=False,
                context_fn=partial(create_selective_checkpoint_contexts, _must_recompute),
            )

        return _gather_parameter(parameter, compute_dtype, communication_dtype)

    def _get_property(name: str) -> property:
        return property(lambda self: _gather(self._parameters[name]))

    module_class = module.__class__
    # same name, so the module prints (and is matched by class name) as before
    module.__class__ = type(module_class.__name__, (module_class,), {name: _get_property(name) for name in names})


def _schedule_overlap_bucketing(graph: torch.fx.Graph) -> torch.fx.GraphModule:
    return schedule_overlap_bucketing_from_inductor_configs(graph.owning_module)


def _enable_communication_bucketing_and_overlap(bucket_cap_mb: float | None) -> None:
    """like SimpleFSDP (torchtitan's auto bucketing), inductor buckets the all-gathers and reduce-scatters and schedules
    them to overlap with the computation (the all-gathers of a block are prefetched during the previous block), the
    buckets are at most `bucket_cap_mb` (inductor picks it from its NCCL model when None)"""

    aten_distributed_optimizations.pre_bucketing_fsdp_collectives_bucket_cap_mb = bucket_cap_mb
    aten_distributed_optimizations.collective_bucketing = True
    # no ordering dependencies: inductor materializes every tensor such a dependency points at instead of fusing it
    # (5.7 GiB more peak memory for a 2B model on 8 MI355X), its own reordering is off so it keeps the scheduled order
    # anyway (the collectives still overlap with the computation)
    aten_distributed_optimizations.insert_overlap_deps = False

    # the overlap scheduling pass replaces inductor's reordering
    torch._inductor.config.allow_buffer_reuse = False
    torch._inductor.config.reorder_for_peak_memory = False
    torch._inductor.config.reorder_for_compute_comm_overlap = False
    torch._inductor.config.post_grad_custom_post_pass = _schedule_overlap_bucketing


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
    """makes every parameter and buffer of the models a DTensor on the data parallel mesh, the model runs on DTensors
    (the inputs are DTensors sharded on the batch, see `distribute_batch`) so every activation is a DTensor too

    with ZeRO-3 the parameters are sharded on the `fsdp` mesh dimension and gathered every time they are read in
    forward (their gradients are reduce-scattered back in backward), with ZeRO-0 they are replicated, the parameters
    are always replicated on the `ddp` mesh dimension (their gradients are all-reduced in backward)

    like SimpleFSDP, a compiled model is a single graph and inductor buckets the collectives and overlaps them with the
    computation

    only data parallel training is supported at the moment

    Args:
        args (TrainingArgs): training args
        model_container (ModelContainer): model container

    Returns:
        ModelContainer: the distributed model container
    """

    stage = args.distributed_args.stage
    torch_compile = args.kernel_args.torch_compile
    dtype = args.mixed_precision_args.dtype
    communication_dtype = args.distributed_args.communication_dtype
    efficient_initialization = args.model_args.efficient_initialization

    assert stage in [0, 3], "only ZeRO-0 (replicated) and ZeRO-3 (sharded) are supported"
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

        # the overlap scheduling estimates the runtimes of the collectives and the computation on NVIDIA and AMD GPUs
        if (
            Accelerator.get_accelerator() in [Accelerator.cuda, Accelerator.rocm]
            and Accelerator.get_torch_compile_backend() == "inductor"
        ):
            _enable_communication_bucketing_and_overlap(args.distributed_args.fsdp_bucket_cap_mb)

    device = Accelerator.get_current_device()
    dp_mesh = ProcessGroupManager.get_data_parallel_mesh()

    compute_dtype = string_to_torch_dtype(dtype)
    communication_dtype = string_to_torch_dtype(communication_dtype)

    if args.distributed_args.activation_checkpointing_method is not None:
        log_rank_0(logging.INFO, "using activation checkpointing")

        for model in model_container:
            apply_activation_checkpointing(
                model,
                args.distributed_args.activation_checkpointing_method,
                **args.distributed_args.activation_checkpointing_args,
            )

    for i, model in enumerate(model_container):
        if efficient_initialization:
            # the model is on the meta device (its initializations did nothing), it is materialized and initialized
            # after sharding, which marks the parameters it initializes
            unmark_parameters(model)
        else:
            # moving and sharding the model replace its parameters and buffers, their markers are restored after
            marker_map = get_initialized_marker_map(model)
            model = model.to(device)

        _distribute_model(model, dp_mesh, shard_parameters=stage == 3)

        if efficient_initialization:
            model = _reset_parameters(model, device)
        else:
            set_initialized_marker_map(model, marker_map)

        # every component marks the parameters it initializes
        assert_parameters_initialized(model)

        # nothing to gather or cast for replicated parameters already in the compute dtype
        parameter_dtypes = {parameter.dtype for parameter in model.parameters()}
        if stage == 3 or parameter_dtypes != {compute_dtype}:
            for module in model.modules():
                _gather_parameters_in_forward(
                    module,
                    compute_dtype=compute_dtype,
                    communication_dtype=communication_dtype,
                    recompute_in_backward=stage == 3,
                )

        # saved tensor hooks don't apply inside compiled graphs, compiled models keep the gathered parameters till
        # backward
        if stage == 3 and not torch_compile:
            _free_gathered_parameters_after_forward(model)

        if torch_compile:
            # a single graph for the model (like SimpleFSDP), so the compiler sees the collectives of every block to
            # bucket and overlap them with the computation
            model = torch.compile(model, backend=Accelerator.get_torch_compile_backend(), fullgraph=True)

        model_container[i] = model

    return model_container


def distribute_batch(*tensors: torch.Tensor) -> tuple[DTensor, ...]:
    """every data parallel rank's micro batch as a single DTensor sharded on the batch dimension"""

    mesh = ProcessGroupManager.get_data_parallel_mesh()
    return tuple(DTensor.from_local(tensor, mesh, [Shard(0)] * mesh.ndim, run_check=False) for tensor in tensors)


@torch.no_grad()
def reduce_gradients(model_container: ModelContainer, communication_dtype: torch.dtype | None = None) -> None:
    """reduces the gradients that aren't on the placements of their parameters (the gathers already reduce the
    gradients of the parameters in backward, so this is a safety net for parameters used without being gathered)"""

    for model in model_container:
        for parameter in model.parameters():
            gradient = parameter.grad
            if gradient is None or gradient.placements == parameter.placements:
                continue

            dtype = gradient.dtype
            if communication_dtype is not None:
                gradient = gradient.to(communication_dtype)

            parameter.grad = gradient.redistribute(placements=parameter.placements).to(dtype)
