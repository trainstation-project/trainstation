import logging
import os
import time
from functools import partial
from typing import Callable

import torch
import torch.nn as nn

from trainstation.accelerator import Accelerator
from trainstation.arguments import TrainingArgs, get_args
from trainstation.checkpointing import (
    ensure_last_checkpoint_is_saved,
    killswitch_exists,
    load_checkpoint_for_training,
    save_checkpoint,
)
from trainstation.constants import GRAD_NORM, LEARNING_RATE, MEMORY, PARAM_NORM, THROUGHPUT, TOKENS, TRAIN
from trainstation.containers import ModelContainer
from trainstation.data import MegatronDataLoader, get_eval_groups, get_next_batch, get_pretraining_dataloaders
from trainstation.distributed import wrap_model_container_for_distributed_training
from trainstation.graph_capture import graph_capture_teardown, wrap_with_graph_capture
from trainstation.kernels import Kernel, enable_kernels, is_kernel_allowed
from trainstation.logging_utils import (
    DeviceMemoryMonitor,
    ExperimentsTracker,
    MetricsTrackingDict,
    TorchProfiler,
    get_color,
    get_peak_flops,
    get_statistics_from_tensors,
    log_rank_0,
)
from trainstation.modeling_utils import (
    IGNORE_INDEX,
    MoE,
    get_autoregressive_language_modeling_loss,
    get_bits_per_byte,
    get_global_num_tokens,
    get_input_ids_and_labels,
    get_model_container,
    get_num_bytes,
    update_load_balancers,
)
from trainstation.optimization import (
    OptimizerContainer,
    get_learning_rate,
    get_optimizer_container,
    get_scheduler_container,
)
from trainstation.optimization.lr_scheduler import LRSchedulerContainer
from trainstation.parallel import ProcessGroupManager
from trainstation.tokenizer import Tokenizer
from trainstation.train_utils import clip_grad_norm_, get_num_flops_per_step, track_metrics
from trainstation.utils import GarbageCollection


def forward_backward(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    lm_loss_multiplier: torch.Tensor,
    model: nn.Module,
    aux_loss_multiplier: float,
    torch_compile: bool,
) -> torch.Tensor:
    # the loss applies the LM head to chunks of tokens, the logits of all the tokens never exist
    output = model(input_ids, compute_logits=False)
    loss = get_autoregressive_language_modeling_loss(
        output.last_hidden_state,
        model.get_lm_head_weight(),
        labels,
        lm_loss_multiplier,
        torch_compile=torch_compile,
    )

    # the MoE losses are means over the micro batch, averaged across the gradient accumulation steps and the data
    # parallel ranks (FSDP sums the gradients across the ranks)
    aux_loss = output.extra_metrics.aggregate_loss() * aux_loss_multiplier
    (loss + aux_loss).backward()

    return loss.detach()


def train_step(
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer,
    lr_scheduler_container: LRSchedulerContainer,
    train_dataloader: MegatronDataLoader,
    gradient_clipping: float | None,
    sync_every_gradient_accumulation_step: bool,
    gradient_accumulation_steps: int,
    track_model_statistics: bool,
    forward_backward_function: Callable[..., torch.Tensor],
    graph_capture: bool,
) -> tuple[MetricsTrackingDict, MetricsTrackingDict, MetricsTrackingDict, float]:
    assert len(model_container) == 1
    model = model_container[0]

    # skip the gradient reduction on all but the last gradient accumulation step
    if not sync_every_gradient_accumulation_step:
        model.set_requires_gradient_sync(False)

    train_metrics_tracker = MetricsTrackingDict({})
    param_norm_tracker = MetricsTrackingDict({})
    grad_norm_tracker = MetricsTrackingDict({})

    # a captured graph accumulates the gradients in the same tensors at every replay, so they are zeroed (not freed)
    optimizer_container.zero_grad(set_to_none=not graph_capture)

    # load every micro batch upfront to normalize the loss by the number of tokens in the whole step (across the
    # gradient accumulation steps and the data parallel ranks), FSDP sums the gradients across the ranks
    data_loading_start_time = time.perf_counter()
    batches = [get_input_ids_and_labels(get_next_batch(train_dataloader)) for _ in range(gradient_accumulation_steps)]
    data_loading_time = time.perf_counter() - data_loading_start_time
    lm_loss_multiplier = 1 / get_global_num_tokens([labels for _, labels in batches])

    for step, (input_ids, labels) in enumerate(batches):
        if step == gradient_accumulation_steps - 1:
            model.set_requires_gradient_sync(True)

        # with graph capture, the loss is the graph's output (overwritten by the next replay), it is added to the
        # tracker right away
        loss = forward_backward_function(input_ids, labels, lm_loss_multiplier)

        with torch.inference_mode():
            train_metrics_tracker = train_metrics_tracker + {"loss": loss}

    if track_model_statistics:
        param_norm_tracker = param_norm_tracker + get_statistics_from_tensors(
            tensors=model.named_parameters(), prefix="param"
        )

        grad_norm_tracker = grad_norm_tracker + get_statistics_from_tensors(
            tensors=((name, tensor.grad) for name, tensor in model.named_parameters()), prefix="grad"
        )

    grad_norm = clip_grad_norm_(model_container, gradient_clipping)

    optimizer_container.step()
    lr_scheduler_container.step()
    # the load balancers of the MoEs follow the loads of the step (the auxiliary-loss-free expert biases)
    update_load_balancers(model)

    with torch.inference_mode():
        # every rank's loss is already normalized by the global number of tokens, so the step's loss is the sum
        # across the ranks
        train_metrics_tracker = train_metrics_tracker.all_reduce(average=False)
        train_metrics_tracker["grad_norm"] = grad_norm

    return train_metrics_tracker, param_norm_tracker, grad_norm_tracker, data_loading_time


def track_val_metrics(
    global_step: int,
    global_step_in_tokens: int,
    experiments_tracker: ExperimentsTracker,
    metrics_tracker: MetricsTrackingDict,
    group_name: str | None,
    context: str = "val",
) -> None:
    """tracks metrics like validation loss

    Args:
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        experiments_tracker (ExperimentsTracker): experiments tracker
        metrics_tracker (MetricsTrackingDict): metrics tracker
        group_name (str | None): name of the validation / test dataset, None for all of them
        context (str): context
    """

    # same colors as torchtitan's validation logs
    color = get_color()

    message = f"{color.yellow}step = {global_step:,}, tokens = {global_step_in_tokens:,}"
    message += f", group_name = {'all' if group_name is None else group_name}"

    for key in metrics_tracker:
        if key == "tokens":
            continue

        message += f", {color.green if key == 'loss' else color.reset}{context}-{key} = {metrics_tracker[key]:.4f}"

    log_rank_0(logging.INFO, message + color.reset)

    message = {key if group_name is None else f"{group_name}-{key}": metrics_tracker[key] for key in metrics_tracker}
    experiments_tracker.track(message, step=global_step, context=context)


def _get_val_metrics(
    totals: torch.Tensor, global_step_in_tokens: int, track_bits_per_byte: bool
) -> MetricsTrackingDict:
    """the metrics of the summed loss, number of tokens and number of bytes of an evaluation"""

    # normalized by the number of tokens, like the training loss
    loss = totals[0] / totals[1]
    metrics_tracker = MetricsTrackingDict(
        {"loss": loss, "perplexity": torch.exp(loss), "tokens": global_step_in_tokens}
    )

    if track_bits_per_byte:
        metrics_tracker["bits-per-byte"] = get_bits_per_byte(totals[0], totals[2])

    return metrics_tracker


@torch.no_grad()
def evaluate(
    val_dataloaders: list[MegatronDataLoader],
    groups: list[tuple[str, list[str]]],
    model_container: ModelContainer,
    global_step: int,
    global_step_in_tokens: int,
    experiments_tracker: ExperimentsTracker,
    context: str,
    torch_compile: bool,
    token_byte_lengths: torch.Tensor | None = None,
) -> None:
    """main validation loop for the program, every dataset is read entirely, the loss is tracked for every dataset of
    a dataloader (when it has several), for every dataloader and for all of them (when there are several), each
    normalized by its number of tokens

    Args:
        val_dataloaders (list[MegatronDataLoader]): a dataloader per validation (or test) group of datasets
        groups (list[tuple[str, list[str]]]): name and Megatron prefixes of every dataloader (`get_eval_groups`)
        model_container (ModelContainer): container of models
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        experiments_tracker (ExperimentsTracker): metrics tracker
        context (str): context
        torch_compile (bool): compile the loss
        token_byte_lengths (torch.Tensor | None): number of bytes of every token (`Tokenizer`), on the device, the
            bits per byte are tracked with it
    """

    model_container.eval()

    assert len(model_container) == 1
    model = model_container[0]

    track_kwargs = dict(
        global_step=global_step,
        global_step_in_tokens=global_step_in_tokens,
        experiments_tracker=experiments_tracker,
        context=context,
    )

    get_metrics = partial(
        _get_val_metrics,
        global_step_in_tokens=global_step_in_tokens,
        track_bits_per_byte=token_byte_lengths is not None,
    )

    # the totals of all the dataloaders
    all_totals = torch.zeros(3, dtype=torch.float64)
    num_evaluated = 0

    for (group_name, prefixes), val_dataloader in zip(groups, val_dataloaders):
        if val_dataloader is None:
            continue

        val_dataloader.reset()

        # the summed loss, number of tokens and number of bytes of every dataset, in fp64 to sum a whole dataset exactly
        totals = torch.zeros(len(prefixes), 3, dtype=torch.float64, device=Accelerator.get_current_device())
        for batch in val_dataloader:
            input_ids, labels = get_input_ids_and_labels(batch)
            # the padding of the last partial batch (so every rank runs the same batches) isn't counted
            labels = labels.masked_fill(batch["is_padding"].to(labels.device).unsqueeze(-1), IGNORE_INDEX)
            hidden_states = model(input_ids, compute_logits=False).last_hidden_state

            # a batch can span several datasets (`ConcatDataset` reads them one after the other), the loss of each is
            # computed on its samples (the dataset ids are on the CPU, so this doesn't synchronize)
            dataset_ids = batch["dataset_id"]
            for dataset_id in dataset_ids.unique().tolist():
                # copies from CPU to GPU
                is_other_dataset = (dataset_ids != dataset_id).to(labels.device).unsqueeze(-1)
                dataset_labels = labels.masked_fill(is_other_dataset, IGNORE_INDEX)

                loss = get_autoregressive_language_modeling_loss(
                    hidden_states, model.get_lm_head_weight(), dataset_labels, torch_compile=torch_compile
                )

                num_tokens = (dataset_labels != IGNORE_INDEX).sum()

                if token_byte_lengths is None:
                    num_bytes = num_tokens.new_zeros(())
                else:
                    num_bytes = get_num_bytes(dataset_labels, token_byte_lengths)

                totals[dataset_id] += torch.stack([loss.double(), num_tokens.double(), num_bytes.double()])

        # summed across the ranks, the metrics are computed on the CPU
        totals = MetricsTrackingDict({"totals": totals}).all_reduce(average=False)["totals"].cpu()

        if len(prefixes) > 1:
            # every dataset of the dataloader
            for prefix, dataset_totals in zip(prefixes, totals):
                track_val_metrics(
                    metrics_tracker=get_metrics(dataset_totals),
                    group_name=f"{group_name}/{os.path.basename(prefix)}",
                    **track_kwargs,
                )

        group_totals = totals.sum(dim=0)
        track_val_metrics(metrics_tracker=get_metrics(group_totals), group_name=group_name, **track_kwargs)

        all_totals += group_totals
        num_evaluated += 1

    if num_evaluated > 1:
        track_val_metrics(metrics_tracker=get_metrics(all_totals), group_name=None, **track_kwargs)

    model_container.train()


def train(
    args: TrainingArgs,
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer,
    lr_scheduler_container: LRSchedulerContainer,
    train_dataloader: MegatronDataLoader,
    val_dataloaders: list[MegatronDataLoader],
    test_dataloaders: list[MegatronDataLoader],
    experiments_tracker: ExperimentsTracker,
    num_model_flops_per_step: float,
    num_hardware_flops_per_step: float,
    starting_iteration: int = 0,
    starting_cumulative_cost_usd: float = 0,
    tokenizer: Tokenizer | None = None,
) -> None:
    """main training loop for the program

    Args:
        args (TrainingArgs): training args
        model_container (ModelContainer): container of models
        optimizer_container (OptimizerContainer): container of optimizers
        lr_scheduler_container (LRSchedulerContainer): container of learning rate schedulers
        train_dataloader (MegatronDataLoader): training dataloader
        val_dataloaders (list[MegatronDataLoader]): validation dataloaders
        test_dataloaders (list[MegatronDataLoader]): test dataloaders
        experiments_tracker (ExperimentsTracker): metrics tracker
        num_model_flops_per_step (float): model FLOPs of a global batch (for the model TFLOPS and MFU)
        num_hardware_flops_per_step (float): FLOPs computed on a global batch (for the hardware TFLOPS and HFU)
        starting_iteration (int): starting iteration
        starting_cumulative_cost_usd (float): cost of the training before the starting iteration (from the
            checkpoint)
    """

    num_training_steps = args.training_parameters.num_training_steps
    gradient_clipping = args.training_parameters.gradient_clipping

    eval_during_training = args.training_parameters.eval_during_training
    eval_interval = args.training_parameters.eval_interval
    log_interval = args.logging_args.log_interval
    save_interval = args.save_args.save_interval
    track_model_statistics = args.logging_args.track_model_statistics

    # the name and the datasets of every evaluation dataloader
    val_groups = get_eval_groups(args.dataset.val_data_path)
    test_groups = get_eval_groups(args.dataset.test_data_path)

    model_container.train()

    global_step = starting_iteration
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    global_batch_size = args.training_parameters.global_batch_size

    sequence_length = args.dataset.sequence_length
    tokens_per_batch = global_batch_size * sequence_length
    global_step_in_tokens = global_step * tokens_per_batch

    eval_kwargs = dict(
        model_container=model_container,
        experiments_tracker=experiments_tracker,
        torch_compile=args.kernel_args.torch_compile,
        token_byte_lengths=(
            None if tokenizer is None else tokenizer.token_byte_lengths.to(Accelerator.get_current_device())
        ),
    )

    if eval_during_training:
        evaluate(
            val_dataloaders=val_dataloaders,
            groups=val_groups,
            global_step=global_step,
            global_step_in_tokens=global_step_in_tokens,
            context="val",
            **eval_kwargs,
        )

    torch_profiler = TorchProfiler(args.logging_args.torch_profiler_trace_path)
    torch_profiler.__enter__()

    num_accelerators = ProcessGroupManager.get_world_size()

    device_memory_monitor = DeviceMemoryMonitor()
    peak_flops = get_peak_flops(device_memory_monitor.device_name)
    if peak_flops is None:
        log_rank_0(logging.WARN, f"unknown peak FLOPS for ({device_memory_monitor.device_name}), MFU is not logged")

    cost_per_accelerator_per_second = (
        None
        if args.logging_args.cost_per_accelerator_per_hour is None
        else args.logging_args.cost_per_accelerator_per_hour / 3600
    )
    cumulative_cost_usd = starting_cumulative_cost_usd

    graph_capture = args.kernel_args.graph_capture
    model = model_container[0]

    # the model and the constants are bound, the micro batch and the loss multiplier are the (tensor) inputs
    forward_backward_function = partial(
        forward_backward,
        model=model,
        aux_loss_multiplier=1 / (gradient_accumulation_steps * ProcessGroupManager.get_data_parallel_world_size()),
        torch_compile=args.kernel_args.torch_compile,
    )

    # a captured graph replays the same work for every micro batch, so the gradients are reduced after every micro batch
    sync_every_gradient_accumulation_step = (
        args.distributed_args.sync_every_gradient_accumulation_step or graph_capture
    )

    if graph_capture:
        assert is_kernel_allowed(Kernel.scattermoe) or not any(
            isinstance(module, MoE) for module in model.modules()
        ), "MoEs can't be captured in a graph without ScatterMoE, they synchronize with the CPU"

        log_rank_0(logging.INFO, "using graph capture")
        forward_backward_function = wrap_with_graph_capture(
            forward_backward_function, gradient_accumulation_steps=gradient_accumulation_steps
        )

    start_time = time.perf_counter()
    steps_since_start_time = 0
    data_loading_time = 0

    train_metrics_tracker = MetricsTrackingDict({})
    param_norm_tracker = MetricsTrackingDict({})
    grad_norm_tracker = MetricsTrackingDict({})
    stopped_by_killswitch = False
    garbage_collection = GarbageCollection(args.garbage_collection_args.interval)

    while global_step < num_training_steps:
        global_step += 1
        steps_since_start_time += 1
        global_step_in_tokens += tokens_per_batch
        garbage_collection.step(global_step)

        _train_metrics_tracker, _param_norm_tracker, _grad_norm_tracker, _data_loading_time = train_step(
            model_container=model_container,
            optimizer_container=optimizer_container,
            lr_scheduler_container=lr_scheduler_container,
            train_dataloader=train_dataloader,
            gradient_clipping=gradient_clipping,
            sync_every_gradient_accumulation_step=sync_every_gradient_accumulation_step,
            gradient_accumulation_steps=gradient_accumulation_steps,
            track_model_statistics=track_model_statistics,
            forward_backward_function=forward_backward_function,
            graph_capture=graph_capture,
        )

        train_metrics_tracker = train_metrics_tracker + _train_metrics_tracker
        param_norm_tracker = param_norm_tracker + _param_norm_tracker
        grad_norm_tracker = grad_norm_tracker + _grad_norm_tracker
        data_loading_time += _data_loading_time

        torch_profiler.step()

        if global_step % log_interval == 0:
            current_time = time.perf_counter()
            time_elapsed = current_time - start_time
            step_time = time_elapsed / steps_since_start_time

            train_metrics_tracker = train_metrics_tracker / log_interval
            param_norm_tracker = param_norm_tracker / log_interval
            grad_norm_tracker = grad_norm_tracker / log_interval

            train_metrics_tracker[LEARNING_RATE] = get_learning_rate(lr_scheduler_container)
            train_metrics_tracker[TOKENS] = global_step_in_tokens
            tokens_per_second = tokens_per_batch / step_time / num_accelerators
            model_flops_per_second = num_model_flops_per_step / step_time / num_accelerators
            hardware_flops_per_second = num_hardware_flops_per_step / step_time / num_accelerators

            throughput_tracker = MetricsTrackingDict(
                {
                    "tps": tokens_per_second,
                    "model_tflops": model_flops_per_second / 1e12,
                    "hardware_tflops": hardware_flops_per_second / 1e12,
                    "billion_tokens_per_day": tokens_per_batch * 86400 / step_time / 1e9,
                    "step_time (sec)": step_time,
                    "data_loading (sec)": data_loading_time / steps_since_start_time,
                    "data_loading (%)": 100 * data_loading_time / time_elapsed,
                }
            )

            if peak_flops is not None:
                throughput_tracker["mfu (%)"] = 100 * model_flops_per_second / peak_flops
                throughput_tracker["hfu (%)"] = 100 * hardware_flops_per_second / peak_flops

            memory_stats = device_memory_monitor.get_peak_stats()
            memory_tracker = MetricsTrackingDict({} if memory_stats is None else memory_stats)

            if cost_per_accelerator_per_second is not None:
                cumulative_cost_usd += time_elapsed * num_accelerators * cost_per_accelerator_per_second
                throughput_tracker["cost (USD)"] = cumulative_cost_usd

            track_metrics(
                global_step=global_step,
                global_step_in_tokens=global_step_in_tokens,
                experiments_tracker=experiments_tracker,
                metrics_trackers=[
                    (train_metrics_tracker, TRAIN),
                    (param_norm_tracker, PARAM_NORM),
                    (grad_norm_tracker, GRAD_NORM),
                    (throughput_tracker, THROUGHPUT),
                    (memory_tracker, MEMORY),
                ],
            )

            start_time = current_time
            steps_since_start_time = 0
            data_loading_time = 0
            device_memory_monitor.reset_peak_stats()

            # reset stats
            train_metrics_tracker = MetricsTrackingDict({})
            param_norm_tracker = MetricsTrackingDict({})
            grad_norm_tracker = MetricsTrackingDict({})

        if eval_during_training and (global_step % eval_interval == 0 or global_step == num_training_steps):
            evaluate(
                val_dataloaders=val_dataloaders,
                groups=val_groups,
                global_step=global_step,
                global_step_in_tokens=global_step_in_tokens,
                context="val",
                **eval_kwargs,
            )

        if global_step % save_interval == 0 or global_step == num_training_steps:
            save_checkpoint(
                args=args,
                model_container=model_container,
                optimizer_container=optimizer_container,
                lr_scheduler_container=lr_scheduler_container,
                train_dataloader=train_dataloader,
                experiments_tracker=experiments_tracker,
                iteration=global_step,
                metadata={"cumulative_cost_usd": cumulative_cost_usd},
            )

            # the time to save isn't counted in the throughput (but is in the cost)
            current_time = time.perf_counter()
            if cost_per_accelerator_per_second is not None:
                cumulative_cost_usd += (current_time - start_time) * num_accelerators * cost_per_accelerator_per_second

            start_time = current_time
            steps_since_start_time = 0
            data_loading_time = 0

            # checked in the training loop (not in the callback of an async save, which runs on a background thread)
            if killswitch_exists(args.save_args.save_path):
                log_rank_0(logging.INFO, f"KILLSWITCH found, stopping training after the checkpoint at {global_step}")
                stopped_by_killswitch = True
                break

    if eval_during_training and not stopped_by_killswitch:
        evaluate(
            val_dataloaders=test_dataloaders,
            groups=test_groups,
            global_step=global_step,
            global_step_in_tokens=global_step_in_tokens,
            context="test",
            **eval_kwargs,
        )

    ensure_last_checkpoint_is_saved()
    torch_profiler.__exit__(None, None, None)
    graph_capture_teardown()


def main() -> None:
    """main program"""

    args: TrainingArgs = get_args(TrainingArgs)

    # initialize distributed with nccl for multi-node communications
    process_group_manager = ProcessGroupManager(
        tensor_parallel_world_size=args.distributed_args.tensor_parallel_world_size,
        pipeline_parallel_world_size=args.distributed_args.pipeline_parallel_world_size,
        data_parallel_replication_world_size=args.distributed_args.zero_topology.data_parallel_replication_world_size,
        data_parallel_sharding_world_size=args.distributed_args.zero_topology.data_parallel_sharding_world_size,
        zero_stage=args.distributed_args.stage,
        timeout_minutes=args.distributed_args.timeout_minutes,
        use_async_tensor_parallel=args.distributed_args.use_async_tensor_parallel,
    )

    args.training_parameters.reset_training_parameters(
        data_loading_world_size=ProcessGroupManager.get_data_parallel_world_size()
    )

    Accelerator.set_seed(args.random_args.seed)

    model_container = get_model_container(args)

    # counted before the model is distributed
    model = model_container[0]
    log_rank_0(logging.INFO, f"parameters = {model.config.get_num_parameters(active=False):,}")
    log_rank_0(logging.INFO, f"active parameters = {model.config.get_num_parameters(active=True):,}")

    num_model_flops_per_step, num_hardware_flops_per_step = get_num_flops_per_step(args, model.config)

    model_container = wrap_model_container_for_distributed_training(args, model_container)
    optimizer_container = get_optimizer_container(args.optimizer_args, model_container)

    lr_scheduler_container = get_scheduler_container(
        optimizer_container=optimizer_container,
        num_warmup_steps=args.lr_scheduler_args.num_warmup_steps,
        num_constant_steps=args.lr_scheduler_args.num_constant_steps,
        num_decay_steps=args.lr_scheduler_args.num_decay_steps,
        num_training_steps=args.training_parameters.num_training_steps,
        lr_decay_style=args.lr_scheduler_args.lr_decay_style,
        lr_decay_factor=args.lr_scheduler_args.lr_decay_factor,
        extra_lr_scheduler_args=args.lr_scheduler_args.extra_lr_scheduler_args,
    )

    # the data is already tokenized, the tokenizer is used for FIM and the bits per byte of the evaluation
    tokenizer = None if args.tokenizer_args is None else args.tokenizer_args()
    train_dataloader, val_dataloaders, test_dataloaders = get_pretraining_dataloaders(args, tokenizer)

    starting_iteration = 0
    metadata = {}
    experiments_tracker_state_dict = None

    if args.load_args is not None:
        starting_iteration, metadata, experiments_tracker_state_dict = load_checkpoint_for_training(
            args,
            model_container=model_container,
            optimizer_container=optimizer_container,
            lr_scheduler_container=lr_scheduler_container,
            train_dataloader=train_dataloader,
        )

    experiments_tracker = ExperimentsTracker(
        wandb_args=args.logging_args.wandb_args, checkpoint_metadata=experiments_tracker_state_dict
    )
    experiments_tracker.log_args(args)

    log_rank_0(logging.INFO, process_group_manager)
    log_rank_0(logging.INFO, f"total accelerators = {process_group_manager.get_world_size()}")
    log_rank_0(logging.INFO, f"data parallel size = {process_group_manager.get_data_parallel_world_size()}")

    args.log_args()

    log_rank_0(logging.INFO, "------------------------ model & optimizer list ------------------------")
    for model in model_container:
        log_rank_0(logging.INFO, model)
    for optimizer in optimizer_container:
        log_rank_0(logging.INFO, optimizer)
    log_rank_0(logging.INFO, "-------------------- end of model & optimizer list ---------------------")

    # the model uses the kernels of `kernel_args` in training and evaluation
    with enable_kernels(args.kernel_args.kernels):
        train(
            args,
            model_container=model_container,
            optimizer_container=optimizer_container,
            lr_scheduler_container=lr_scheduler_container,
            train_dataloader=train_dataloader,
            val_dataloaders=val_dataloaders,
            test_dataloaders=test_dataloaders,
            experiments_tracker=experiments_tracker,
            num_model_flops_per_step=num_model_flops_per_step,
            num_hardware_flops_per_step=num_hardware_flops_per_step,
            starting_iteration=starting_iteration,
            starting_cumulative_cost_usd=metadata.get("cumulative_cost_usd", 0),
            tokenizer=tokenizer,
        )

    experiments_tracker.finish()
    ProcessGroupManager.destroy_process_groups()


if __name__ == "__main__":
    main()
