import logging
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
from trainstation.cuda_graph import cuda_graph_teardown, wrap_with_cuda_graph
from trainstation.data import ResumableDataLoader, get_next_batch, get_pretraining_dataloaders
from trainstation.distributed import wrap_model_container_for_distributed_training
from trainstation.kernels import enable_kernels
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
    MoE,
    get_autoregressive_language_modeling_loss,
    get_global_num_tokens,
    get_input_ids_and_labels,
    get_model_container,
)
from trainstation.optimization import (
    OptimizerContainer,
    get_learning_rate,
    get_optimizer_container,
    get_scheduler_container,
)
from trainstation.optimization.lr_scheduler import LRSchedulerContainer
from trainstation.parallel import ProcessGroupManager
from trainstation.train_utils import clip_grad_norm_, track_metrics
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
    train_dataloader: ResumableDataLoader,
    gradient_clipping: float | None,
    sync_every_gradient_accumulation_step: bool,
    gradient_accumulation_steps: int,
    track_model_statistics: bool,
    forward_backward_function: Callable[..., torch.Tensor],
    cuda_graphs: bool,
) -> tuple[MetricsTrackingDict, MetricsTrackingDict, MetricsTrackingDict, float]:
    assert len(model_container) == 1
    model = model_container[0]

    # skip the gradient reduction on all but the last gradient accumulation step
    if not sync_every_gradient_accumulation_step:
        model.set_requires_gradient_sync(False)

    train_metrics_tracker = MetricsTrackingDict({})
    param_norm_tracker = MetricsTrackingDict({})
    grad_norm_tracker = MetricsTrackingDict({})

    # a CUDA graph accumulates the gradients in the same tensors at every replay, so they are zeroed (not freed)
    optimizer_container.zero_grad(set_to_none=not cuda_graphs)

    # load every micro batch upfront to normalize the loss by the number of tokens in the whole step (across the
    # gradient accumulation steps and the data parallel ranks), FSDP sums the gradients across the ranks
    data_loading_start_time = time.perf_counter()
    batches = [get_input_ids_and_labels(get_next_batch(train_dataloader)) for _ in range(gradient_accumulation_steps)]
    data_loading_time = time.perf_counter() - data_loading_start_time
    lm_loss_multiplier = 1 / get_global_num_tokens([labels for _, labels in batches])

    for step, (input_ids, labels) in enumerate(batches):
        if step == gradient_accumulation_steps - 1:
            model.set_requires_gradient_sync(True)

        # with a CUDA graph, the loss is the graph's output (overwritten by the next replay), it is added to the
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
    group_name: str | None = None,
    context: str = "val",
) -> None:
    """tracks metrics like validation loss

    Args:
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        experiments_tracker (ExperimentsTracker): experiments tracker
        metrics_tracker (MetricsTrackingDict): metrics tracker
        group_name (str | None): group name for the validation / test set
        context (str): context
    """

    # same colors as torchtitan's validation logs
    color = get_color()

    message = f"{color.yellow}step = {global_step:,}, tokens = {global_step_in_tokens:,}"
    if group_name is not None:
        message += f", group_name = {group_name}"

    for key in metrics_tracker:
        if key == "tokens":
            continue

        message += f", {color.green if key == 'loss' else color.reset}{context}-{key} = {metrics_tracker[key]:.4f}"

    log_rank_0(logging.INFO, message + color.reset)

    if group_name is None:
        message = metrics_tracker.get_dict()
    else:
        message = {}
        for key in metrics_tracker:
            message[f"{group_name}-{key}"] = metrics_tracker[key]

    experiments_tracker.track(message, step=global_step, context=context)


@torch.no_grad()
def evaluate(
    val_dataloaders: list[ResumableDataLoader],
    model_container: ModelContainer,
    global_step: int,
    global_step_in_tokens: int,
    experiments_tracker: ExperimentsTracker,
    eval_steps: int,
    group_names: list[str | None],
    context: str,
    torch_compile: bool,
) -> None:
    """main validation loop for the program

    Args:
        val_dataloaders (list[ResumableDataLoader]): list of validation dataloaders
        model_container (ModelContainer): container of models
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        experiments_tracker (ExperimentsTracker): metrics tracker
        eval_steps (int): number of steps to run eval for
        group_names (list[str | None]): names of the datasets in validation/test group
        context (str): context
        torch_compile (bool): compile the loss
    """

    model_container.eval()

    assert len(model_container) == 1
    model = model_container[0]

    assert eval_steps is not None

    for group_name, val_dataloader in zip(group_names, val_dataloaders):
        if val_dataloader is None:
            continue

        # normalized by the global number of tokens, like the training loss
        batches = [get_input_ids_and_labels(get_next_batch(val_dataloader)) for _ in range(eval_steps)]
        lm_loss_multiplier = 1 / get_global_num_tokens([labels for _, labels in batches])

        metrics_tracker = MetricsTrackingDict({})
        for input_ids, labels in batches:
            loss = get_autoregressive_language_modeling_loss(
                model(input_ids, compute_logits=False).last_hidden_state,
                model.get_lm_head_weight(),
                labels,
                lm_loss_multiplier,
                torch_compile=torch_compile,
            )
            metrics_tracker = metrics_tracker + {"loss": loss}

        metrics_tracker = metrics_tracker.all_reduce(average=False)
        metrics_tracker["tokens"] = global_step_in_tokens

        track_val_metrics(
            global_step=global_step,
            global_step_in_tokens=global_step_in_tokens,
            experiments_tracker=experiments_tracker,
            metrics_tracker=metrics_tracker,
            group_name=group_name,
            context=context,
        )

    model_container.train()


def train(
    args: TrainingArgs,
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer,
    lr_scheduler_container: LRSchedulerContainer,
    train_dataloader: ResumableDataLoader,
    val_dataloaders: list[ResumableDataLoader],
    test_dataloaders: list[ResumableDataLoader],
    experiments_tracker: ExperimentsTracker,
    num_flops_per_token: int,
    starting_iteration: int = 0,
    starting_cumulative_cost_usd: float = 0,
) -> None:
    """main training loop for the program

    Args:
        args (TrainingArgs): training args
        model_container (ModelContainer): container of models
        optimizer_container (OptimizerContainer): container of optimizers
        lr_scheduler_container (LRSchedulerContainer): container of learning rate schedulers
        train_dataloader (ResumableDataLoader): training dataloader
        val_dataloaders (list[ResumableDataLoader]): validation dataloaders
        test_dataloaders (list[ResumableDataLoader]): test dataloaders
        experiments_tracker (ExperimentsTracker): metrics tracker
        num_flops_per_token (int): training FLOPs per token of the model (for the TFLOPS and MFU)
        starting_iteration (int): starting iteration
        starting_cumulative_cost_usd (float): cost of the training before the starting iteration (from the
            checkpoint)
    """

    num_training_steps = args.training_parameters.num_training_steps
    gradient_clipping = args.training_parameters.gradient_clipping

    eval_during_training = args.training_parameters.eval_during_training
    eval_interval = args.training_parameters.eval_interval
    eval_steps = args.datasets[0].class_args.get("eval_steps")
    log_interval = args.logging_args.log_interval
    save_interval = args.save_args.save_interval
    track_model_statistics = args.logging_args.track_model_statistics

    val_weighted_split_paths = args.datasets[0].class_args.get("val_weighted_split_paths")
    group_names = [None]
    if val_weighted_split_paths is not None:
        group_names = list(val_weighted_split_paths.keys())

    model_container.train()

    global_step = starting_iteration
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    global_batch_size = args.training_parameters.global_batch_size

    sequence_length = args.datasets[0].class_args.get("sequence_length")
    tokens_per_batch = global_batch_size * sequence_length
    global_step_in_tokens = global_step * tokens_per_batch

    eval_kwargs = dict(
        model_container=model_container,
        experiments_tracker=experiments_tracker,
        eval_steps=eval_steps,
        group_names=group_names,
        torch_compile=args.distributed_args.torch_compile,
    )

    if eval_during_training:
        evaluate(
            val_dataloaders=val_dataloaders,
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

    cuda_graphs = args.distributed_args.cuda_graphs
    model = model_container[0]

    # the model and the constants are bound, the micro batch and the loss multiplier are the (tensor) inputs
    forward_backward_function = partial(
        forward_backward,
        model=model,
        aux_loss_multiplier=1 / (gradient_accumulation_steps * ProcessGroupManager.get_data_parallel_world_size()),
        torch_compile=args.distributed_args.torch_compile,
    )

    # a CUDA graph replays the same work for every micro batch, so the gradients are reduced after every micro batch
    sync_every_gradient_accumulation_step = args.distributed_args.sync_every_gradient_accumulation_step or cuda_graphs

    if cuda_graphs:
        assert not any(
            isinstance(module, MoE) for module in model.modules()
        ), "MoEs can't be captured in a CUDA graph, they synchronize with the CPU"

        log_rank_0(logging.INFO, "using CUDA graphs")
        forward_backward_function = wrap_with_cuda_graph(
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
            cuda_graphs=cuda_graphs,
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
            flops_per_second = num_flops_per_token * tokens_per_second

            throughput_tracker = MetricsTrackingDict(
                {
                    "tps": tokens_per_second,
                    "tflops": flops_per_second / 1e12,
                    "billion_tokens_per_day": tokens_per_batch * 86400 / step_time / 1e9,
                    "step_time (sec)": step_time,
                    "data_loading (sec)": data_loading_time / steps_since_start_time,
                    "data_loading (%)": 100 * data_loading_time / time_elapsed,
                }
            )

            if peak_flops is not None:
                throughput_tracker["mfu (%)"] = 100 * flops_per_second / peak_flops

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
                # the dataloader is resumed from the consumed samples in the metadata
                train_dataloader=None,
                experiments_tracker=experiments_tracker,
                iteration=global_step,
                metadata={
                    "consumed_samples": global_step * global_batch_size,
                    "cumulative_cost_usd": cumulative_cost_usd,
                },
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
            global_step=global_step,
            global_step_in_tokens=global_step_in_tokens,
            context="test",
            **eval_kwargs,
        )

    ensure_last_checkpoint_is_saved()
    torch_profiler.__exit__(None, None, None)
    cuda_graph_teardown()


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
    num_flops_per_token = model_container[0].get_num_flops_per_token(
        args.datasets[0].class_args.get("sequence_length")
    )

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

    starting_iteration = 0
    metadata = {}
    experiments_tracker_state_dict = None

    if args.load_args is not None:
        starting_iteration, metadata, experiments_tracker_state_dict = load_checkpoint_for_training(
            args,
            model_container=model_container,
            optimizer_container=optimizer_container,
            lr_scheduler_container=lr_scheduler_container,
            # the dataloader is resumed from the consumed samples in the metadata
            train_dataloader=None,
        )

        if not args.load_args.load_dataloader_state:
            metadata["consumed_samples"] = 0

    # the MLP doesn't need a tokenizer, it is only used for FIM
    train_dataloader, val_dataloaders, test_dataloaders = get_pretraining_dataloaders(
        args, tokenizer=None, consumed_samples=metadata.get("consumed_samples", 0)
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
            num_flops_per_token=num_flops_per_token,
            starting_iteration=starting_iteration,
            starting_cumulative_cost_usd=metadata.get("cumulative_cost_usd", 0),
        )

    experiments_tracker.finish()
    ProcessGroupManager.destroy_process_groups()


if __name__ == "__main__":
    main()
