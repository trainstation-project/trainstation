import logging
import time

import torch
from torch.distributed.tensor import DTensor

from trainstation.accelerator import Accelerator
from trainstation.arguments import TrainingArgs, get_args
from trainstation.constants import GRAD_NORM, LEARNING_RATE, PARAM_NORM, THROUGHPUT, TOKENS, TRAIN
from trainstation.containers import ModelContainer
from trainstation.data import ResumableDataLoader, get_next_batch, get_pretraining_dataloaders
from trainstation.distributed import wrap_model_container_for_distributed_training
from trainstation.logging_utils import (
    ExperimentsTracker,
    MetricsTrackingDict,
    TorchProfiler,
    get_statistics_from_tensors,
    log_rank_0,
)
from trainstation.models import get_model_container
from trainstation.optimization import (
    LRSchedulerContainer,
    OptimizerContainer,
    get_learning_rate,
    get_optimizer_container,
    get_scheduler_container,
)
from trainstation.parallel import ProcessGroupManager
from trainstation.train_utils import track_metrics


def _to_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.full_tensor() if isinstance(x, DTensor) else x


def train_step(
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer,
    lr_scheduler_container: LRSchedulerContainer,
    train_dataloader: ResumableDataLoader,
    gradient_clipping: float | None,
    sync_every_gradient_accumulation_step: bool,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    sequence_length: int,
    track_model_statistics: bool,
) -> tuple[MetricsTrackingDict, MetricsTrackingDict, MetricsTrackingDict]:
    assert len(model_container) == 1
    model = model_container[0]

    # FSDP-2 wrapped models can skip the gradient reduction on all but the last gradient accumulation step
    is_fsdp = hasattr(model, "set_requires_gradient_sync")
    if is_fsdp and not sync_every_gradient_accumulation_step:
        model.set_requires_gradient_sync(False)

    train_metrics_tracker = MetricsTrackingDict({})
    param_norm_tracker = MetricsTrackingDict({})
    grad_norm_tracker = MetricsTrackingDict({})

    optimizer_container.zero_grad()

    lm_loss_multiplier = 1 / (micro_batch_size * sequence_length)

    for step in range(gradient_accumulation_steps):
        if is_fsdp and step == gradient_accumulation_steps - 1:
            model.set_requires_gradient_sync(True)

        loss_micro_step_dict = model(get_next_batch(train_dataloader), lm_loss_multiplier=lm_loss_multiplier)

        loss_micro_step: torch.Tensor = loss_micro_step_dict["loss"] / gradient_accumulation_steps
        loss_micro_step.backward()

        with torch.inference_mode():
            train_metrics_tracker = train_metrics_tracker + {
                key: value.detach() for key, value in loss_micro_step_dict.items()
            }

    if track_model_statistics:
        param_norm_tracker = param_norm_tracker + get_statistics_from_tensors(
            tensors=model.named_parameters(), prefix="param"
        )

        grad_norm_tracker = grad_norm_tracker + get_statistics_from_tensors(
            tensors=((name, tensor.grad) for name, tensor in model.named_parameters()), prefix="grad"
        )

    grad_norm = (
        None if gradient_clipping is None else torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
    )

    optimizer_container.step()
    lr_scheduler_container.step()

    with torch.inference_mode():
        train_metrics_tracker = train_metrics_tracker / gradient_accumulation_steps

        train_metrics_tracker["grad_norm"] = (
            torch.zeros((), device=Accelerator.get_current_device(), dtype=torch.float32)
            if grad_norm is None
            else grad_norm
        )

        for key in train_metrics_tracker:
            train_metrics_tracker[key] = _to_tensor(train_metrics_tracker[key])

        train_metrics_tracker = train_metrics_tracker.all_reduce()

    return train_metrics_tracker, param_norm_tracker, grad_norm_tracker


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

    message = f"step = {global_step:,}, tokens = {global_step_in_tokens:,}"
    if group_name is not None:
        message += f", group_name = {group_name}"

    for key in metrics_tracker:
        if key == "tokens":
            continue

        message += f", {context}-{key} = {metrics_tracker[key]:.4f}"

    log_rank_0(logging.INFO, message)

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
    micro_batch_size: int,
    sequence_length: int,
    context: str,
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
        micro_batch_size (int): micro batch size
        sequence_length (int): sequence length
        context (str): context
    """

    model_container.eval()

    assert len(model_container) == 1
    model = model_container[0]

    assert eval_steps is not None
    lm_loss_multiplier = 1 / (eval_steps * micro_batch_size * sequence_length)

    for group_name, val_dataloader in zip(group_names, val_dataloaders):
        if val_dataloader is None:
            continue

        metrics_tracker = MetricsTrackingDict({})
        for _ in range(eval_steps):
            metrics_tracker = metrics_tracker + model(
                get_next_batch(val_dataloader), lm_loss_multiplier=lm_loss_multiplier
            )

        for key in metrics_tracker:
            metrics_tracker[key] = _to_tensor(metrics_tracker[key])

        metrics_tracker = metrics_tracker.all_reduce()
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
    starting_iteration: int = 0,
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
        starting_iteration (int): starting iteration
    """

    num_training_steps = args.training_parameters.num_training_steps
    gradient_clipping = args.training_parameters.gradient_clipping

    eval_during_training = args.training_parameters.eval_during_training
    eval_interval = args.training_parameters.eval_interval
    eval_steps = args.datasets[0].class_args.get("eval_steps")
    log_interval = args.logging_args.log_interval
    track_model_statistics = args.logging_args.track_model_statistics

    val_weighted_split_paths = args.datasets[0].class_args.get("val_weighted_split_paths")
    group_names = [None]
    if val_weighted_split_paths is not None:
        group_names = list(val_weighted_split_paths.keys())

    model_container.train()

    global_step = starting_iteration
    micro_batch_size = args.training_parameters.micro_batch_size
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
        micro_batch_size=micro_batch_size,
        sequence_length=sequence_length,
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

    cost_per_accelerator_per_second = (
        None
        if args.logging_args.cost_per_accelerator_per_hour is None
        else args.logging_args.cost_per_accelerator_per_hour / 3600
    )
    cumulative_cost_usd = 0

    start_time = time.perf_counter()
    steps_since_start_time = 0

    train_metrics_tracker = MetricsTrackingDict({})
    param_norm_tracker = MetricsTrackingDict({})
    grad_norm_tracker = MetricsTrackingDict({})

    while global_step < num_training_steps:
        global_step += 1
        steps_since_start_time += 1
        global_step_in_tokens += tokens_per_batch

        _train_metrics_tracker, _param_norm_tracker, _grad_norm_tracker = train_step(
            model_container=model_container,
            optimizer_container=optimizer_container,
            lr_scheduler_container=lr_scheduler_container,
            train_dataloader=train_dataloader,
            gradient_clipping=gradient_clipping,
            sync_every_gradient_accumulation_step=args.distributed_args.sync_every_gradient_accumulation_step,
            micro_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            sequence_length=sequence_length,
            track_model_statistics=track_model_statistics,
        )

        train_metrics_tracker = train_metrics_tracker + _train_metrics_tracker
        param_norm_tracker = param_norm_tracker + _param_norm_tracker
        grad_norm_tracker = grad_norm_tracker + _grad_norm_tracker

        torch_profiler.step()

        if global_step % log_interval == 0:
            time_elapsed = time.perf_counter() - start_time
            step_time = time_elapsed / steps_since_start_time

            train_metrics_tracker = train_metrics_tracker / log_interval
            param_norm_tracker = param_norm_tracker / log_interval
            grad_norm_tracker = grad_norm_tracker / log_interval

            train_metrics_tracker[LEARNING_RATE] = get_learning_rate(lr_scheduler_container)
            train_metrics_tracker[TOKENS] = global_step_in_tokens

            throughput_tracker = MetricsTrackingDict(
                {
                    "billion_tokens_per_day": tokens_per_batch * 86400 / step_time / 1e9,
                    "step_time (sec)": step_time,
                }
            )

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
                ],
            )

            start_time = time.perf_counter()
            steps_since_start_time = 0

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

    if eval_during_training:
        evaluate(
            val_dataloaders=test_dataloaders,
            global_step=global_step,
            global_step_in_tokens=global_step_in_tokens,
            context="test",
            **eval_kwargs,
        )

    torch_profiler.__exit__(None, None, None)


def main() -> None:
    """main program"""

    args: TrainingArgs = get_args(TrainingArgs)

    assert args.load_args is None, "checkpointing is not supported yet"
    assert args.mixed_precision_args.dtype == "fp32", "mixed precision is not supported yet"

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

    # the MLP doesn't need a tokenizer, it is only used for FIM
    train_dataloader, val_dataloaders, test_dataloaders = get_pretraining_dataloaders(
        args, tokenizer=None, consumed_samples=0
    )

    experiments_tracker = ExperimentsTracker(wandb_args=args.logging_args.wandb_args, checkpoint_metadata=None)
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

    train(
        args,
        model_container=model_container,
        optimizer_container=optimizer_container,
        lr_scheduler_container=lr_scheduler_container,
        train_dataloader=train_dataloader,
        val_dataloaders=val_dataloaders,
        test_dataloaders=test_dataloaders,
        experiments_tracker=experiments_tracker,
    )

    experiments_tracker.finish()
    ProcessGroupManager.destroy_process_groups()


if __name__ == "__main__":
    main()
