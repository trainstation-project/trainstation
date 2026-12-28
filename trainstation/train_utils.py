import logging
from collections import defaultdict

import torch

from trainstation.accelerator import Accelerator
from trainstation.activation_checkpointing import get_num_recomputed_flops
from trainstation.arguments import TrainingArgs
from trainstation.config_utils import BuildableArgs
from trainstation.constants import (
    EXTRA_METRICS,
    GRAD_NORM,
    HARDWARE_FLOPS,
    LEARNING_RATE,
    MEMORY,
    MODEL_FLOPS,
    MOE_ROUTER_AUX_LOSS,
    MOE_Z_LOSS,
    PARAM_NORM,
    STEP,
    THROUGHPUT,
    TOKENS,
)
from trainstation.containers import ModelContainer
from trainstation.logging_utils import ExperimentsTracker, MetricsTrackingDict, get_color, log_metrics, log_rank_0
from trainstation.optimization.optimizer import get_num_optimizer_flops
from trainstation.parallel import ProcessGroupManager
from trainstation.utils import get_gradient_norm


def clip_grad_norm_(model_container: ModelContainer, max_norm: float | None) -> torch.Tensor:
    """computes the global (all models and pipeline stages) gradient norm and clips the gradients with it

    every model in the container is a pipeline stage (or a chunk of one), so they need a single norm (and clipping
    coefficient), clipping each of them with its own norm would change the direction of the update

    Args:
        model_container (ModelContainer): model container
        max_norm (float | None): max gradient norm, the gradients are not clipped if None

    Raises:
        RuntimeError: if the gradient norm is not finite, so a NaN / inf step is never applied to the parameters

    Returns:
        torch.Tensor: global gradient norm, the same on every rank
    """

    parameters = [param for model in model_container for param in model.parameters() if param.grad is not None]
    total_norm = get_gradient_norm([param.grad for param in parameters])

    if ProcessGroupManager.get_pipeline_parallel_world_size() > 1:
        total_norm = total_norm**2
        torch.distributed.all_reduce(total_norm, group=ProcessGroupManager.get_pipeline_parallel_group())
        total_norm = total_norm.sqrt()

    # the norm is identical on every rank, so every rank fails together (a NaN loss gives NaN gradients too)
    torch._assert_async(torch.isfinite(total_norm), "the gradient norm is not finite (NaN or inf)")

    if max_norm is not None:
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=True)

    return total_norm


def get_num_flops_per_step(
    args: TrainingArgs, model_config: BuildableArgs, model_container: ModelContainer
) -> tuple[int, int, int]:
    """model FLOPs (MFU) and hardware FLOPs (HFU) of a training step on the global batch: the model FLOPs count the
    backward as twice the forward, the hardware FLOPs are the computed ones, the backward's (flash attention's is
    5 / 2 of its forward), the forward recomputed by activation checkpointing and the optimizers' (Muon's Newton-Schulz
    iterations)

    Args:
        args (TrainingArgs): training args
        model_config (BuildableArgs): config of the model
        model_container (ModelContainer): this rank's pipeline stages, the optimizers' FLOPs are counted from the
            parameters every optimizer of `args.optimizer_args` claims

    Returns:
        tuple[int, int, int]: model FLOPs, hardware FLOPs (the optimizers' included) and the optimizers' FLOPs
    """

    sequence_length = args.dataset.sequence_length
    num_forward_flops = model_config.get_num_flops(sequence_length, backward=False)
    num_backward_flops = model_config.get_num_flops(sequence_length, backward=True)
    log_rank_0(logging.INFO, f"forward FLOPs per sequence = {num_forward_flops:,.0f}")
    log_rank_0(logging.INFO, f"backward FLOPs per sequence = {num_backward_flops:,.0f}")

    num_hardware_flops = num_forward_flops + num_backward_flops
    if args.distributed_args.activation_checkpointing_method is not None:
        num_recomputed_flops = get_num_recomputed_flops(
            model_config,
            args.distributed_args.activation_checkpointing_method,
            sequence_length,
            **args.distributed_args.activation_checkpointing_args,
        )

        if num_recomputed_flops is None:
            log_rank_0(
                logging.WARN, "the recomputation of selective activation checkpointing isn't counted in the HFU"
            )
        else:
            log_rank_0(logging.INFO, f"recomputed FLOPs per sequence = {num_recomputed_flops:,.0f}")
            num_hardware_flops += num_recomputed_flops

    # once a step over every rank, the optimizers of a pipeline rank only have the parameters of its stages
    num_optimizer_flops = get_num_optimizer_flops(args.optimizer_args, model_container)
    if ProcessGroupManager.get_pipeline_parallel_world_size() > 1:
        num_optimizer_flops = torch.tensor(
            num_optimizer_flops, dtype=torch.int64, device=Accelerator.get_current_device()
        )
        torch.distributed.all_reduce(num_optimizer_flops, group=ProcessGroupManager.get_pipeline_parallel_group())
        num_optimizer_flops = num_optimizer_flops.item()

    log_rank_0(logging.INFO, f"optimizer FLOPs per step = {num_optimizer_flops:,.0f}")

    # FLOPs are counts, the FLOPs of the modules can be fractional (flash attention's backward is 5 / 2 of its forward)
    global_batch_size = args.training_parameters.global_batch_size
    return (
        round(3 * num_forward_flops * global_batch_size),
        round(num_hardware_flops * global_batch_size) + num_optimizer_flops,
        num_optimizer_flops,
    )


def normalize_per_accelerator_per_second(value: float, step_time: float, num_accelerators: int) -> float:
    """a quantity of a training step (like its tokens or FLOPs) per second and per accelerator

    Args:
        value (float): quantity of a training step on the global batch
        step_time (float): time of a training step in seconds
        num_accelerators (int): number of accelerators

    Returns:
        float: the quantity per second and per accelerator
    """

    return value / step_time / num_accelerators


def move_metrics_to_cpu(metrics_trackers: list[tuple[MetricsTrackingDict, str]]) -> None:
    """moves the tensor values of the metrics (in place) to the CPU with a single device to host copy per device (one
    synchronization, instead of one per value when every value is read on its own), a scalar becomes a Python number
    and the other tensors are CPU tensors

    Args:
        metrics_trackers (list[tuple[MetricsTrackingDict, str]]): list of (metrics tracker, context) pairs
    """

    entries_by_device = defaultdict(list)
    for metrics_tracker, _ in metrics_trackers:
        for key in list(metrics_tracker):
            value = metrics_tracker[key]
            if isinstance(value, torch.Tensor):
                entries_by_device[value.device].append((metrics_tracker, key, value))

    for entries in entries_by_device.values():
        # float64 holds the values of every dtype exactly (the counts of the experts and the bf16 and fp32 metrics)
        flat = torch.cat([value.detach().reshape(-1).double() for _, _, value in entries]).cpu()

        offset = 0
        for metrics_tracker, key, value in entries:
            cpu_value = flat[offset : offset + value.numel()].view(value.shape).to(value.dtype)
            metrics_tracker[key] = cpu_value.item() if value.dim() == 0 else cpu_value
            offset += value.numel()


def track_metrics(
    global_step: int,
    global_step_in_tokens: int,
    experiments_tracker: ExperimentsTracker,
    metrics_trackers: list[tuple[MetricsTrackingDict, str]],
) -> None:
    """tracks metrics like training loss, learning rate etc

    Args:
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        experiments_tracker (ExperimentsTracker): metrics tracker
        metrics_trackers (list[tuple[MetricsTrackingDict, str]]): list of (metrics tracker, context) pairs
    """

    # every value is read (printed and tracked) on the CPU, after a single synchronization
    move_metrics_to_cpu(metrics_trackers)

    # same colors as torchtitan
    color = get_color()
    key_colors = {
        LEARNING_RATE: color.magenta,
        "loss": color.green,
        "lm_loss": color.green,
        "grad_norm": color.orange,
        "tps": color.blue,
        "model_tflops": color.cyan,
        "hardware_tflops": color.cyan,
        "mfu (%)": color.magenta,
        "hfu (%)": color.magenta,
        "cost (USD)": color.turquoise,
    }

    # every metric is tracked, but only these throughput metrics are printed (like torchtitan)
    throughput_formats = {
        "tps": "{:,.0f}",
        "model_tflops": "{:,.2f}",
        "hardware_tflops": "{:,.2f}",
        "mfu (%)": "{:.2f}",
        "hfu (%)": "{:.2f}",
        "step_time (sec)": "{:.4f}",
        "cost (USD)": "{:.4f}",
    }

    message = f"{color.red}{STEP} = {global_step:,}, {color.yellow}{TOKENS} = {global_step_in_tokens:,}"
    combined_values = {}

    for metrics_tracker, context in metrics_trackers:
        if context == MEMORY:
            # the peak memory reserved by the allocator, the other memory metrics are only tracked
            if "max_reserved(GiB)" in metrics_tracker:
                message += (
                    f", {color.turquoise}{MEMORY} = {metrics_tracker['max_reserved(GiB)']:.2f}GiB "
                    f"({metrics_tracker['max_reserved(%)']:.2f}%)"
                )
        else:
            for key in metrics_tracker:
                # the statistics of every parameter are only tracked, the tokens are printed with the step
                if context in [PARAM_NORM, GRAD_NORM] or key == TOKENS:
                    continue

                # the FLOPs of the training so far, after the tokens
                if key in [MODEL_FLOPS, HARDWARE_FLOPS]:
                    message += f", {color.yellow}{key} = {metrics_tracker[key]:.2e}"
                    continue

                # the MoE losses summed across the layers are printed, the metrics of every layer are only tracked
                if context == EXTRA_METRICS and key not in [MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS]:
                    continue

                if context == THROUGHPUT and key not in throughput_formats:
                    continue

                value = metrics_tracker[key]
                if not isinstance(value, torch.Tensor) or value.dim() == 0:
                    message += f", {key_colors.get(key, color.reset)}"
                    if key == LEARNING_RATE:
                        message += f"{key} = {value:.4e}"
                    elif context == THROUGHPUT:
                        message += f"{key} = {throughput_formats[key].format(value)}"
                    else:
                        message += f"{context}-{key} = {value:.4f}"

        combined_values.update({f"{context}/{key}": value for key, value in metrics_tracker.get_dict().items()})

    experiments_tracker.track(combined_values, step=global_step)
    log_metrics(logging.INFO, message + color.reset)
