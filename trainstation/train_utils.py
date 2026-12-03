import logging

import torch
from torch.distributed.tensor import DTensor

from trainstation.constants import GRAD_NORM, LEARNING_RATE, MEMORY, PARAM_NORM, STEP, THROUGHPUT, TOKENS
from trainstation.containers import ModelContainer
from trainstation.logging_utils import ExperimentsTracker, MetricsTrackingDict, get_color, log_metrics
from trainstation.parallel import ProcessGroupManager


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
    total_norm = torch.nn.utils.get_total_norm([param.grad for param in parameters], foreach=True)

    # the gradients are DTensors so this reduces the norm across the data parallel ranks
    if isinstance(total_norm, DTensor):
        total_norm = total_norm.full_tensor()

    if ProcessGroupManager.get_pipeline_parallel_world_size() > 1:
        total_norm = total_norm**2
        torch.distributed.all_reduce(total_norm, group=ProcessGroupManager.get_pipeline_parallel_group())
        total_norm = total_norm.sqrt()

    # the norm is identical on every rank, so every rank fails together (a NaN loss gives NaN gradients too)
    torch._assert_async(torch.isfinite(total_norm), "the gradient norm is not finite (NaN or inf)")

    if max_norm is not None:
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=True)

    return total_norm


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

    # same colors as torchtitan
    color = get_color()
    key_colors = {
        LEARNING_RATE: color.magenta,
        "loss": color.green,
        "grad_norm": color.orange,
        "tps": color.blue,
        "tflops": color.cyan,
        "mfu (%)": color.magenta,
        "cost (USD)": color.turquoise,
    }

    # every metric is tracked, but only these throughput metrics are printed (like torchtitan)
    throughput_formats = {
        "tps": "{:,.0f}",
        "tflops": "{:,.2f}",
        "mfu (%)": "{:.2f}",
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
                if context in [PARAM_NORM, GRAD_NORM] or key == TOKENS:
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
