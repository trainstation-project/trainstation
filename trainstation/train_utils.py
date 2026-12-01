import logging

import torch

from trainstation.constants import GRAD_NORM, LEARNING_RATE, PARAM_NORM, STEP, TOKENS
from trainstation.logging_utils import ExperimentsTracker, MetricsTrackingDict, log_metrics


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

    message = f"{STEP} = {global_step:,}, {TOKENS} = {global_step_in_tokens:,}"
    combined_values = {}

    for metrics_tracker, context in metrics_trackers:
        for key in metrics_tracker:
            if context in [PARAM_NORM, GRAD_NORM] or key == TOKENS:
                continue

            value = metrics_tracker[key]
            if not isinstance(value, torch.Tensor) or value.dim() == 0:
                if key == LEARNING_RATE:
                    message += f", {key} = {value:.4e}"
                else:
                    message += f", {context}-{key} = {value:.4f}"

        combined_values.update({f"{context}/{key}": value for key, value in metrics_tracker.get_dict().items()})

    experiments_tracker.track(combined_values, step=global_step)
    log_metrics(logging.INFO, message)
