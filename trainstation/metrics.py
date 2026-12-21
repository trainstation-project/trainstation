import torch

from trainstation.constants import MOE_EXPERT_FREQUENCY, MOE_MAX_LOAD, MOE_MIN_LOAD, MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS
from trainstation.logging_utils import MetricsTrackingDict


class ExtraMetrics(MetricsTrackingDict):
    def is_aux_loss_zero(self) -> bool:
        for key in self:
            is_loss = any(key.startswith(prefix) for prefix in [MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS])
            if is_loss and self[key] is not None:
                return False

        return True

    def aggregate_loss(self) -> torch.Tensor:
        loss_aggregate = 0

        for key in self:
            is_loss = self._is_loss(key)
            assert is_loss or key.startswith(MOE_EXPERT_FREQUENCY)

            if is_loss:
                loss, coeff = self[key]
                loss_aggregate = loss_aggregate + loss * coeff

        return loss_aggregate

    def get_metrics_for_logging(self) -> dict:
        # drops the coeff used for backprop so per-layer and total values logged here stay unweighted
        metrics = {}
        totals = {}

        for key in self:
            value = self[key]

            is_loss = self._is_loss(key)
            assert is_loss or key.startswith(MOE_EXPERT_FREQUENCY)

            if is_loss:
                loss, _ = value
                metrics[key] = loss

                prefix = MOE_ROUTER_AUX_LOSS if key.startswith(MOE_ROUTER_AUX_LOSS) else MOE_Z_LOSS
                totals[prefix] = totals.get(prefix, 0) + loss
            else:
                metrics[key] = value

        metrics.update(totals)

        return metrics

    def _is_loss(self, key: str) -> bool:
        for prefix in [MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS]:
            if key.startswith(prefix):
                return True

        return False


def get_moe_load_metrics(metrics: MetricsTrackingDict) -> MetricsTrackingDict:
    """the load of the most and the least used expert of every MoE layer relative to the mean load (1 is balanced, a
    min_load of 0 is an expert without tokens) from its expert frequency

    Args:
        metrics (MetricsTrackingDict): metrics with the expert frequency of every layer (moe_expert_frequency/<layer>)

    Returns:
        MetricsTrackingDict: moe_max_load/<layer> and moe_min_load/<layer> of every layer
    """

    load_metrics = MetricsTrackingDict({})

    for key in metrics:
        if not key.startswith(f"{MOE_EXPERT_FREQUENCY}/"):
            continue

        layer_idx = key.removeprefix(f"{MOE_EXPERT_FREQUENCY}/")
        frequency = metrics[key].float()
        mean = frequency.mean()

        load_metrics[f"{MOE_MAX_LOAD}/{layer_idx}"] = frequency.max() / mean
        load_metrics[f"{MOE_MIN_LOAD}/{layer_idx}"] = frequency.min() / mean

    return load_metrics


_EXTRA_METRICS = ExtraMetrics({})


def reset_extra_metrics() -> None:
    global _EXTRA_METRICS
    _EXTRA_METRICS = ExtraMetrics({})


def get_extra_metrics() -> ExtraMetrics:
    return _EXTRA_METRICS


def set_extra_metrics(metrics: ExtraMetrics) -> None:
    global _EXTRA_METRICS
    _EXTRA_METRICS = metrics
