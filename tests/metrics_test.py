import math

import pytest
import torch

from trainstation.logging_utils import MetricsTrackingDict
from trainstation.metrics import get_moe_load_metrics, split_expert_frequencies


def test_moe_load_metrics() -> None:
    metrics = MetricsTrackingDict(
        {
            "moe_expert_frequency/layer-3": torch.tensor([2.0, 4.0, 6.0, 0.0]),
            "moe_expert_frequency/layer-5": torch.tensor([3.0, 3.0, 3.0, 3.0]),
            "moe_z_loss": torch.tensor(0.5),
        }
    )

    load_metrics = {key: value.item() for key, value in get_moe_load_metrics(metrics).get_dict().items()}

    # the load of every layer
    assert sorted(load_metrics) == [
        "moe_max_load/layer-3",
        "moe_max_load/layer-5",
        "moe_min_load/layer-3",
        "moe_min_load/layer-5",
        "moe_routing_entropy/layer-3",
        "moe_routing_entropy/layer-5",
    ]

    # the mean load of layer 3 is 3, its busiest expert has twice that and one expert has no tokens
    assert load_metrics["moe_max_load/layer-3"] == 2.0
    assert load_metrics["moe_min_load/layer-3"] == 0.0
    assert load_metrics["moe_max_load/layer-5"] == 1.0
    assert load_metrics["moe_min_load/layer-5"] == 1.0

    # the shares of layer 3 are 1/6, 1/3 and 1/2 (an expert without tokens adds nothing), layer 5 is balanced
    shares = [1 / 6, 1 / 3, 1 / 2]
    entropy = -sum(share * math.log(share) for share in shares) / math.log(4)
    assert load_metrics["moe_routing_entropy/layer-3"] == pytest.approx(entropy, rel=1e-6)
    assert load_metrics["moe_routing_entropy/layer-5"] == pytest.approx(1.0, rel=1e-6)


def test_moe_load_metrics_without_moe() -> None:
    metrics = MetricsTrackingDict({"moe_z_loss": torch.tensor(0.5)})
    assert get_moe_load_metrics(metrics).get_dict() == {}


def test_expert_frequencies_are_split_per_expert() -> None:
    metrics = MetricsTrackingDict(
        {"moe_expert_frequency/layer-3": torch.tensor([2.0, 4.0, 0.0]), "moe_z_loss": torch.tensor(0.5)}
    )

    split = {key: value.item() for key, value in split_expert_frequencies(metrics).get_dict().items()}

    # a scalar per expert instead of the vector, the other metrics are kept
    assert split == {
        "moe_expert_frequency/layer-3/expert-0": 2.0,
        "moe_expert_frequency/layer-3/expert-1": 4.0,
        "moe_expert_frequency/layer-3/expert-2": 0.0,
        "moe_z_loss": 0.5,
    }
