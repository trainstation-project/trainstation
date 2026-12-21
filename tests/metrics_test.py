import torch

from trainstation.logging_utils import MetricsTrackingDict
from trainstation.metrics import get_moe_load_metrics


def test_moe_load_metrics() -> None:
    metrics = MetricsTrackingDict(
        {
            "moe_expert_frequency/3": torch.tensor([2.0, 4.0, 6.0, 0.0]),
            "moe_expert_frequency/5": torch.tensor([3.0, 3.0, 3.0, 3.0]),
            "moe_z_loss": torch.tensor(0.5),
        }
    )

    load_metrics = {key: value.item() for key, value in get_moe_load_metrics(metrics).get_dict().items()}

    # every layer separately: the mean load of layer 3 is 3, its busiest expert has twice that and one expert has no
    # tokens
    assert load_metrics == {
        "moe_max_load/3": 2.0,
        "moe_min_load/3": 0.0,
        "moe_max_load/5": 1.0,
        "moe_min_load/5": 1.0,
    }


def test_moe_load_metrics_without_moe() -> None:
    metrics = MetricsTrackingDict({"moe_z_loss": torch.tensor(0.5)})
    assert get_moe_load_metrics(metrics).get_dict() == {}
