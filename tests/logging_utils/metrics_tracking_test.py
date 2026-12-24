import torch

from trainstation.logging_utils import MetricsTrackingDict
from trainstation.parallel import ProcessGroupManager


def test_metrics_tracking_dict() -> None:
    tracker = MetricsTrackingDict({}) + {"loss": 2.0} + MetricsTrackingDict({"loss": 4.0, "grad_norm": 1.0})
    assert tracker.get_dict() == {"loss": 6.0, "grad_norm": 1.0}

    tracker = tracker / 2
    assert tracker.get_dict() == {"loss": 3.0, "grad_norm": 0.5}


def test_metrics_tracking_dict_all_reduce_is_a_no_op_without_data_parallel() -> None:
    tracker = MetricsTrackingDict({"loss": torch.tensor(2.0)})

    with ProcessGroupManager.set_dummy_data_parallel_world_size(1):
        assert tracker.all_reduce(average=True) is tracker

    assert tracker["loss"] == 2
