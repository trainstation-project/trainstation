import re

import pytest
import torch

from trainstation import train_utils
from trainstation.constants import GRAD_NORM, LEARNING_RATE, MEMORY, PARAM_NORM, THROUGHPUT, TRAIN
from trainstation.logging_utils import DeviceMemoryMonitor, MetricsTrackingDict, get_peak_flops


@pytest.mark.parametrize(
    "device_name,peak_flops",
    [
        ("NVIDIA B300 SXM6 AC", 2.25e15),
        ("NVIDIA B200", 2.25e15),
        # GB300 contains B300, it is checked first
        ("NVIDIA GB300", 2.5e15),
        ("NVIDIA H100 80GB HBM3", 989e12),
        ("NVIDIA H100 PCIe", 756e12),
        ("NVIDIA A100-SXM4-80GB", 312e12),
        ("AMD Instinct MI300X", 1300e12),
        ("cpu", None),
    ],
)
def test_peak_flops(device_name: str, peak_flops: float | None) -> None:
    assert get_peak_flops(device_name) == peak_flops


def test_device_memory_monitor_without_accelerator() -> None:
    if torch.cuda.is_available():
        pytest.skip("the memory is only not tracked without an accelerator")

    monitor = DeviceMemoryMonitor()

    assert monitor.get_peak_stats() is None
    monitor.reset_peak_stats()


class _Tracker:
    def __init__(self) -> None:
        self.tracked = {}

    def track(self, values: dict, step: int) -> None:
        self.tracked = values


def test_track_metrics_prints_the_headline_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = []
    monkeypatch.setattr(train_utils, "log_metrics", lambda level, message: messages.append(message))

    experiments_tracker = _Tracker()
    throughput = {
        "tps": 57591.4,
        "tflops": 1113.56,
        "mfu (%)": 49.49,
        "billion_tokens_per_day": 159.2,
        "step_time (sec)": 2.2758,
        "data_loading (sec)": 0.01,
        "data_loading (%)": 0.44,
    }
    memory = {
        "max_active(GiB)": 180.0,
        "max_active(%)": 67.2,
        "max_reserved(GiB)": 195.05,
        "max_reserved(%)": 72.87,
        "num_alloc_retries": 0,
        "num_ooms": 0,
    }

    train_utils.track_metrics(
        global_step=10,
        global_step_in_tokens=1000,
        experiments_tracker=experiments_tracker,
        metrics_trackers=[
            (MetricsTrackingDict({"loss": 7.5, LEARNING_RATE: 3e-4}), TRAIN),
            (MetricsTrackingDict({"norm": 1.0}), PARAM_NORM),
            (MetricsTrackingDict({"norm": 2.0}), GRAD_NORM),
            (MetricsTrackingDict(throughput), THROUGHPUT),
            (MetricsTrackingDict(memory), MEMORY),
        ],
    )

    # everything is tracked
    assert experiments_tracker.tracked["throughput/data_loading (%)"] == 0.44
    assert experiments_tracker.tracked["memory/num_ooms"] == 0

    # only the headline metrics are printed
    message = re.sub(r"\x1b\[[0-9;]*m", "", messages[0])
    assert "train-loss = 7.5000" in message
    assert "memory = 195.05GiB (72.87%)" in message
    assert "tps = 57,591" in message
    assert "tflops = 1,113.56" in message
    assert "mfu (%) = 49.49" in message
    assert "step_time (sec) = 2.2758" in message
    assert "billion_tokens_per_day" not in message and "max_active" not in message
