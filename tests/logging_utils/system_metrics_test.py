import pytest
import torch

from trainstation.logging_utils import DeviceMemoryMonitor, get_peak_flops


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
