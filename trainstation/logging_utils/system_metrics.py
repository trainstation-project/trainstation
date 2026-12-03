from __future__ import annotations

import logging

import torch

from trainstation.accelerator import Accelerator
from trainstation.logging_utils.logger import log_rank_0


_GIB = 1024**3


def get_peak_flops(device_name: str) -> float | None:
    """dense BF16 peak FLOPS of an accelerator (torchtitan's table), None for an unknown accelerator

    Args:
        device_name (str): name of the accelerator (e.g. "NVIDIA B300 SXM6 AC")

    Returns:
        float | None: peak FLOPS
    """

    if "A100" in device_name:
        # https://www.nvidia.com/en-us/data-center/a100/
        return 312e12
    elif "A6000" in device_name:
        # 309.7 TFLOPS is with sparsity, dense is half
        return 154.85e12
    elif "H100" in device_name:
        # https://www.nvidia.com/en-us/data-center/h100/, half of the sparse numbers
        if "NVL" in device_name:
            return 835e12
        elif "PCIe" in device_name:
            return 756e12
        else:
            return 989e12
    elif "H200" in device_name:
        # https://www.nvidia.com/en-us/data-center/h200/
        return 989e12
    elif "H20" in device_name:
        return 148e12
    elif "GB200" in device_name or "GB300" in device_name:
        # https://www.nvidia.com/en-us/data-center/dgx-gb200, half of 5,000 TFLOPS with sparsity
        return 2.5e15
    elif "B300" in device_name or "B200" in device_name:
        # https://resources.nvidia.com/en-us-blackwell-architecture, checked after GB300 which contains B300
        return 2.25e15
    elif "MI355X" in device_name:
        return 2500e12
    elif "MI300X" in device_name or "MI325X" in device_name:
        return 1300e12
    elif "MI250X" in device_name:
        # per GCD
        return 191.5e12
    elif "l40s" in device_name.casefold():
        return 362e12

    return None


class DeviceMemoryMonitor:
    """peak memory of the current accelerator since the last reset (only for CUDA and ROCm, the other accelerators
    report nothing)"""

    def __init__(self) -> DeviceMemoryMonitor:
        self.enabled = Accelerator.get_accelerator() in [Accelerator.cuda, Accelerator.rocm]
        self.device_name = Accelerator.get_accelerator().value
        self.capacity = None

        if self.enabled:
            device = torch.device(Accelerator.get_device_type(), Accelerator.get_current_device())
            self.device_name = torch.cuda.get_device_name(device)
            self.capacity = torch.cuda.get_device_properties(device).total_memory

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

            log_rank_0(logging.INFO, f"accelerator: {self.device_name} with {self.capacity / _GIB:.2f}GiB memory")

    def get_peak_stats(self) -> dict | None:
        """peak active and reserved memory (in GiB and % of the capacity), allocation retries and OOMs"""

        if not self.enabled:
            return None

        stats = torch.cuda.memory_stats()
        max_active = stats.get("active_bytes.all.peak", 0)
        max_reserved = stats.get("reserved_bytes.all.peak", 0)
        num_alloc_retries = stats.get("num_alloc_retries", 0)
        num_ooms = stats.get("num_ooms", 0)

        if num_alloc_retries > 0:
            log_rank_0(logging.WARN, f"{num_alloc_retries} memory allocation retries")

        if num_ooms > 0:
            log_rank_0(logging.WARN, f"{num_ooms} out of memory errors")

        return {
            "max_active(GiB)": max_active / _GIB,
            "max_active(%)": 100 * max_active / self.capacity,
            "max_reserved(GiB)": max_reserved / _GIB,
            "max_reserved(%)": 100 * max_reserved / self.capacity,
            "num_alloc_retries": num_alloc_retries,
            "num_ooms": num_ooms,
        }

    def reset_peak_stats(self) -> None:
        if self.enabled:
            torch.cuda.reset_peak_memory_stats()
