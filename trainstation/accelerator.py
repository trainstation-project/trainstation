from __future__ import annotations

import random
from enum import Enum
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch.profiler import ProfilerActivity

from trainstation.packages import is_torch_neuronx_available


class Accelerator(Enum):
    cpu = "cpu"
    cuda = "cuda"
    rocm = "rocm"
    trainium = "trainium"

    @staticmethod
    @lru_cache
    def get_accelerator() -> Accelerator:
        if torch.cuda.is_available():
            if torch.version.hip is None:
                return Accelerator.cuda
            return Accelerator.rocm
        elif is_torch_neuronx_available():
            return Accelerator.trainium

        return Accelerator.cpu

    @staticmethod
    def get_current_device() -> int | str:
        accelerator = Accelerator.get_accelerator()

        if accelerator in [Accelerator.cuda, Accelerator.rocm]:
            return torch.cuda.current_device()
        elif accelerator == Accelerator.trainium:
            return torch.neuron.current_device()

        return "cpu"

    @staticmethod
    @lru_cache
    def get_device_type() -> str:
        accelerator = Accelerator.get_accelerator()

        if accelerator in [Accelerator.cuda, Accelerator.rocm]:
            return "cuda"
        elif accelerator == Accelerator.trainium:
            return "neuron"

        return "cpu"

    @staticmethod
    def set_device(device: int) -> None:
        accelerator = Accelerator.get_accelerator()

        if accelerator in [Accelerator.cuda, Accelerator.rocm]:
            torch.cuda.set_device(device)
        elif accelerator == Accelerator.trainium:
            torch.neuron.set_device(device)

    @staticmethod
    def get_rng_state() -> Any:
        accelerator = Accelerator.get_accelerator()

        if accelerator in [Accelerator.cuda, Accelerator.rocm]:
            return torch.cuda.get_rng_state()
        elif accelerator == Accelerator.trainium:
            return torch.neuron.get_rng_state()

        raise ValueError(f"unexpected device ({accelerator})")

    @staticmethod
    def set_rng_state(state: Any) -> Any:
        accelerator = Accelerator.get_accelerator()

        if accelerator in [Accelerator.cuda, Accelerator.rocm]:
            return torch.cuda.set_rng_state(state)
        elif accelerator == Accelerator.trainium:
            return torch.neuron.set_rng_state(state)

        raise ValueError(f"unexpected device ({accelerator})")

    @staticmethod
    def get_profiler_activity() -> ProfilerActivity:
        accelerator = Accelerator.get_accelerator()

        if accelerator == Accelerator.cpu:
            return ProfilerActivity.CPU
        elif accelerator == Accelerator.trainium:
            return ProfilerActivity.PrivateUse1

        return ProfilerActivity.CUDA

    @staticmethod
    def get_torch_compile_backend() -> str:
        if Accelerator.get_accelerator() == Accelerator.trainium:
            return "neuron"

        return "inductor"

    @staticmethod
    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if Accelerator.get_accelerator() in [Accelerator.cuda, Accelerator.rocm]:
            torch.cuda.manual_seed_all(seed)
