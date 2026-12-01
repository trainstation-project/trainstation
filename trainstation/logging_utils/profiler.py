from __future__ import annotations

import torch

from trainstation.accelerator import Accelerator
from trainstation.packages import is_torch_neuronx_available
from trainstation.parallel import ProcessGroupManager


if is_torch_neuronx_available():
    from torch_neuronx.profiling import NeuronConfig, NeuronProfiler, ProfileMode


class TorchProfiler:
    def __init__(self, path: str | None, wait: int = 5, active: int = 1, warmup: int = 5) -> TorchProfiler:
        self.path = path
        self._profiler = None

        if path is None:
            return

        accelerator = Accelerator.get_accelerator()
        experimental_config = None
        on_trace_ready = torch.profiler.tensorboard_trace_handler(path)

        if accelerator == Accelerator.trainium:
            experimental_config = NeuronConfig(
                modes=[ProfileMode.DEVICE, ProfileMode.RUNTIME],
                max_events_per_nc=100000,
                profile_output_dir=path,
                capture_enabled_for_nc="0",
            )

            on_trace_ready = NeuronProfiler(experimental_config).export_trace

        self._profiler = torch.profiler.profile(
            activities=list({torch.profiler.ProfilerActivity.CPU, Accelerator.get_profiler_activity()}),
            schedule=torch.profiler.schedule(
                wait=wait if ProcessGroupManager.get_global_rank() == 0 else 150000,
                warmup=warmup,
                active=active,
                repeat=1,
            ),
            experimental_config=experimental_config,
            on_trace_ready=on_trace_ready,
            record_shapes=True,
            profile_memory=True,
        )

    def __enter__(self):
        if self._profiler is not None:
            self._profiler.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._profiler is not None:
            self._profiler.__exit__(exc_type, exc_val, exc_tb)

    def step(self) -> None:
        if self._profiler is not None:
            self._profiler.step()
