"""graph capture and replay of the forward and backward of a training step (torchtitan's), with CUDA graphs on NVIDIA
GPUs and HIP graphs on AMD GPUs (the ROCm build of torch implements torch.cuda.CUDAGraph with HIP graphs)"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.utils import _pytree as pytree

from trainstation.accelerator import Accelerator
from trainstation.logging_utils import log_rank_0


class _GraphCaptureManager:
    """owns the memory pool and the stream shared by every captured graph"""

    def __init__(self) -> None:
        self._initialized = False
        self._wrappers: list[GraphCaptureWrapper] = []
        self._graph_pool: Any = None
        self._stream: torch.cuda.Stream | None = None
        self._dummy_graph: torch.cuda.CUDAGraph | None = None

    @property
    def graph_pool(self) -> Any:
        assert self._graph_pool is not None
        return self._graph_pool

    @property
    def stream(self) -> torch.cuda.Stream:
        assert self._stream is not None
        return self._stream

    def maybe_initialize(self) -> None:
        if self._initialized:
            return

        self._graph_pool = torch.cuda.graph_pool_handle()
        self._stream = torch.cuda.Stream()
        self._dummy_graph = torch.cuda.CUDAGraph()

        # an empty capture initializes the pool
        with (
            warnings.catch_warnings(record=True),
            torch.cuda.graph(
                self._dummy_graph, pool=self._graph_pool, stream=self._stream, capture_error_mode="thread_local"
            ),
        ):
            pass

        self._initialized = True

    def register(self, wrapper: GraphCaptureWrapper) -> None:
        self._wrappers.append(wrapper)

    def teardown(self) -> None:
        if not self._initialized:
            return

        for wrapper in self._wrappers:
            wrapper.teardown()

        self._wrappers.clear()
        self._dummy_graph = None
        self._stream = None
        self._graph_pool = None
        self._initialized = False


_manager = _GraphCaptureManager()


def graph_capture_teardown() -> None:
    """destroys every captured graph and releases the shared memory pool"""

    _manager.teardown()


class GraphCaptureWrapper:
    """runs `fn` eagerly for `num_warmup_iterations` calls (on a side stream), then captures it in a graph and
    replays the graph for every call after, the tensor inputs are copied into the captured inputs before every replay

    Args:
        fn (Callable): function to capture, its inputs must keep the same shapes, dtypes and devices
        example_inputs (Sequence): inputs that define the tensor metadata and the (constant) non tensor inputs
        num_warmup_iterations (int, optional): number of eager calls before the capture. Defaults to 1.
    """

    def __init__(self, fn: Callable, example_inputs: Sequence[Any], num_warmup_iterations: int = 1) -> None:
        assert num_warmup_iterations >= 0, "num_warmup_iterations must be non-negative"

        self._fn = fn
        self._num_inputs = len(example_inputs)
        self._tensor_metadata = {
            i: (x.shape, x.dtype, x.device) for i, x in enumerate(example_inputs) if isinstance(x, torch.Tensor)
        }
        self._non_tensor_inputs = {i: x for i, x in enumerate(example_inputs) if not isinstance(x, torch.Tensor)}

        self._graph: torch.cuda.CUDAGraph | None = None
        self._warmup_remaining = num_warmup_iterations
        self._args: tuple | None = None
        self._output: Any = None

        _manager.maybe_initialize()
        _manager.register(self)

    def _validate_inputs(self, args: tuple[Any, ...]) -> None:
        if len(args) != self._num_inputs:
            raise ValueError(f"captured graph expected {self._num_inputs} inputs, got {len(args)}")

        for i, expected in self._tensor_metadata.items():
            if not isinstance(args[i], torch.Tensor):
                raise ValueError(f"captured graph input {i} changed from a tensor to {type(args[i])}")

            actual = (args[i].shape, args[i].dtype, args[i].device)
            if actual != expected:
                raise ValueError(
                    f"captured graph tensor inputs must keep the same shape, dtype and device, but input {i} changed "
                    f"from {expected} to {actual}"
                )

        for i, expected in self._non_tensor_inputs.items():
            if type(args[i]) is not type(expected) or args[i] != expected:
                raise ValueError(
                    f"captured graph non tensor inputs must remain constant, but input {i} changed from {expected!r} to "
                    f"{args[i]!r}"
                )

    def __call__(self, *args: Any) -> Any:
        self._validate_inputs(args)

        if self._warmup_remaining > 0:
            self._warmup_remaining -= 1

            current_stream = torch.cuda.current_stream()
            _manager.stream.wait_stream(current_stream)
            with torch.cuda.stream(_manager.stream):
                output = self._fn(*args)
            current_stream.wait_stream(_manager.stream)

            return output

        if self._graph is None:
            # the inputs of the capture are the graph's inputs, the next calls copy theirs into them
            self._args = args
            self._graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(
                self._graph, pool=_manager.graph_pool, stream=_manager.stream, capture_error_mode="thread_local"
            ):
                self._output = self._fn(*args)

            log_rank_0(logging.INFO, "captured the graph")

        for i in self._tensor_metadata:
            self._args[i].copy_(args[i])

        self._graph.replay()

        return self._output

    def teardown(self) -> None:
        self._graph = None
        self._args = None
        self._output = None
        self._non_tensor_inputs.clear()


def is_graph_capture_supported() -> bool:
    """graph capture is supported on NVIDIA GPUs (CUDA graphs) and on AMD GPUs (HIP graphs)"""

    return Accelerator.get_accelerator() in [Accelerator.cuda, Accelerator.rocm] and torch.cuda.is_available()


def wrap_with_graph_capture(
    fn: Callable[..., Any], gradient_accumulation_steps: int, num_warmup_steps: int = 2
) -> Callable[..., Any]:
    """wraps a function (the forward and backward of a micro batch) with graph capture and replay, the function
    runs eagerly for `num_warmup_steps` optimizer steps (so the lazy initializations, like the optimizer's state and
    torch compile, are done), is captured on the next call and replayed after

    the inputs must keep the same pytree structure and tensor metadata across the calls, the tensor outputs are the
    graph's (overwritten by the next replay) and the function must not synchronize with the CPU

    Args:
        fn (Callable[..., Any]): function to capture
        gradient_accumulation_steps (int): calls of the function per optimizer step
        num_warmup_steps (int, optional): eager optimizer steps before the capture. Defaults to 2.

    Returns:
        Callable[..., Any]: the wrapped function (`fn` itself without NVIDIA or AMD GPUs)
    """

    if not is_graph_capture_supported():
        log_rank_0(logging.WARN, "graph capture is only supported on NVIDIA and AMD GPUs, running eagerly")
        return fn

    graph_wrapper: GraphCaptureWrapper | None = None
    tree_spec: pytree.TreeSpec | None = None

    def _run(*args: Any, **kwargs: Any) -> Any:
        nonlocal graph_wrapper, tree_spec

        flat_inputs, spec = pytree.tree_flatten((args, kwargs))

        if graph_wrapper is None:
            tree_spec = spec

            def _flat_fn(*flat_inputs: Any) -> Any:
                step_args, step_kwargs = pytree.tree_unflatten(list(flat_inputs), tree_spec)
                return fn(*step_args, **step_kwargs)

            graph_wrapper = GraphCaptureWrapper(
                _flat_fn, flat_inputs, num_warmup_iterations=num_warmup_steps * gradient_accumulation_steps
            )
        elif spec != tree_spec:
            raise ValueError("captured graph input structure must remain constant across training steps")

        return graph_wrapper(*flat_inputs)

    return _run
