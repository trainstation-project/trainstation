from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from trainstation.enums import Kernel


# the kernels enabled by `enable_kernels`, the modules check them with `is_kernel_allowed`
_KERNELS: set[Kernel] = set()


def is_kernel_allowed(kernel: Kernel) -> bool:
    return kernel in _KERNELS


@contextmanager
def enable_kernels(kernels: list[Kernel]) -> Generator[None]:
    """enables the kernels inside the context (on top of the already enabled ones), the training enables the
    kernels of `kernel_args.kernels`

    Args:
        kernels (list[Kernel]): kernels to enable
    """

    global _KERNELS

    Kernel.validate_enabled(kernels)

    original_kernels = _KERNELS
    _KERNELS = original_kernels | set(kernels)

    try:
        yield
    finally:
        _KERNELS = original_kernels
