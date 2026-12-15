from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
from typing import Generator


class Kernel(Enum):
    # XMA (https://github.com/open-lm-engine/accelerated-model-architectures)
    causal_conv1d = "causal_conv1d"
    continuous_count = "continuous_count"
    cross_entropy = "cross_entropy"
    fused_linear_cross_entropy = "fused_linear_cross_entropy"
    gru = "gru"
    linear_attention = "linear_attention"
    m2rnn = "m2rnn"
    pack_sequence = "pack_sequence"
    rmsnorm = "rmsnorm"
    rmsnorm_memory_efficient = "rmsnorm_memory_efficient"
    rnn = "rnn"
    scattermoe = "scattermoe"
    swiglu_packed = "swiglu_packed"
    unpack_sequence = "unpack_sequence"
    # quack (https://github.com/Dao-AILab/quack)
    quack_gemm = "quack_gemm"
    quack_gemm_act = "quack_gemm_act"
    quack_gemm_gated = "quack_gemm_gated"
    quack_rmsnorm = "quack_rmsnorm"
    # CODA (https://github.com/open-lm-engine/coda-kernels)
    coda_linear_cross_entropy = "coda_linear_cross_entropy"
    coda_linear_swiglu = "coda_linear_swiglu"
    # external kernels
    flash_attention_2 = "flash_attention_2"
    flash_attention_3 = "flash_attention_3"
    flash_attention_4 = "flash_attention_4"
    flash_attention_2_deterministic = "flash_attention_2_deterministic"
    flash_attention_3_deterministic = "flash_attention_3_deterministic"
    flash_attention_4_deterministic = "flash_attention_4_deterministic"
    mamba2_ssm = "mamba2_ssm"
    sonicmoe = "sonicmoe"
    # Primus-Turbo (https://github.com/AMD-AGI/Primus-Turbo)
    mega_moe = "mega_moe"

    @classmethod
    def validate_enabled(cls, kernels: list["Kernel"]) -> None:
        enabled_xma_rmsnorm_kernels = [
            kernel for kernel in [cls.rmsnorm, cls.rmsnorm_memory_efficient] if kernel in kernels
        ]
        if cls.quack_rmsnorm in kernels and enabled_xma_rmsnorm_kernels:
            enabled_rmsnorm_kernels = [cls.quack_rmsnorm] + enabled_xma_rmsnorm_kernels
            kernel_names = ", ".join(kernel.value for kernel in enabled_rmsnorm_kernels)
            raise ValueError(f"quack_rmsnorm cannot be enabled with XMA RMSNorm kernels, got {kernel_names}")

        if cls.quack_gemm_act in kernels and cls.quack_gemm_gated in kernels:
            raise ValueError("quack_gemm_act cannot be enabled with quack_gemm_gated")

        enabled_moe_kernels = [kernel for kernel in [cls.sonicmoe, cls.scattermoe, cls.mega_moe] if kernel in kernels]
        if len(enabled_moe_kernels) > 1:
            first_kernel, *other_kernels = enabled_moe_kernels
            other_kernel_names = " or ".join(kernel.value for kernel in other_kernels)
            raise ValueError(f"{first_kernel.value} cannot be enabled with {other_kernel_names}")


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
