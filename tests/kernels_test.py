import pytest

from trainstation.kernels import Kernel, enable_kernels, is_kernel_allowed


def test_kernels_are_enabled_inside_the_context() -> None:
    assert not is_kernel_allowed(Kernel.scattermoe)

    with enable_kernels([Kernel.scattermoe]):
        assert is_kernel_allowed(Kernel.scattermoe)
        assert not is_kernel_allowed(Kernel.rmsnorm)

    assert not is_kernel_allowed(Kernel.scattermoe)


def test_nested_contexts_keep_the_outer_kernels() -> None:
    with enable_kernels([Kernel.scattermoe]):
        with enable_kernels([Kernel.rmsnorm]):
            assert is_kernel_allowed(Kernel.scattermoe)
            assert is_kernel_allowed(Kernel.rmsnorm)

        assert is_kernel_allowed(Kernel.scattermoe)
        assert not is_kernel_allowed(Kernel.rmsnorm)


def test_kernels_are_disabled_after_an_error() -> None:
    with pytest.raises(RuntimeError):
        with enable_kernels([Kernel.scattermoe]):
            raise RuntimeError

    assert not is_kernel_allowed(Kernel.scattermoe)


def test_conflicting_kernels_are_rejected() -> None:
    with pytest.raises(ValueError, match="quack_gemm_act"):
        with enable_kernels([Kernel.quack_gemm_act, Kernel.quack_gemm_gated]):
            pass

    with pytest.raises(ValueError, match="sonicmoe cannot be enabled with scattermoe"):
        with enable_kernels([Kernel.sonicmoe, Kernel.scattermoe]):
            pass

    with pytest.raises(ValueError, match="sonicmoe cannot be enabled with scattermoe"):
        with enable_kernels([Kernel.scattermoe]):
            with enable_kernels([Kernel.sonicmoe]):
                pass
