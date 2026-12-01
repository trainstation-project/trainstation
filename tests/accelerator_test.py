import pytest
import torch

from trainstation import accelerator as accelerator_module
from trainstation.accelerator import Accelerator


@pytest.fixture(autouse=True)
def clear_caches():
    Accelerator.get_accelerator.cache_clear()
    Accelerator.get_device_type.cache_clear()

    yield

    Accelerator.get_accelerator.cache_clear()
    Accelerator.get_device_type.cache_clear()


def _fake_environment(
    monkeypatch: pytest.MonkeyPatch, cuda: bool = False, rocm: bool = False, neuronx: bool = False
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.version, "hip", "6.0" if rocm else None)
    monkeypatch.setattr(accelerator_module, "is_torch_neuronx_available", lambda: neuronx)


@pytest.mark.parametrize(
    "environment, expected_accelerator, expected_device_type",
    [
        ({}, Accelerator.cpu, "cpu"),
        ({"cuda": True}, Accelerator.cuda, "cuda"),
        ({"cuda": True, "rocm": True}, Accelerator.rocm, "cuda"),
        ({"neuronx": True}, Accelerator.trainium, "neuron"),
        # CUDA takes priority over neuron when both are present
        ({"cuda": True, "neuronx": True}, Accelerator.cuda, "cuda"),
    ],
)
def test_accelerator_detection(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict,
    expected_accelerator: Accelerator,
    expected_device_type: str,
) -> None:
    _fake_environment(monkeypatch, **environment)
    assert Accelerator.get_accelerator() == expected_accelerator
    assert Accelerator.get_device_type() == expected_device_type


def test_no_tpu_accelerator() -> None:
    assert "tpu" not in Accelerator.__members__


def test_cpu_current_device(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_environment(monkeypatch)
    assert Accelerator.get_current_device() == "cpu"


def test_cpu_set_device_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_environment(monkeypatch)
    assert Accelerator.set_device(0) is None


def test_cpu_rng_state_is_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_environment(monkeypatch)

    with pytest.raises(ValueError, match="unexpected device"):
        Accelerator.get_rng_state()

    with pytest.raises(ValueError, match="unexpected device"):
        Accelerator.set_rng_state(torch.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_cuda_rng_state_roundtrip() -> None:
    state = Accelerator.get_rng_state()
    expected = torch.rand(4, device="cuda")

    Accelerator.set_rng_state(state)
    assert torch.equal(torch.rand(4, device="cuda"), expected)
