import importlib
import inspect
import sys

import pytest

from trainstation import packages


AVAILABILITY_CHECKS = [
    function
    for name, function in inspect.getmembers(packages, inspect.isfunction)
    if name.startswith("is_") and name.endswith("_available")
]


@pytest.mark.parametrize("check", AVAILABILITY_CHECKS, ids=lambda check: check.__name__)
def test_availability_check_returns_bool(check) -> None:
    assert isinstance(check(), bool)


def test_no_xla_check() -> None:
    assert not hasattr(packages, "is_torch_xla_available")


def test_missing_package_is_reported_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    # a None entry in sys.modules makes `import torch_neuronx` raise ImportError
    monkeypatch.setitem(sys.modules, "torch_neuronx", None)

    try:
        importlib.reload(packages)
        assert packages.is_torch_neuronx_available() is False
    finally:
        monkeypatch.undo()
        importlib.reload(packages)


def test_installed_package_is_reported_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_neuronx", type(sys)("torch_neuronx"))

    try:
        importlib.reload(packages)
        assert packages.is_torch_neuronx_available() is True
    finally:
        monkeypatch.undo()
        importlib.reload(packages)
