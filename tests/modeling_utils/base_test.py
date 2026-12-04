import importlib
import inspect
import pkgutil

import pytest
import torch.nn as nn

import trainstation
from trainstation.config_utils import Buildable
from trainstation.modeling_utils import BaseModule


def _trainstation_modules() -> list[type[nn.Module]]:
    module_classes = set()
    for module_info in pkgutil.walk_packages(trainstation.__path__, prefix="trainstation."):
        try:
            module = importlib.import_module(module_info.name)
        except ImportError:
            # optional dependencies
            continue

        for _, value in inspect.getmembers(module, inspect.isclass):
            if issubclass(value, nn.Module) and value.__module__.startswith("trainstation."):
                module_classes.add(value)

    return sorted(module_classes, key=lambda cls: f"{cls.__module__}.{cls.__qualname__}")


def test_base_module_is_a_buildable_module() -> None:
    assert issubclass(BaseModule, nn.Module)
    assert issubclass(BaseModule, Buildable)


@pytest.mark.parametrize(
    "module_class",
    [cls for cls in _trainstation_modules() if cls is not BaseModule],
    ids=lambda cls: cls.__qualname__,
)
def test_every_module_is_built_from_only_its_config(module_class: type[BaseModule]) -> None:
    # runtime values (like the layer index) are fields of the config, set with `model_copy` by the parent
    assert hasattr(module_class, "Config"), f"{module_class.__qualname__} has no Config"
    assert module_class.Config._owner is not None

    parameters = list(inspect.signature(module_class.__init__).parameters)
    assert parameters == ["self", "config"], f"{module_class.__qualname__}.__init__ takes {parameters[1:]}"


def test_every_module_of_trainstation_is_a_base_module() -> None:
    module_classes = _trainstation_modules()

    assert BaseModule in module_classes
    assert [cls.__qualname__ for cls in module_classes if not issubclass(cls, BaseModule)] == []
