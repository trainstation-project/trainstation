import importlib
import inspect
import pkgutil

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


def test_every_module_of_trainstation_is_a_base_module() -> None:
    module_classes = _trainstation_modules()

    assert BaseModule in module_classes
    assert [cls.__qualname__ for cls in module_classes if not issubclass(cls, BaseModule)] == []
