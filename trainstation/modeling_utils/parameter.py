"""markers of the parameters and buffers that are initialized (lm-engine's): every component marks its parameters
when it initializes them (applying an initializer marks the tensor), so a model can be checked for parameters that are never initialized
(e.g. a component without initialization after the meta device's efficient initialization)"""

import torch
import torch.nn as nn


_INITIALIZED_MARKER = "_is_initialized"


def mark_parameter_as_initialized(parameter: torch.Tensor | None) -> torch.Tensor | None:
    if parameter is not None:
        setattr(parameter, _INITIALIZED_MARKER, True)

    return parameter


def is_parameter_initialized(parameter: torch.Tensor | None) -> bool:
    return getattr(parameter, _INITIALIZED_MARKER, False)


def get_named_parameters_and_buffers(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    return list(model.named_parameters()) + list(model.named_buffers())


def unmark_parameters(model: nn.Module) -> None:
    """clears the markers (e.g. of a model built on the meta device, where the initializations did nothing)"""

    for _, parameter in get_named_parameters_and_buffers(model):
        setattr(parameter, _INITIALIZED_MARKER, False)


def get_initialized_marker_map(model: nn.Module) -> dict[str, bool]:
    """the markers by name, to restore them after the parameters and buffers are replaced by new tensors (moving
    the model, sharding it)"""

    return {name: is_parameter_initialized(parameter) for name, parameter in get_named_parameters_and_buffers(model)}


def set_initialized_marker_map(model: nn.Module, marker_map: dict[str, bool]) -> None:
    for name, parameter in get_named_parameters_and_buffers(model):
        setattr(parameter, _INITIALIZED_MARKER, marker_map[name])


def assert_parameters_initialized(model: nn.Module) -> None:
    for name, parameter in get_named_parameters_and_buffers(model):
        assert is_parameter_initialized(parameter), f"{name} is not initialized"
