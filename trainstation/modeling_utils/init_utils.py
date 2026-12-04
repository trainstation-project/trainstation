from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
from pydantic import PrivateAttr

from trainstation.config_utils import Buildable, BuildableArgs


class BaseInit:
    """initializer of a parameter, configured by a `BaseInit.Config` subclass picked by the `type` key, calling the
    config builds the initializer and calling the initializer fills a tensor in place
    (`get_initializer(config.weight_initializer)(self.weight)`)"""

    class Config(BuildableArgs):
        pass

    def __init__(self, config: Config) -> BaseInit:
        self.config = config

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError


class NormalInit(BaseInit, Buildable):
    class Config(BaseInit.Config):
        mean: float = 0
        std: float = 1

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.normal_(tensor, mean=self.config.mean, std=self.config.std)


class NormalLayerNormalizedInit(BaseInit, Buildable):
    """normal initialization with the std divided by sqrt(2 * num_layers), GPT-2's initialization of the output
    projections of the residual branches, building it gives the `NormalInit` of that std, the number of layers is
    inferred by the Transformer"""

    class Config(BaseInit.Config):
        mean: float = 0
        # std before the division by sqrt(2 * num_layers)
        std: float = 1
        # inferred by the Transformer, passed down by the modules to the linear owning the parameter
        _num_layers: int | None = PrivateAttr(None)

        def __call__(self) -> NormalInit:
            # the initializer is the normal initializer of the scaled std
            assert (
                self._num_layers is not None
            ), "the number of layers of NormalLayerNormalizedInit is inferred by the Transformer"

            return NormalInit.Config(mean=self.mean, std=self.std / math.sqrt(2 * self._num_layers))()


class UniformInit(BaseInit, Buildable):
    class Config(BaseInit.Config):
        # lower and upper bounds
        a: float = 0
        b: float = 1

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.uniform_(tensor, a=self.config.a, b=self.config.b)


class ConstantInit(BaseInit, Buildable):
    class Config(BaseInit.Config):
        value: float

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.constant_(tensor, self.config.value)


class ZerosInit(BaseInit, Buildable):
    class Config(BaseInit.Config):
        pass

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.zeros_(tensor)


class OnesInit(BaseInit, Buildable):
    class Config(BaseInit.Config):
        pass

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.ones_(tensor)


class KaimingUniformInit(BaseInit, Buildable):
    class Config(BaseInit.Config):
        # negative slope of the leaky ReLU (only with `nonlinearity="leaky_relu"`)
        a: float = 0
        mode: Literal["fan_in", "fan_out"] = "fan_in"
        nonlinearity: str = "leaky_relu"

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.kaiming_uniform_(tensor, a=self.config.a, mode=self.config.mode, nonlinearity=self.config.nonlinearity)


def get_initializer(config: BaseInit.Config, num_layers: int | None = None) -> BaseInit:
    """builds the initializer of a parameter, a `NormalLayerNormalizedInit` gets the number of layers of the model

    Args:
        config (BaseInit.Config): config of the initializer
        num_layers (int | None): number of layers of the model, None for the modules that don't know it (outside a
            Transformer's blocks). Defaults to None.

    Returns:
        BaseInit: the initializer
    """

    if isinstance(config, NormalLayerNormalizedInit.Config):
        config = config.with_inferred(num_layers=num_layers)

    return config()


def get_torch_linear_weight_initializer() -> KaimingUniformInit.Config:
    """PyTorch's initialization of the weight of `nn.Linear` (and of `nn.Conv1d`)"""
    return KaimingUniformInit.Config(a=math.sqrt(5))


def get_torch_linear_bias_initializer(fan_in: int) -> UniformInit.Config:
    """PyTorch's initialization of the bias of `nn.Linear` (and of `nn.Conv1d`), uniform in +- 1 / sqrt(fan_in)"""
    bound = 1 / math.sqrt(fan_in)
    return UniformInit.Config(a=-bound, b=bound)
