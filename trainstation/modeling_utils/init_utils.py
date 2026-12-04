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


class ScaledNormalInit(BaseInit, Buildable):
    """normal initialization with the std multiplied by a scale inferred by the Transformer, 1 / sqrt(2 * num_layers)
    (GPT-2's initialization of the output projections of the residual branches), building it gives the `NormalInit`
    of the scaled std"""

    class Config(BaseInit.Config):
        mean: float = 0
        # std before the multiplication by the scale
        std: float = 1
        # multiplier of the std, passed by the module owning the parameter (`get_initializer`)
        _scale: float | None = PrivateAttr(None)

        def __call__(self) -> NormalInit:
            # the initializer is the normal initializer of the scaled std
            assert self._scale is not None, "the scale of ScaledNormalInit is inferred by the Transformer"
            return NormalInit.Config(mean=self.mean, std=self.std * self._scale)()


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


def get_depth_scale(num_layers: int | None) -> float | None:
    return None if num_layers is None else 1 / math.sqrt(2 * num_layers)


def get_initializer(config: BaseInit.Config, scale: float | None = None) -> BaseInit:
    """builds the initializer of a parameter, a `ScaledNormalInit` gets the scale of its std

    Args:
        config (BaseInit.Config): config of the initializer
        scale (float | None): multiplier of the std of a `ScaledNormalInit`, None for the modules that don't know it
            (outside a Transformer's blocks). Defaults to None.

    Returns:
        BaseInit: the initializer
    """

    if isinstance(config, ScaledNormalInit.Config) and scale is not None:
        config = config.with_inferred(scale=scale)

    return config()


def get_torch_linear_weight_initializer() -> KaimingUniformInit.Config:
    """PyTorch's initialization of the weight of `nn.Linear` (and of `nn.Conv1d`)"""
    return KaimingUniformInit.Config(a=math.sqrt(5))


def get_torch_linear_bias_initializer(fan_in: int) -> UniformInit.Config:
    """PyTorch's initialization of the bias of `nn.Linear` (and of `nn.Conv1d`), uniform in +- 1 / sqrt(fan_in)"""
    bound = 1 / math.sqrt(fan_in)
    return UniformInit.Config(a=-bound, b=bound)
