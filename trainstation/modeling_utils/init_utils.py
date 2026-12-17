from __future__ import annotations

import math
from enum import Enum
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import ConfigDict

from trainstation.config_utils import BaseArgs, Buildable, BuildableArgs
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class InitContext(BaseArgs):
    """values of the model the initializers are resolved with (`resolve`), None outside a model"""

    model_config = ConfigDict(frozen=True)

    # number of blocks of the Transformer
    num_layers: int | None = None
    # width multiplier of μP
    m_width: float | None = None


class BaseInit:
    """initializer of a parameter, configured by a `BaseInit.Config` subclass picked by the `type` key, the model
    resolves the config (`resolve`), the initializer fills a tensor in place and calling the config builds and applies
    it (`config.weight_initializer(self.weight)`)"""

    class Config(BuildableArgs):
        @torch.no_grad()
        def __call__(self, tensor: torch.Tensor) -> None:
            """builds the initializer, fills the tensor in place and marks it as initialized"""
            super().__call__()(tensor)
            mark_parameter_as_initialized(tensor)

        def resolve(self, context: InitContext, fan_in: int | None = None) -> BaseInit.Config:
            """config with the values of the model, the initializers that depend on none are unchanged

            Args:
                context (InitContext): values of the model
                fan_in (int | None): fan-in of the parameter, None for the parameters without one (biases, norms).
                    Defaults to None.

            Returns:
                BaseInit.Config: the resolved config
            """

            return self

    def __init__(self, config: Config) -> BaseInit:
        self.config = config

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        raise NotImplementedError


class InitScaling(Enum):
    """factors of the model a `NormalInit`'s std is scaled by"""

    # 1 / sqrt(2 * num_layers) (GPT-2's initialization of the output projections of the residual branches)
    depth = "depth"
    # 1 / sqrt(m_width) (μP's initialization of the hidden linears)
    width = "width"
    # 1 / sqrt(fan_in), the input size of a linear (or experts), the embedding size of an embedding and the kernel size
    # of a depthwise convolution (lm-engine's `init_method: fan_in` with std = 1)
    fan_in = "fan_in"


class NormalInit(BaseInit, Buildable):
    """normal initialization, `scale_by` multiplies the std by factors of the model (`InitScaling`) when it is
    resolved (`resolve`)"""

    class Config(BaseInit.Config):
        mean: float = 0
        std: float = 1
        # factors of the model the std is multiplied by
        scale_by: list[InitScaling] = []

        def model_post_init(self, __context: Any) -> None:
            assert len(set(self.scale_by)) == len(self.scale_by), f"scale_by has duplicates ({self.scale_by})"

        def resolve(self, context: InitContext, fan_in: int | None = None) -> NormalInit.Config:
            std = self.std

            for factor in self.scale_by:
                if factor == InitScaling.depth:
                    assert context.num_layers is not None, "scaling by depth needs the number of layers of the model"
                    std /= math.sqrt(2 * context.num_layers)
                elif factor == InitScaling.width:
                    assert context.m_width is not None, "scaling by width needs the m_width of the model"
                    std /= math.sqrt(context.m_width)
                else:
                    assert fan_in is not None, "scaling by fan_in needs a parameter with a fan-in"
                    std /= math.sqrt(fan_in)

            return self.model_copy(update=dict(std=std, scale_by=[]))

    def __init__(self, config: Config) -> NormalInit:
        assert not config.scale_by, "the scale_by of NormalInit is resolved by the model (`resolve`)"
        super().__init__(config)

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        nn.init.normal_(tensor, mean=self.config.mean, std=self.config.std)


class TruncatedNormalInit(NormalInit):
    """normal initialization truncated to mean +- `cutoff` stds (values outside are redrawn), `scale_by` scales the
    std like `NormalInit`'s and the bounds with it"""

    class Config(NormalInit.Config):
        # the bounds in stds of the mean, unlike `nn.init.trunc_normal_`'s absolute bounds they follow the std
        cutoff: float = 2

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert self.cutoff > 0, f"cutoff should be positive, got ({self.cutoff})"

    @torch.no_grad()
    def __call__(self, tensor: torch.Tensor) -> None:
        config = self.config
        bound = config.cutoff * config.std

        nn.init.trunc_normal_(tensor, mean=config.mean, std=config.std, a=config.mean - bound, b=config.mean + bound)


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


def get_torch_linear_weight_initializer() -> KaimingUniformInit.Config:
    """PyTorch's initialization of the weight of `nn.Linear` (and of `nn.Conv1d`)"""
    return KaimingUniformInit.Config(a=math.sqrt(5))


def get_torch_linear_bias_initializer(fan_in: int) -> UniformInit.Config:
    """PyTorch's initialization of the bias of `nn.Linear` (and of `nn.Conv1d`), uniform in +- 1 / sqrt(fan_in)"""
    bound = 1 / math.sqrt(fan_in)
    return UniformInit.Config(a=-bound, b=bound)
