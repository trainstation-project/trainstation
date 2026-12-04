from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import BaseInit, ConstantInit, get_initializer
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class Activation:
    class Config(BuildableArgs):
        pass


class Identity(nn.Identity, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Identity:
        super().__init__()
        self.config = config


class GELU(nn.GELU, BaseModule):
    class Config(Activation.Config):
        approximate: Literal["none", "tanh"] = "none"

    def __init__(self, config: Config) -> GELU:
        super().__init__(approximate=config.approximate)
        self.config = config


class Mish(nn.Mish, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Mish:
        super().__init__()
        self.config = config


class ReLU(nn.ReLU, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> ReLU:
        super().__init__()
        self.config = config


class ReLUSquared(BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> ReLUSquared:
        super().__init__()
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(x)

        y = x.to(torch.float32)
        y *= y
        y = y.type_as(x)

        return y


class Sigmoid(nn.Sigmoid, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Sigmoid:
        super().__init__()
        self.config = config


class SiLU(nn.SiLU, BaseModule):
    """also called swish"""

    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> SiLU:
        super().__init__()
        self.config = config


class Softplus(nn.Softplus, BaseModule):
    class Config(Activation.Config):
        beta: float = 1.0
        # linear above this (times beta) for numerical stability
        threshold: float = 20.0

    def __init__(self, config: Config) -> Softplus:
        super().__init__(beta=config.beta, threshold=config.threshold)
        self.config = config


class Tanh(nn.Tanh, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Tanh:
        super().__init__()
        self.config = config


class CELU(nn.CELU, BaseModule):
    class Config(Activation.Config):
        alpha: float = 1.0

    def __init__(self, config: Config) -> CELU:
        super().__init__(alpha=config.alpha)
        self.config = config


class ELU(nn.ELU, BaseModule):
    class Config(Activation.Config):
        alpha: float = 1.0

    def __init__(self, config: Config) -> ELU:
        super().__init__(alpha=config.alpha)
        self.config = config


class Hardshrink(nn.Hardshrink, BaseModule):
    class Config(Activation.Config):
        lambd: float = 0.5

    def __init__(self, config: Config) -> Hardshrink:
        super().__init__(lambd=config.lambd)
        self.config = config


class Hardsigmoid(nn.Hardsigmoid, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Hardsigmoid:
        super().__init__()
        self.config = config


class Hardswish(nn.Hardswish, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Hardswish:
        super().__init__()
        self.config = config


class Hardtanh(nn.Hardtanh, BaseModule):
    class Config(Activation.Config):
        min_val: float = -1.0
        max_val: float = 1.0

        def model_post_init(self, __context: Any) -> None:
            assert self.min_val < self.max_val

    def __init__(self, config: Config) -> Hardtanh:
        super().__init__(min_val=config.min_val, max_val=config.max_val)
        self.config = config


class LeakyReLU(nn.LeakyReLU, BaseModule):
    class Config(Activation.Config):
        negative_slope: float = 0.01

    def __init__(self, config: Config) -> LeakyReLU:
        super().__init__(negative_slope=config.negative_slope)
        self.config = config


class LogSigmoid(nn.LogSigmoid, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> LogSigmoid:
        super().__init__()
        self.config = config


class PReLU(nn.PReLU, BaseModule):
    """leaky ReLU with a learned negative slope (one for all channels or one per channel)"""

    class Config(Activation.Config):
        # 1 slope for all channels, or the number of channels (the last dimension of the input)
        num_parameters: int = 1
        # initializer of the slopes, the default is PyTorch's initialization of nn.PReLU
        weight_initializer: BaseInit.Config = ConstantInit.Config(value=0.25)

    def __init__(self, config: Config) -> PReLU:
        self.config = config
        super().__init__(num_parameters=config.num_parameters)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        get_initializer(self.config.weight_initializer)(self.weight)
        mark_parameter_as_initialized(self.weight)


class ReLU6(nn.ReLU6, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> ReLU6:
        super().__init__()
        self.config = config


class RReLU(nn.RReLU, BaseModule):
    """leaky ReLU with a random negative slope in [lower, upper] in training, the mean in eval"""

    class Config(Activation.Config):
        lower: float = 1 / 8
        upper: float = 1 / 3

    def __init__(self, config: Config) -> RReLU:
        super().__init__(lower=config.lower, upper=config.upper)
        self.config = config


class SELU(nn.SELU, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> SELU:
        super().__init__()
        self.config = config


class Softshrink(nn.Softshrink, BaseModule):
    class Config(Activation.Config):
        lambd: float = 0.5

    def __init__(self, config: Config) -> Softshrink:
        super().__init__(lambd=config.lambd)
        self.config = config


class Softsign(nn.Softsign, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Softsign:
        super().__init__()
        self.config = config


class Tanhshrink(nn.Tanhshrink, BaseModule):
    class Config(Activation.Config):
        pass

    def __init__(self, config: Config) -> Tanhshrink:
        super().__init__()
        self.config = config
