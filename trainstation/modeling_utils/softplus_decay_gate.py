from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.arguments.base import BaseArgs, Buildable, BuildableArgs
from trainstation.modeling_utils.init_utils import _copy_full_tensor_
from trainstation.modeling_utils.linear import ParameterizedLinear


class SoftPlusDecayGateArgs(BaseArgs):
    """initialization ranges of the decay gate, shared by the configs of the mixers that have one"""

    A_init_min: float = 0
    A_init_max: float = 16
    dt_init_min: float = 0.001
    dt_init_max: float = 0.1
    dt_init_floor: float = 1e-4

    def model_post_init(self, __context: Any) -> None:
        assert self.A_init_min >= 0
        assert self.A_init_min <= self.A_init_max
        assert self.dt_init_min > 0
        assert self.dt_init_min <= self.dt_init_max


class SoftplusDecayGate(nn.Module, Buildable):
    """decay `exp(-exp(A_log) * dt)` with `dt = softplus(x + dt_bias)`, A and dt are per output (head)"""

    class Config(SoftPlusDecayGateArgs, BuildableArgs):
        output_size: int
        # projects the input to `output_size` before the softplus, None takes the input as is
        projection: ParameterizedLinear.Config | None = None

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)

            if self.projection is not None:
                assert self.projection.out_features == self.output_size, "the projection should output `output_size`"

    def __init__(self, config: Config) -> SoftplusDecayGate:
        super().__init__()

        self.config = config

        if config.projection is not None:
            self.proj = config.projection()

        self.A_log = nn.Parameter(torch.empty(config.output_size, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(config.output_size, dtype=torch.float32))

        self.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        final_exponential: bool,
        dt_min: float = 0,
        dt_max: float = float("inf"),
        output_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = self.get_dt(x=x, dt_min=dt_min, dt_max=dt_max)
        x = -self.A_log.float().exp() * dt

        if final_exponential:
            x = torch.exp(x)

        x = x.to(output_dtype)

        return x, dt

    def get_dt(self, x: torch.Tensor, dt_min: float = 0, dt_max: float = float("inf")) -> torch.Tensor:
        if self.config.projection is not None:
            x = self.proj(x)

        dt = F.softplus(x.float() + self.dt_bias)

        if (dt_min, dt_max) != (0, float("inf")):
            dt = dt.clamp(min=dt_min, max=dt_max)

        return dt

    @torch.no_grad()
    def reset_parameters(self) -> None:
        config = self.config

        A = torch.empty(config.output_size, dtype=torch.float32).uniform_(config.A_init_min, config.A_init_max)
        _copy_full_tensor_(self.A_log, torch.log(A))

        dt = torch.exp(
            torch.rand(config.output_size) * (math.log(config.dt_init_max) - math.log(config.dt_init_min))
            + math.log(config.dt_init_min)
        )
        dt = torch.clamp(dt, min=config.dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))

        _copy_full_tensor_(self.dt_bias, inv_dt)
