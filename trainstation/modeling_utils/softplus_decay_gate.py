from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import InitContext
from trainstation.modeling_utils.linear import Linear
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized


class SoftplusDecayGate(BaseModule):
    """decay `exp(-exp(A_log) * dt)` with `dt = softplus(x + dt_bias)`, A and dt are per output (head)"""

    class Config(BuildableArgs):
        output_size: int
        projection: Linear.Config | None = None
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

            if self.projection is not None:
                assert self.projection.out_features == self.output_size, "the projection should output `output_size`"

        def resolve(self, context: InitContext) -> SoftplusDecayGate.Config:
            if self.projection is None:
                return self

            return self.model_copy(update=dict(projection=self.projection.resolve(context)))

        def get_num_parameters(self, active: bool) -> int:
            # A_log and dt_bias, and the projection's
            return 2 * self.output_size + super().get_num_parameters(active=active)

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

        # A ~ U(A_init_min, A_init_max)
        self.A_log.uniform_(config.A_init_min, config.A_init_max).log_()

        # dt is log-uniform in [dt_init_min, dt_init_max] and floored at dt_init_floor, dt_bias = softplus^-1(dt)
        # (https://github.com/pytorch/pytorch/issues/72759)
        dt = self.dt_bias.uniform_(math.log(config.dt_init_min), math.log(config.dt_init_max))
        dt.exp_().clamp_(min=config.dt_init_floor)
        dt.add_(torch.log(-torch.expm1(-dt)))

        mark_parameter_as_initialized(self.A_log)
        mark_parameter_as_initialized(self.dt_bias)
