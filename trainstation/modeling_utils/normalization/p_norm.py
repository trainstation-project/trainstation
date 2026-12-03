from __future__ import annotations

import torch
import torch.nn.functional as F

from trainstation.modeling_utils.normalization.rmsnorm import RMSNorm


class PNorm(RMSNorm):
    class Config(RMSNorm.Config):
        p: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype

        x = x.float()
        x = F.normalize(x, p=self.config.p, eps=self.eps, dim=-1)
        x = x.to(dtype)

        if self.weight is not None:
            x = self.weight * x

        return x

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, p={self.config.p}"
