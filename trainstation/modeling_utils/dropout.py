import torch
import torch.nn as nn


class Dropout(nn.Dropout):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # early exit
        if self.p == 0:
            return x

        return super().forward(x)
