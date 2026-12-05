from typing import Any

from torch.optim import Optimizer as TorchOptimizer

from trainstation.config_utils import BuildableArgs


class Optimizer(TorchOptimizer):
    class Config(BuildableArgs):
        # learning rate
        lr: float

        def model_post_init(self, __context: Any) -> None:
            assert self.lr >= 0, f"invalid learning rate ({self.lr})"

    def reset_parameters(self) -> None:
        raise NotImplementedError()
