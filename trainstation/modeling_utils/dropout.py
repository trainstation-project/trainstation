from __future__ import annotations

from typing import Any

import torch.nn as nn

from trainstation.config_utils import BuildableArgs
from trainstation.modeling_utils.base import BaseModule


class Dropout(nn.Dropout, BaseModule):
    class Config(BuildableArgs):
        # probability of an element to be zeroed
        p: float = 0

        def model_post_init(self, __context: Any) -> None:
            assert 0 <= self.p <= 1, "the dropout probability should be in [0, 1]"

        def __call__(self, **kwargs) -> nn.Module:
            # nothing is dropped, so there is nothing to compute
            if self.p == 0:
                return nn.Identity()

            return super().__call__(**kwargs)

    def __init__(self, config: Config) -> Dropout:
        self.config = config
        super().__init__(p=config.p)
