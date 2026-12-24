from __future__ import annotations

import torch.nn as nn
from pydantic import PrivateAttr

from trainstation.config_utils import BuildableArgs
from trainstation.parallel import ProcessGroupManager


def _is_data_parallel() -> bool:
    return ProcessGroupManager.is_initialized() and ProcessGroupManager.get_data_parallel_world_size() > 1


class LoadBalancer:
    """balances the load of the experts of an MoE: it sees the router's logits and the experts' loads of every
    training forward and is updated after every optimizer step (`update`)"""

    class Config(BuildableArgs):
        # inferred by the MoE
        _layer_idx: int | None = PrivateAttr(None)
        _num_experts: int | None = PrivateAttr(None)
        _top_k: int | None = PrivateAttr(None)

    def update(self) -> None:
        """after every optimizer step, a collective of the data parallel ranks"""


def update_load_balancers(model: nn.Module) -> None:
    """updates the load balancers of the MoEs of the model after the optimizer step, a collective of the data parallel
    ranks"""

    for module in model.modules():
        if isinstance(module, LoadBalancer):
            module.update()
