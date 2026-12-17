from __future__ import annotations

import torch
from torch.distributed._functional_collectives import all_reduce

from trainstation.constants import MOE_ROUTER_AUX_LOSS
from trainstation.metrics import get_extra_metrics
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.mlp_blocks.load_balancing.base import LoadBalancer, _is_data_parallel
from trainstation.parallel import ProcessGroupManager


class SwitchLossLoadBalancer(LoadBalancer, BaseModule):
    """the switch loss (https://arxiv.org/abs/2101.03961): `num_experts * sum_e P_e * f_e` with `P_e` the mean
    router probability of expert e and `f_e` its fraction of the T * K routed tokens, 1 for a uniform routing"""

    class Config(LoadBalancer.Config):
        coefficient: float = 0.001

    def __init__(self, config: Config) -> SwitchLossLoadBalancer:
        super().__init__()

        self.config = config
        self.layer_idx = config._layer_idx
        self.top_k = config._top_k

    def forward(self, router_logits: torch.Tensor, expert_frequency: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(router_logits, dim=-1)
        probs = probs.view(-1, probs.size(-1))

        T, num_experts = probs.size()
        acc_probs = probs.float().sum(0)
        TK = T * self.top_k

        global_expert_frequency = expert_frequency

        if _is_data_parallel():
            # NCCL doesn't reduce uint32
            global_expert_frequency = all_reduce(
                expert_frequency.long(), reduceOp="sum", group=ProcessGroupManager.get_data_parallel_group()
            )

            # every rank routes T tokens
            TK *= ProcessGroupManager.get_data_parallel_world_size()

        P = acc_probs / T
        f = global_expert_frequency / TK
        loss = num_experts * (P * f).sum()

        get_extra_metrics()[f"{MOE_ROUTER_AUX_LOSS}/{self.layer_idx}"] = (loss, self.config.coefficient)

        return loss
