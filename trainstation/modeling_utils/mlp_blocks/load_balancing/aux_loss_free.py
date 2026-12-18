from __future__ import annotations

import torch
import torch.distributed as dist

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import ZerosInit
from trainstation.modeling_utils.mlp_blocks.load_balancing.base import LoadBalancer, _is_data_parallel
from trainstation.parallel import ProcessGroupManager


class AuxLossFreeLoadBalancer(LoadBalancer, BaseModule):
    """auxiliary-loss-free load balancing (https://arxiv.org/abs/2408.15664): a bias of every expert is added to the
    router's scores to pick the experts (not to their weights), after every optimizer step it moves by `update_rate`
    towards balancing the experts' loads of the step: up for the experts with fewer tokens than the mean, down for the
    ones with more"""

    class Config(LoadBalancer.Config):
        update_rate: float = 0.001

        def model_post_init(self, __context) -> None:
            assert self.update_rate > 0, "update_rate should be positive"

    def __init__(self, config: Config) -> AuxLossFreeLoadBalancer:
        super().__init__()

        self.config = config

        # the bias is in fp32: its steps are small
        self.register_buffer("expert_bias", torch.empty(config._num_experts, dtype=torch.float32))
        # the tokens of every expert since the last update
        self.register_buffer("expert_load", torch.empty(config._num_experts, dtype=torch.int64), persistent=False)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        ZerosInit.Config()(self.expert_bias)
        ZerosInit.Config()(self.expert_load)

    @torch.no_grad()
    def forward(self, router_logits: torch.Tensor, expert_frequency: torch.Tensor) -> None:
        # with activation checkpointing the recomputation counts the tokens a second time, doubling every expert's load
        # alike, which doesn't change the update: it only uses the sign of every load's difference with the mean
        self.expert_load.add_(expert_frequency.long())

    @torch.no_grad()
    def update(self) -> None:
        if _is_data_parallel():
            dist.all_reduce(self.expert_load, group=ProcessGroupManager.get_data_parallel_group())

        load = self.expert_load.float()
        self.expert_bias.add_(torch.sign(load.mean() - load), alpha=self.config.update_rate)
        self.expert_load.zero_()
