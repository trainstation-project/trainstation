from __future__ import annotations

import torch
import torch.distributed as dist

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import ZerosInit
from trainstation.modeling_utils.mlp_blocks.load_balancing.base import LoadBalancer, _is_data_parallel
from trainstation.parallel import ProcessGroupManager


class SMEBULoadBalancer(LoadBalancer, BaseModule):
    """soft-clamped momentum expert bias updates (SMEBU, https://arxiv.org/abs/2602.17004): like the
    auxiliary-loss-free load balancing, a bias of every expert is added to the router's probabilities to pick the
    experts (not to their weights). After every optimizer step, with `v_e = (mean - load_e) / mean` the relative
    distance of every expert's load to the mean load of the step, the bias moves by the momentum of the centered steps
    `update_rate * tanh(tanh_scale * v_e)`: unlike the sign of the auxiliary-loss-free update, the step shrinks near the
    balance"""

    class Config(LoadBalancer.Config):
        update_rate: float = 5e-4
        momentum: float = 0.5
        tanh_scale: float = 2

        def model_post_init(self, __context) -> None:
            assert self.update_rate > 0, "update_rate should be positive"
            assert 0 <= self.momentum < 1, "momentum should be in [0, 1)"
            assert self.tanh_scale > 0, "tanh_scale should be positive"

    def __init__(self, config: Config) -> SMEBULoadBalancer:
        super().__init__()

        self.config = config

        # the bias is in fp32: its steps are small
        self.register_buffer("expert_bias", torch.empty(config._num_experts, dtype=torch.float32))
        self.register_buffer("bias_momentum", torch.empty(config._num_experts, dtype=torch.float32))
        # the tokens of every expert since the last update
        self.register_buffer("expert_load", torch.empty(config._num_experts, dtype=torch.int64), persistent=False)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        ZerosInit.Config()(self.expert_bias)
        ZerosInit.Config()(self.bias_momentum)
        ZerosInit.Config()(self.expert_load)

    @torch.no_grad()
    def forward(self, router_logits: torch.Tensor, expert_frequency: torch.Tensor) -> None:
        # with activation checkpointing the recomputation counts the tokens a second time, doubling every expert's load
        # alike, which doesn't change the update: it only uses every load relative to the mean
        self.expert_load.add_(expert_frequency.long())

    @torch.no_grad()
    def update(self) -> None:
        if _is_data_parallel():
            dist.all_reduce(self.expert_load, group=ProcessGroupManager.get_data_parallel_group())

        load = self.expert_load.double()
        mean = load.mean()
        has_load = mean > 0

        # positive for the experts with fewer tokens than the mean
        distance = (mean - load) / torch.where(has_load, mean, 1)
        step = self.config.update_rate * torch.tanh(self.config.tanh_scale * distance).float()
        step -= step.mean()

        momentum = self.config.momentum * self.bias_momentum + (1 - self.config.momentum) * step

        # without a forward since the last update the bias and its momentum stay
        self.bias_momentum.copy_(torch.where(has_load, momentum, self.bias_momentum))
        self.expert_bias.add_(torch.where(has_load, momentum, 0))

        self.expert_load.zero_()
