from __future__ import annotations

import torch
import torch.distributed as dist

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.init_utils import ZerosInit
from trainstation.modeling_utils.mlp_blocks.load_balancing.base import LoadBalancer, _is_data_parallel
from trainstation.parallel import ProcessGroupManager


class QBLoadBalancer(LoadBalancer, BaseModule):
    """QB load balancing (https://kexue.fm/archives/11619): a bias of every expert is added to
    the router's logits to pick the experts (not to their weights). Every forward measures the bias that would give
    every expert its share of the tokens: with `alpha_t` the (K + 1)-th largest biased logit of token t (the logit an
    expert has to beat to be picked), `beta_e` is the (T * K / E)-th largest `logit_te - alpha_t` over the tokens, so
    `T * K / E` tokens would pick expert e with the bias `-beta_e`. After every optimizer step the bias is set to
    `-beta` (centered), with beta averaged over the forwards of the step and the data parallel ranks."""

    class Config(LoadBalancer.Config):
        pass

    def __init__(self, config: Config) -> QBLoadBalancer:
        super().__init__()

        self.config = config
        self.top_k = config._top_k

        assert self.top_k < config._num_experts, "QB needs more experts than the experts of a token"

        self.register_buffer("expert_bias", torch.empty(config._num_experts, dtype=torch.float32))
        # the sum of the betas of the forwards since the last update and their number
        self.register_buffer("beta_sum", torch.empty(config._num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("num_betas", torch.empty((), dtype=torch.float32), persistent=False)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        ZerosInit.Config()(self.expert_bias)
        ZerosInit.Config()(self.beta_sum)
        ZerosInit.Config()(self.num_betas)

    @torch.no_grad()
    def forward(self, router_logits: torch.Tensor, expert_frequency: torch.Tensor) -> None:
        router_logits = router_logits.view(-1, router_logits.size(-1)).float()
        T, E = router_logits.size()

        # the logit a token's next expert has: an expert beating it is picked
        alpha = (router_logits + self.expert_bias).topk(self.top_k + 1, dim=-1).values[:, -1:]

        # the share of the tokens of every expert
        num_tokens = max(1, T * self.top_k // E)
        beta = (router_logits - alpha).topk(num_tokens, dim=0).values[-1]

        # the activation checkpointing's recomputation adds a forward's beta again, the mean is the same
        self.beta_sum.add_(beta)
        self.num_betas.add_(1)

    @torch.no_grad()
    def update(self) -> None:
        num_betas = self.num_betas

        if _is_data_parallel():
            dist.all_reduce(self.beta_sum, group=ProcessGroupManager.get_data_parallel_group())
            num_betas = num_betas * ProcessGroupManager.get_data_parallel_world_size()

        bias = -self.beta_sum / num_betas
        bias -= bias.mean()

        # without a forward since the last update the bias stays
        self.expert_bias.copy_(torch.where(self.num_betas > 0, bias, self.expert_bias))

        self.beta_sum.zero_()
        self.num_betas.zero_()
