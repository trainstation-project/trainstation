from __future__ import annotations

import math
from functools import partial
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import Field
from torch.distributed.tensor import DTensor, Partial, Replicate
from torch.distributed.tensor.experimental import local_map

from trainstation.arguments import Buildable, BuildableArgs
from trainstation.constants import MOE_EXPERT_FREQUENCY, MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS
from trainstation.metrics import get_extra_metrics
from trainstation.modeling_utils.activations import GLU, Activation, sigmoid
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.mlp_blocks.mlp import MLP


# TODO add support for combileable bincount in PyTorch directly
@torch.library.custom_op("trainstation::bincount", mutates_args={})
def bincount(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return x.bincount(minlength=minlength).to(torch.uint32)


@bincount.register_fake
def _(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return torch.empty(minlength, device=x.device, dtype=torch.uint32)


def _experts_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, expert_frequency: torch.Tensor
) -> torch.Tensor:
    x = x.split(expert_frequency.tolist(), dim=0)
    x = [F.linear(x[i], weight[i], None if bias is None else bias[i]) for i in range(weight.size(0))]
    x = torch.cat(x, dim=0)
    return x


def _get_default_initializer(data: dict) -> Callable[[torch.Tensor], torch.Tensor]:
    bound = 1 / math.sqrt(data["in_features"])
    return partial(nn.init.uniform_, a=-bound, b=bound)


class ParameterizedExperts(nn.Module, Buildable):
    class Config(BuildableArgs):
        num_experts: int
        in_features: int
        out_features: int
        bias: bool = True
        weight_initializer: Callable[[torch.Tensor], torch.Tensor] = Field(default_factory=_get_default_initializer)
        bias_initializer: Callable[[torch.Tensor], torch.Tensor] = Field(default_factory=_get_default_initializer)

    def __init__(self, config: Config) -> ParameterizedExperts:
        super().__init__()

        self.config = config
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.out_features, config.in_features))
        self.bias = nn.Parameter(torch.empty(config.num_experts, config.out_features)) if config.bias else None

        self.reset_parameters()

    def forward(self, x: torch.Tensor, expert_frequency: torch.Tensor) -> torch.Tensor:
        return _experts_forward(x, self.weight, self.bias, expert_frequency)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)

        if self.bias is not None:
            self.config.bias_initializer(self.bias)

    def extra_repr(self) -> str:
        return "num_experts={}, in_features={}, out_features={}".format(
            self.config.num_experts, self.config.in_features, self.config.out_features
        )


class MoE(nn.Module, Buildable):
    class Config(BuildableArgs):
        mlp_type: Literal["MoE"] = "MoE"
        router: ParameterizedLinear.Config
        up_projection: ParameterizedExperts.Config
        down_projection: ParameterizedExperts.Config
        shared_expert: MLP.Config | None = None
        shared_expert_gate: ParameterizedLinear.Config | None = None
        activation: Activation.Config
        num_experts_per_tok: int
        dropout: Dropout.Config = Dropout.Config()
        router_aux_loss_coefficient: float = 0.001
        z_loss_coefficient: float = 0.0001
        normalized_topk: bool = True

        def model_post_init(self, __context: Any) -> None:
            hidden_size = self.router.in_features
            num_experts = self.router.out_features

            assert self.up_projection.num_experts == self.down_projection.num_experts == num_experts
            assert self.num_experts_per_tok <= num_experts

            intermediate_size = self.down_projection.in_features
            if isinstance(self.activation, GLU.Config):
                intermediate_size *= 2

            assert self.up_projection.in_features == hidden_size, "the experts should take the input of the router"
            assert (
                self.up_projection.out_features == intermediate_size
            ), "up_projection should output the input size of down_projection"
            assert self.down_projection.out_features == hidden_size, "the MoE should output its input size"

            if self.shared_expert is not None:
                assert (
                    self.shared_expert.up_projection.in_features == hidden_size
                ), "the shared expert should take the input of the router"

            if self.shared_expert_gate is not None:
                assert self.shared_expert is not None, "shared_expert_gate needs a shared_expert"
                assert self.shared_expert_gate.in_features == hidden_size
                assert self.shared_expert_gate.out_features == 1

        def get_num_active_parameters(self) -> int:
            """number of parameters a token goes through: the router, the shared expert (and its gate) and
            `num_experts_per_tok` of the experts"""

            def _get_num_parameters(config: ParameterizedLinear.Config | ParameterizedExperts.Config) -> int:
                return config.out_features * (config.in_features + int(config.bias))

            num_parameters = _get_num_parameters(self.router)

            if self.shared_expert is not None:
                num_parameters += _get_num_parameters(self.shared_expert.up_projection)
                num_parameters += _get_num_parameters(self.shared_expert.down_projection)

            if self.shared_expert_gate is not None:
                num_parameters += _get_num_parameters(self.shared_expert_gate)

            # the experts' configs are the sizes of a single expert
            num_parameters += self.num_experts_per_tok * _get_num_parameters(self.up_projection)
            num_parameters += self.num_experts_per_tok * _get_num_parameters(self.down_projection)

            return num_parameters

    def __init__(self, config: Config, layer_idx: int) -> MoE:
        super().__init__()

        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.router.in_features
        self.num_experts = config.router.out_features
        self.top_k = config.num_experts_per_tok

        self.router = config.router()
        self.up_projection = config.up_projection()
        self.activation = config.activation()
        self.down_projection = config.down_projection()

        if config.shared_expert is not None:
            self.shared_expert = config.shared_expert()

        if config.shared_expert_gate is not None:
            self.shared_expert_gate = config.shared_expert_gate()

        self.dropout = config.dropout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_shape = x.size()
        x = x.view(-1, self.hidden_size)

        router_logits, router_weights, selected_experts = self._compute_routing_weights(x)
        moe_output, expert_frequency = self._compute_experts(x, router_weights, selected_experts)

        if self.config.shared_expert is None:
            x = moe_output
        else:
            x = moe_output + self._compute_shared_expert(x)

        del moe_output

        x = x.view(input_shape)
        x = self.dropout(x)

        if self.training:
            self._compute_switch_loss_and_z_loss(
                logits=router_logits, probs=torch.softmax(router_logits, dim=-1), expert_frequency=expert_frequency
            )

        return x

    def _compute_routing_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x -> (total_q, hidden_size)
        router_logits = self.router(x)
        # router_logits -> (total_q, num_experts)

        if self.config.normalized_topk:
            router_weights, selected_experts = self._get_topk(router_logits)
            router_weights = F.softmax(router_weights.float(), dim=-1)
            router_weights = router_weights.type_as(x)
        else:
            router_weights = F.softmax(router_logits.float(), dim=-1)
            router_weights = router_weights.type_as(x)
            router_weights, selected_experts = self._get_topk(router_weights)

        return router_logits, router_weights, selected_experts

    def _compute_experts(
        self, x: torch.Tensor, router_weights: torch.Tensor, selected_experts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = (
            self.up_projection.weight,
            self.up_projection.bias,
            self.down_projection.weight,
            self.down_projection.bias,
        )

        if not isinstance(x, DTensor):
            return self._compute_experts_on_local_tokens(x, router_weights, selected_experts, *weights)

        # the routing depends on the values of the tokens (sorting them by expert, splitting them by the number of
        # tokens of every expert), so it runs on every rank's own tokens: the tokens and their routing are sharded
        # like the input, the experts are replicated, every rank's gradient of the experts and number of tokens per
        # expert is a partial sum
        tokens = x.placements
        replicate = (Replicate(),) * x.device_mesh.ndim
        partial = (Partial(),) * x.device_mesh.ndim

        return local_map(
            self._compute_experts_on_local_tokens,
            out_placements=(tokens, partial),
            in_placements=(tokens, tokens, tokens, *[None if w is None else replicate for w in weights]),
            in_grad_placements=(tokens, tokens, tokens, *[None if w is None else partial for w in weights]),
            device_mesh=x.device_mesh,
        )(x, router_weights, selected_experts, *weights)

    def _compute_experts_on_local_tokens(
        self,
        x: torch.Tensor,
        router_weights: torch.Tensor,
        selected_experts: torch.Tensor,
        up_projection_weight: torch.Tensor,
        up_projection_bias: torch.Tensor | None,
        down_projection_weight: torch.Tensor,
        down_projection_bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            sorted_expert_idxs, sorted_scattered_idxs = selected_experts.flatten().sort()
            expert_frequency = bincount(sorted_expert_idxs, minlength=self.num_experts)

        T = x.size(0)

        batch_index = sorted_scattered_idxs // self.top_k

        # gather the router weights for grouped input tokens
        router_weights = router_weights.flatten()
        batch_gates = router_weights[sorted_scattered_idxs]

        x = x[batch_index]

        x = _experts_forward(x, up_projection_weight, up_projection_bias, expert_frequency)
        x = self.activation(x)
        x = _experts_forward(x, down_projection_weight, down_projection_bias, expert_frequency)

        x = x * batch_gates.unsqueeze(-1)
        zeros = torch.zeros((T, self.hidden_size), dtype=x.dtype, device=x.device)
        x = zeros.index_add(0, batch_index, x)

        return x, expert_frequency.long()

    def _compute_shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        g = None
        if self.config.shared_expert_gate is not None:
            g = self.shared_expert_gate(x)

        x = self.shared_expert(x)

        if g is not None:
            x = x * sigmoid(g)

        return x

    def _get_topk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.top_k == 1:
            x, indices = x.max(dim=-1, keepdim=True)
        else:
            x, indices = x.topk(self.top_k, dim=-1)

        return x, indices

    def _compute_switch_loss_and_z_loss(
        self, logits: torch.Tensor, probs: torch.Tensor, expert_frequency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = logits.view(-1, logits.size(-1))
        probs = probs.view(-1, probs.size(-1))

        num_experts = logits.size(1)
        acc_probs = probs.float().sum(0)

        # with data parallel training, the number of tokens of every expert is summed across the ranks (it is
        # partial)
        normalized_acc_probs = F.normalize(acc_probs, p=1, dim=0)
        normalied_expert_frequency = F.normalize(expert_frequency.float(), p=1, dim=0)
        moe_aux_loss = num_experts * (normalized_acc_probs * normalied_expert_frequency).sum()

        moe_z_loss = (torch.logsumexp(logits, dim=-1) ** 2).mean()

        metrics_tracker = get_extra_metrics()

        metrics_tracker[f"{MOE_ROUTER_AUX_LOSS}/{self.layer_idx}"] = (
            moe_aux_loss,
            self.config.router_aux_loss_coefficient,
        )

        metrics_tracker[f"{MOE_Z_LOSS}/{self.layer_idx}"] = (moe_z_loss, self.config.z_loss_coefficient)
        metrics_tracker[f"{MOE_EXPERT_FREQUENCY}/{self.layer_idx}"] = expert_frequency

        return moe_aux_loss, moe_z_loss
