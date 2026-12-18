from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import Field, PrivateAttr

from trainstation.config_utils import BuildableArgs
from trainstation.constants import MOE_EXPERT_FREQUENCY, MOE_Z_LOSS
from trainstation.kernels import Kernel, is_kernel_allowed
from trainstation.metrics import get_extra_metrics
from trainstation.modeling_utils.activations import GLU, Activation, SiLU, sigmoid
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.init_utils import BaseInit, InitContext, get_torch_linear_bias_initializer
from trainstation.modeling_utils.linear import Linear, get_linear_flops
from trainstation.modeling_utils.mlp_blocks.load_balancing import (
    AuxLossFreeLoadBalancer,
    LoadBalancer,
    QBLoadBalancer,
    SMEBULoadBalancer,
    SwitchLossLoadBalancer,
)
from trainstation.modeling_utils.mlp_blocks.mlp import MLP
from trainstation.packages import is_cute_dsl_available, is_sonicmoe_available, is_triton_available


if is_cute_dsl_available():
    from trainstation.modeling_utils.mlp_blocks.continuous_count import continuous_count

if is_sonicmoe_available():
    from sonicmoe import moe_TC_softmax_topk_layer

if is_triton_available():
    from trainstation.modeling_utils.mlp_blocks.scattermoe import scattermoe


# TODO add support for combileable bincount in PyTorch directly
@torch.library.custom_op("trainstation::bincount", mutates_args={})
def bincount(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return x.bincount(minlength=minlength).to(torch.uint32)


@bincount.register_fake
def _(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return torch.empty(minlength, device=x.device, dtype=torch.uint32)


class Experts(BaseModule):
    """experts that apply the initializers of their config, the model resolves them (`resolve`)"""

    class Config(BuildableArgs):
        num_experts: int
        in_features: int
        out_features: int
        bias: bool = True
        # uniform in +- 1 / sqrt(in_features), like the bias of nn.Linear
        weight_initializer: BaseInit.Config = Field(
            default_factory=lambda data: get_torch_linear_bias_initializer(data["in_features"])
        )
        bias_initializer: BaseInit.Config = Field(
            default_factory=lambda data: get_torch_linear_bias_initializer(data["in_features"])
        )

        def resolve(self, context: InitContext) -> Experts.Config:
            return self.model_copy(
                update=dict(
                    weight_initializer=self.weight_initializer.resolve(context, fan_in=self.in_features),
                    bias_initializer=self.bias_initializer.resolve(context),
                )
            )

        def get_num_parameters(self, active: bool) -> int:
            return self.num_experts * self.out_features * (self.in_features + int(self.bias))

        def get_num_flops(self, sequence_length: int, backward: bool) -> float:
            # as if every token went through every expert, the MoE counts the experts a token goes through
            return self.num_experts * get_linear_flops(
                sequence_length, self.in_features, self.out_features, backward=backward
            )

    def __init__(self, config: Config) -> Experts:
        super().__init__()

        self.config = config
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.out_features, config.in_features))
        self.bias = nn.Parameter(torch.empty(config.num_experts, config.out_features)) if config.bias else None

        self.reset_parameters()

    def forward(self, x: torch.Tensor, expert_frequency: torch.Tensor) -> torch.Tensor:
        x = x.split(expert_frequency.tolist(), dim=0)
        x = [
            F.linear(x[i], self.weight[i], None if self.bias is None else self.bias[i])
            for i in range(self.config.num_experts)
        ]
        x = torch.cat(x, dim=0)

        return x

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.config.weight_initializer(self.weight)

        if self.bias is not None:
            self.config.bias_initializer(self.bias)

    def extra_repr(self) -> str:
        return "num_experts={}, in_features={}, out_features={}".format(
            self.config.num_experts, self.config.in_features, self.config.out_features
        )


class MoE(BaseModule):
    class Config(BuildableArgs):
        router: Linear.Config
        up_projection: Experts.Config
        down_projection: Experts.Config
        shared_expert: MLP.Config | None = None
        shared_expert_gate: Linear.Config | None = None
        activation: Activation.Config
        num_experts_per_tok: int
        dropout: Dropout.Config = Dropout.Config()
        # the switch loss by default
        load_balancer: LoadBalancer.Config = SwitchLossLoadBalancer.Config()
        z_loss_coefficient: float = 0.0001
        normalized_topk: bool = True
        # index of the layer (inferred by the Transformer), names the router metrics
        _layer_idx: int | None = PrivateAttr(None)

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

        def resolve(self, context: InitContext) -> MoE.Config:
            return self.model_copy(
                update=dict(
                    router=self.router.resolve(context),
                    up_projection=self.up_projection.resolve(context),
                    down_projection=self.down_projection.resolve(context),
                    shared_expert=None if self.shared_expert is None else self.shared_expert.resolve(context),
                    shared_expert_gate=(
                        None if self.shared_expert_gate is None else self.shared_expert_gate.resolve(context)
                    ),
                )
            )

        def get_num_parameters(self, active: bool) -> int:
            num_parameters = super().get_num_parameters(active=active)

            # a token goes through `num_experts_per_tok` of the experts
            if active:
                for experts in [self.up_projection, self.down_projection]:
                    num_unused_experts = experts.num_experts - self.num_experts_per_tok
                    num_parameters -= (
                        num_unused_experts * experts.get_num_parameters(active=False) // experts.num_experts
                    )

            return num_parameters

        def get_num_flops(self, sequence_length: int, backward: bool) -> float:
            num_flops = super().get_num_flops(sequence_length, backward=backward)

            # a token goes through `num_experts_per_tok` of the experts
            for experts in [self.up_projection, self.down_projection]:
                num_unused_experts = experts.num_experts - self.num_experts_per_tok
                num_flops -= (
                    num_unused_experts
                    * experts.get_num_flops(sequence_length, backward=backward)
                    / experts.num_experts
                )

            return num_flops

    def __init__(self, config: Config) -> MoE:
        super().__init__()

        self.config = config
        self.layer_idx = config._layer_idx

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

        self.load_balancer = config.load_balancer.with_inferred(
            layer_idx=self.layer_idx, num_experts=self.num_experts, top_k=self.top_k
        )()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_shape = x.size()
        x = x.view(-1, self.hidden_size)

        if is_kernel_allowed(Kernel.sonicmoe):
            assert not isinstance(
                self.load_balancer, (AuxLossFreeLoadBalancer, QBLoadBalancer, SMEBULoadBalancer)
            ), "SonicMoE routes the tokens itself, it doesn't support a load balancer that biases the routing"
            moe_output, router_logits, expert_frequency = self._compute_routing_and_experts_with_sonicmoe(x)
        else:
            router_logits, router_weights, selected_experts = self._compute_routing_weights(x)

            if is_kernel_allowed(Kernel.scattermoe):
                if not is_triton_available():
                    raise ValueError("ScatterMoE needs triton")

                if self.config.up_projection.bias or self.config.down_projection.bias:
                    raise ValueError("ScatterMoE doesn't support the biases of the experts")

                if not isinstance(self.config.activation, GLU.Config) or not isinstance(
                    self.config.activation.activation, SiLU.Config
                ):
                    raise ValueError("ScatterMoE needs experts with a SwiGLU")

                moe_output, expert_frequency = scattermoe(
                    x=x,
                    up_weight=self.up_projection.weight,
                    down_weight=self.down_projection.weight,
                    router_weights=router_weights,
                    selected_experts=selected_experts,
                )
            else:
                moe_output, expert_frequency = self._torch_forward(x, router_weights, selected_experts)

        if self.config.shared_expert is None:
            x = moe_output
        else:
            x = moe_output + self._compute_shared_expert(x)

        del moe_output

        x = x.view(input_shape)
        x = self.dropout(x)

        if self.training:
            self.load_balancer(router_logits=router_logits, expert_frequency=expert_frequency)
            get_extra_metrics()[f"{MOE_EXPERT_FREQUENCY}/{self.layer_idx}"] = expert_frequency
            self._compute_z_loss(logits=router_logits)

        return x

    def _compute_routing_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x -> (total_q, hidden_size)
        router_logits = self.router(x)
        # router_logits -> (total_q, num_experts)

        if isinstance(self.load_balancer, (AuxLossFreeLoadBalancer, QBLoadBalancer, SMEBULoadBalancer)):
            # the bias only picks the experts, their weights are the router's
            with torch.no_grad():
                # the auxiliary-loss-free and SMEBU biases are added to the router's probabilities, QB's to its logits
                scores = router_logits.float()
                if isinstance(self.load_balancer, (AuxLossFreeLoadBalancer, SMEBULoadBalancer)):
                    scores = F.softmax(scores, dim=-1)

                _, selected_experts = self._get_topk(scores + self.load_balancer.expert_bias)

            if self.config.normalized_topk:
                router_weights = F.softmax(router_logits.gather(-1, selected_experts).float(), dim=-1)
            else:
                router_weights = F.softmax(router_logits.float(), dim=-1).gather(-1, selected_experts)

            router_weights = router_weights.type_as(x)
        elif self.config.normalized_topk:
            router_weights, selected_experts = self._get_topk(router_logits)
            router_weights = F.softmax(router_weights.float(), dim=-1)
            router_weights = router_weights.type_as(x)
        else:
            router_weights = F.softmax(router_logits.float(), dim=-1)
            router_weights = router_weights.type_as(x)
            router_weights, selected_experts = self._get_topk(router_weights)

        return router_logits, router_weights, selected_experts

    def _torch_forward(
        self, x: torch.Tensor, router_weights: torch.Tensor, selected_experts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            sorted_expert_idxs, sorted_scattered_idxs = selected_experts.flatten().sort()

            if is_kernel_allowed(Kernel.continuous_count):
                assert is_cute_dsl_available(), "continuous_count needs the CuTe DSL (nvidia-cutlass-dsl)"
                expert_frequency = continuous_count(sorted_expert_idxs, bins=self.num_experts)
            else:
                expert_frequency = bincount(sorted_expert_idxs, minlength=self.num_experts)

        T = x.size(0)

        batch_index = sorted_scattered_idxs // self.top_k

        # gather the router weights for grouped input tokens
        router_weights = router_weights.flatten()
        batch_gates = router_weights[sorted_scattered_idxs]

        x = x[batch_index]

        x = self.up_projection(x=x, expert_frequency=expert_frequency)
        x = self.activation(x)
        x = self.down_projection(x=x, expert_frequency=expert_frequency)

        x = x * batch_gates.unsqueeze(-1)
        zeros = torch.zeros((T, self.hidden_size), dtype=x.dtype, device=x.device)
        x = zeros.index_add(0, batch_index, x)

        return x, expert_frequency

    def _compute_routing_and_experts_with_sonicmoe(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert is_sonicmoe_available(), "SonicMoE needs sonicmoe"
        assert isinstance(self.config.activation, GLU.Config) and isinstance(
            self.config.activation.activation, SiLU.Config
        ), "SonicMoE needs experts with a SwiGLU"
        assert not self.config.router.bias, "SonicMoE doesn't support the bias of the router"

        return moe_TC_softmax_topk_layer(
            x=x,
            router_w=self.router.weight,
            w1=self.up_projection.weight.permute(1, 2, 0),
            b1=self.up_projection.bias,
            w2=self.down_projection.weight.permute(1, 2, 0),
            b2=self.down_projection.bias,
            K=self.top_k,
            stream_id=torch.cuda.current_stream().stream_id,
            is_inference_mode_enabled=False,
        )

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

    def _compute_z_loss(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1, logits.size(-1))
        moe_z_loss = (torch.logsumexp(logits, dim=-1) ** 2).mean()

        metrics_tracker = get_extra_metrics()
        metrics_tracker[f"{MOE_Z_LOSS}/{self.layer_idx}"] = (moe_z_loss, self.config.z_loss_coefficient)

        return moe_z_loss
