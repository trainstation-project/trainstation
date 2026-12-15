from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from pydantic import Field, PrivateAttr
from torch.distributed._functional_collectives import all_reduce

from trainstation.config_utils import BuildableArgs
from trainstation.constants import MOE_EXPERT_FREQUENCY, MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS
from trainstation.kernels import Kernel, is_kernel_allowed
from trainstation.metrics import get_extra_metrics
from trainstation.modeling_utils.activations import GLU, Activation, SiLU, sigmoid
from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.dropout import Dropout
from trainstation.modeling_utils.init_utils import BaseInit, InitContext, get_torch_linear_bias_initializer
from trainstation.modeling_utils.linear import ParameterizedLinear
from trainstation.modeling_utils.mlp_blocks.mlp import MLP
from trainstation.packages import (
    is_cute_dsl_available,
    is_primus_turbo_available,
    is_sonicmoe_available,
    is_triton_available,
)
from trainstation.parallel import ProcessGroupManager


if is_cute_dsl_available():
    from trainstation.modeling_utils.mlp_blocks.continuous_count import continuous_count

if is_primus_turbo_available():
    from primus_turbo.flydsl.utils.glu_activation import GLUActivation
    from primus_turbo.pytorch.ops.moe import fused_mega_moe

if is_sonicmoe_available():
    from sonicmoe import moe_TC_softmax_topk_layer

if is_triton_available():
    from trainstation.modeling_utils.mlp_blocks.scattermoe import down_projection_experts, up_projection_experts


# TODO add support for combileable bincount in PyTorch directly
@torch.library.custom_op("trainstation::bincount", mutates_args={})
def bincount(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return x.bincount(minlength=minlength).to(torch.uint32)


@bincount.register_fake
def _(x: torch.Tensor, minlength: int) -> torch.Tensor:
    return torch.empty(minlength, device=x.device, dtype=torch.uint32)


# the group MegaMoE exchanges the tokens in, every rank is its own group until the experts are sharded over ranks
_MEGA_MOE_GROUP: dist.ProcessGroup | None = None


def _get_mega_moe_group() -> dist.ProcessGroup:
    global _MEGA_MOE_GROUP

    if _MEGA_MOE_GROUP is None:
        assert dist.is_initialized(), "MegaMoE needs torch.distributed to be initialized"
        # every rank creates every group, the MoE layers run in the same order on all ranks
        _MEGA_MOE_GROUP, _ = dist.new_subgroups(group_size=1)

    return _MEGA_MOE_GROUP


class ParameterizedExperts(BaseModule):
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

        def resolve(self, context: InitContext) -> ParameterizedExperts.Config:
            return self.model_copy(
                update=dict(
                    weight_initializer=self.weight_initializer.resolve(context, fan_in=self.in_features),
                    bias_initializer=self.bias_initializer.resolve(context),
                )
            )

    def __init__(self, config: Config) -> ParameterizedExperts:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_shape = x.size()
        x = x.view(-1, self.hidden_size)

        if is_kernel_allowed(Kernel.sonicmoe):
            moe_output, router_logits, expert_frequency = self._compute_routing_and_experts_with_sonicmoe(x)
        else:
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
        with torch.no_grad():
            sorted_expert_idxs, sorted_scattered_idxs = selected_experts.flatten().sort()

            if is_kernel_allowed(Kernel.continuous_count):
                assert is_cute_dsl_available(), "continuous_count needs the CuTe DSL (nvidia-cutlass-dsl)"
                expert_frequency = continuous_count(sorted_expert_idxs, bins=self.num_experts)
            else:
                expert_frequency = bincount(sorted_expert_idxs, minlength=self.num_experts)

        if is_kernel_allowed(Kernel.scattermoe):
            return (
                self._compute_experts_with_scattermoe(
                    x, router_weights, sorted_expert_idxs, sorted_scattered_idxs, expert_frequency
                ),
                expert_frequency,
            )

        if is_kernel_allowed(Kernel.mega_moe):
            return self._compute_experts_with_mega_moe(x, router_weights, selected_experts), expert_frequency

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

    def _compute_experts_with_scattermoe(
        self,
        x: torch.Tensor,
        router_weights: torch.Tensor,
        sorted_expert_idxs: torch.Tensor,
        sorted_scattered_idxs: torch.Tensor,
        expert_frequency: torch.Tensor,
    ) -> torch.Tensor:
        """the experts with the ScatterMoE kernels: the up projection reads the tokens where they are and writes them
        grouped by expert, the down projection weights the outputs of every token's experts by the router and sums
        them"""

        assert is_triton_available(), "ScatterMoE needs triton"
        assert (
            not self.config.up_projection.bias and not self.config.down_projection.bias
        ), "ScatterMoE doesn't support the biases of the experts"

        with torch.no_grad():
            # where the tokens of every expert end in the grouped order
            expert_offsets = expert_frequency.cumsum(-1, dtype=torch.int32)

        x = up_projection_experts(
            x=x,
            expert_weights=self.up_projection.weight.permute(0, 2, 1),
            k=self.top_k,
            sorted_expert_idxs=sorted_expert_idxs,
            sorted_scattered_idxs=sorted_scattered_idxs,
            expert_offsets=expert_offsets,
        )
        x = self.activation(x)
        x = down_projection_experts(
            x=x,
            expert_weights=self.down_projection.weight.permute(0, 2, 1),
            k=1,
            sorted_expert_idxs=sorted_expert_idxs,
            sorted_scattered_idxs=sorted_scattered_idxs,
            expert_offsets=expert_offsets,
            router_weights=router_weights,
        )

        return x

    def _compute_experts_with_mega_moe(
        self, x: torch.Tensor, router_weights: torch.Tensor, selected_experts: torch.Tensor
    ) -> torch.Tensor:
        """the experts with Primus-Turbo's MegaMoE kernels (AMD MI355X): one kernel sends the tokens to their experts
        and runs the up projection, another runs the down projection and sums the outputs of every token's experts
        weighted by the router. The rank holds all the experts, so the tokens stay on the rank"""

        assert is_primus_turbo_available(), "MegaMoE needs primus_turbo"
        assert isinstance(self.config.activation, GLU.Config) and isinstance(
            self.config.activation.activation, SiLU.Config
        ), "MegaMoE needs experts with a SwiGLU"
        assert (
            not self.config.up_projection.bias and not self.config.down_projection.bias
        ), "MegaMoE doesn't support the biases of the experts"

        # the GLU reads the gate from the even outputs of the up projection and the up from the odd ones, MegaMoE
        # reads the gate from the first half and the up from the second half
        up_projection_weight = self.up_projection.weight
        up_projection_weight = torch.cat([up_projection_weight[:, ::2], up_projection_weight[:, 1::2]], dim=1)

        return fused_mega_moe(
            _get_mega_moe_group(),
            x,
            selected_experts,
            router_weights,
            up_projection_weight,
            self.down_projection.weight,
            # without the clamp of the gate and the up projection, which is MegaMoE's default
            activation=GLUActivation.swiglu(),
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

    def _compute_switch_loss_and_z_loss(
        self, logits: torch.Tensor, probs: torch.Tensor, expert_frequency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = logits.view(-1, logits.size(-1))
        probs = probs.view(-1, probs.size(-1))

        num_experts = logits.size(1)
        acc_probs = probs.float().sum(0)

        global_expert_frequency = expert_frequency
        if ProcessGroupManager.is_initialized() and ProcessGroupManager.get_data_parallel_world_size() > 1:
            global_expert_frequency = all_reduce(
                expert_frequency, reduceOp="sum", group=ProcessGroupManager.get_data_parallel_group()
            )

        normalized_acc_probs = F.normalize(acc_probs, p=1, dim=0)
        normalied_expert_frequency = F.normalize(global_expert_frequency.float(), p=1, dim=0)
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
