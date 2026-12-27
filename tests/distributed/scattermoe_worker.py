"""Run under torchrun by test.py: ScatterMoE with FSDP on 2 GPUs matches the default experts in a single process on
the whole batch, router losses included"""

import copy
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

import trainstation.modeling_utils.mlp_blocks.moe as moe_module
from tests.helpers import get_toy_transformer_config
from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.distributed import wrap_model_container_for_distributed_training
from trainstation.kernels import Kernel, enable_kernels
from trainstation.metrics import reset_extra_metrics
from trainstation.modeling_utils import Transformer, get_autoregressive_language_modeling_loss, get_global_num_tokens
from trainstation.parallel import ProcessGroupManager


_VOCAB_SIZE = 16
_HIDDEN_SIZE = 64
_NUM_EXPERTS = 8

zero_stage = int(os.environ["ZERO_STAGE"])
ProcessGroupManager(zero_stage=zero_stage)
rank = ProcessGroupManager.get_data_parallel_rank()
world_size = ProcessGroupManager.get_data_parallel_world_size()
torch.set_float32_matmul_precision("highest")

config = get_toy_transformer_config(vocab_size=_VOCAB_SIZE, hidden_size=_HIDDEN_SIZE)
config.pop("model_type")
block = dict(config["blocks"][0])
block["mlp_block"] = {
    "type": "MoE",
    "router": {"in_features": _HIDDEN_SIZE, "out_features": _NUM_EXPERTS, "bias": False},
    "up_projection": {"num_experts": _NUM_EXPERTS, "in_features": _HIDDEN_SIZE, "out_features": 64, "bias": False},
    "down_projection": {"num_experts": _NUM_EXPERTS, "in_features": 32, "out_features": _HIDDEN_SIZE, "bias": False},
    "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
    "num_experts_per_tok": 2,
    "load_balancer": {"type": "SwitchLossLoadBalancer", "coefficient": 1},
    "z_loss_coefficient": 0.1,
}
config["blocks"] = [block] * 2

torch.manual_seed(0)
model = Transformer.Config(**config)()
reference = copy.deepcopy(model).cuda()

input_ids = torch.randint(0, _VOCAB_SIZE, (2 * world_size, 24), device="cuda")
labels = torch.randint(0, _VOCAB_SIZE, (2 * world_size, 24), device="cuda")

args = TrainingArgs(
    model_args={"pretrained_config": {"model_type": "transformer"}},
    optimizer_args={"name": "normal", "patterns": ["*"], "config": {"type": "AdamW", "lr": 1e-5}},
    datasets=[{"class_name": "MegatronDataset"}],
    save_args={"save_path": "unused", "save_interval": 1},
    training_parameters={
        "num_training_steps": 1,
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "eval_interval": 1,
    },
    distributed_args={"stage": zero_stage},
)
model_container = wrap_model_container_for_distributed_training(args, ModelContainer([model]))

local_input_ids, local_labels = input_ids[2 * rank : 2 * rank + 2], labels[2 * rank : 2 * rank + 2]
lm_loss_multiplier = 1 / get_global_num_tokens([local_labels])

expert_frequencies = []
num_scattermoe_calls = 0
all_reduce, scattermoe = moe_module.all_reduce, moe_module.scattermoe


def _recording_all_reduce(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    output = all_reduce(tensor, *args, **kwargs)
    expert_frequencies.append((tensor, output))
    return output


def _counting_scattermoe(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    global num_scattermoe_calls
    num_scattermoe_calls += 1
    return scattermoe(*args, **kwargs)


# the router losses are means over the tokens of a rank, FSDP sums the gradients over the ranks
with enable_kernels([Kernel.scattermoe]):
    moe_module.all_reduce, moe_module.scattermoe = _recording_all_reduce, _counting_scattermoe
    reset_extra_metrics()
    output = model_container[0](local_input_ids, compute_logits=False)
    loss = get_autoregressive_language_modeling_loss(
        output.last_hidden_state, model_container[0].get_lm_head_weight(), local_labels, lm_loss_multiplier
    )
    (loss + output.extra_metrics.aggregate_loss() / world_size).backward()
    moe_module.all_reduce, moe_module.scattermoe = all_reduce, scattermoe
    assert num_scattermoe_calls == 2, "every MoE layer computes its experts with ScatterMoE"

reset_extra_metrics()
reference_output = reference(input_ids)
loss = F.cross_entropy(reference_output.logits.flatten(0, 1), labels.flatten())
(loss + reference_output.extra_metrics.aggregate_loss()).backward()

assert len(expert_frequencies) == 2, "every MoE layer sums its token counts over the ranks"
for local, total in expert_frequencies:
    local_counts = [torch.empty_like(local, dtype=torch.int64) for _ in range(world_size)]
    dist.all_gather(local_counts, local.to(torch.int64), group=ProcessGroupManager.get_data_parallel_group())
    assert torch.equal(total.to(torch.int64), sum(local_counts)), (local_counts, total)
    assert total.sum().item() == input_ids.numel() * 2

for (name, param), reference_param in zip(model_container[0].named_parameters(), reference.parameters()):
    grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
    torch.testing.assert_close(grad, reference_param.grad, rtol=1e-4, atol=1e-5, msg=f"gradient mismatch for {name}")

ProcessGroupManager.destroy_process_groups()
