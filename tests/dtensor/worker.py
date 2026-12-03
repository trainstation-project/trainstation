"""Run under torchrun by test.py: the transformer trained with every tensor a DTensor (the parameters on the data
parallel mesh, the activations sharded on the batch) must match a single process run on the whole batch."""

import copy
import gc
import os
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

import trainstation.distributed
from tests.utils import get_toy_transformer_config
from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.distributed import (
    distribute_batch,
    reduce_gradients,
    wrap_model_container_for_distributed_training,
)
from trainstation.modeling_utils import (
    CausalLMOutputWithPast,
    MoE,
    Transformer,
    get_autoregressive_language_modeling_loss,
    get_global_num_tokens,
)
from trainstation.parallel import ProcessGroupManager


_VOCAB_SIZE = 16
_HIDDEN_SIZE = 16

zero_stage = int(os.environ["ZERO_STAGE"])
mlp_type = os.environ["MLP_TYPE"]

ProcessGroupManager(zero_stage=zero_stage)
rank = ProcessGroupManager.get_data_parallel_rank()
world_size = ProcessGroupManager.get_data_parallel_world_size()

config = get_toy_transformer_config(_VOCAB_SIZE, hidden_size=_HIDDEN_SIZE)
config.pop("model_type")

if mlp_type == "MoE":
    block = dict(config["blocks"][0])
    block["mlp_block"] = {
        "mlp_type": "MoE",
        "router": {"in_features": _HIDDEN_SIZE, "out_features": 4, "bias": False},
        "up_projection": {"num_experts": 4, "in_features": _HIDDEN_SIZE, "out_features": 2 * _HIDDEN_SIZE},
        "down_projection": {"num_experts": 4, "in_features": _HIDDEN_SIZE, "out_features": _HIDDEN_SIZE},
        "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        "num_experts_per_tok": 2,
    }
    config["blocks"] = [block, block]

torch.manual_seed(0)
model = Transformer.Config(**config)()
reference = copy.deepcopy(model)

args = TrainingArgs(
    model_args={"pretrained_config": {"model_type": "transformer"}},
    optimizer_args={"param_groups": [{"name": "normal", "patterns": ["*"]}]},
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
(model,) = wrap_model_container_for_distributed_training(args, ModelContainer([model]))

for name, parameter in model.named_parameters():
    assert isinstance(parameter, DTensor), name

# the MoE's activation runs on every rank's own tokens (inside the MoE's local map)
local_modules = {
    id(activation)
    for module in model.modules()
    if isinstance(module, MoE)
    for activation in module.activation.modules()
}
non_dtensor_outputs = []


def _check_outputs(module: nn.Module, inputs: tuple, output) -> None:
    if id(module) in local_modules:
        return

    if isinstance(output, CausalLMOutputWithPast):
        output = (output.logits, output.last_hidden_state)
    elif not isinstance(output, (tuple, list)):
        output = (output,)

    for tensor in output:
        if isinstance(tensor, torch.Tensor) and not isinstance(tensor, DTensor):
            non_dtensor_outputs.append(type(module).__name__)


for module in model.modules():
    module.register_forward_hook(_check_outputs)

torch.manual_seed(1)
input_ids = torch.randint(0, _VOCAB_SIZE, (2 * world_size, 6))
labels = torch.randint(0, _VOCAB_SIZE, (2 * world_size, 6))

# every rank's 2 sequences as one batch
distributed_input_ids, distributed_labels = distribute_batch(
    input_ids[2 * rank : 2 * rank + 2], labels[2 * rank : 2 * rank + 2]
)

# every parameter gathered in forward, to check it is freed after forward with ZeRO-3
gathered_parameters = []
gather_parameter = trainstation.distributed._gather_parameter


def _record_gathered_parameter(*args, **kwargs):
    gathered = gather_parameter(*args, **kwargs)
    gathered_parameters.append(weakref.ref(gathered._local_tensor))
    return gathered


trainstation.distributed._gather_parameter = _record_gathered_parameter

# the loss applies the LM head after the model's forward
output = model(distributed_input_ids, compute_logits=False)
loss = get_autoregressive_language_modeling_loss(
    output.last_hidden_state,
    model.get_lm_head_weight(),
    distributed_labels,
    1 / get_global_num_tokens([distributed_labels]),
)
loss = loss + output.extra_metrics.aggregate_loss()

if zero_stage == 3:
    gc.collect()
    alive = sum(gathered() is not None for gathered in gathered_parameters)
    assert len(gathered_parameters) > 0 and alive == 0, f"{alive} of {len(gathered_parameters)} gathered alive"

loss.backward()
reduce_gradients(ModelContainer([model]))

assert non_dtensor_outputs == [], f"outputs that aren't DTensors: {non_dtensor_outputs}"

# the reference uses the logits of all the tokens
reference_output = reference(input_ids)
reference_loss = (
    F.cross_entropy(reference_output.logits.flatten(0, 1), labels.flatten(), reduction="sum") / labels.numel()
)
reference_loss = reference_loss + reference_output.extra_metrics.aggregate_loss()
reference_loss.backward()

torch.testing.assert_close(loss.full_tensor(), reference_loss)
torch.testing.assert_close(output.last_hidden_state.full_tensor(), reference_output.last_hidden_state)

for (name, parameter), reference_parameter in zip(model.named_parameters(), reference.parameters()):
    # the gradients have the placements of their (replicated or sharded) parameters
    assert parameter.grad.placements == parameter.placements, name
    torch.testing.assert_close(
        parameter.grad.full_tensor(), reference_parameter.grad, msg=f"gradient mismatch for {name}"
    )

ProcessGroupManager.destroy_process_groups()
