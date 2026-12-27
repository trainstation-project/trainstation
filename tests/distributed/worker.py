"""Run under torchrun by test.py: with unequal trained token counts on the data parallel ranks, the sharded
gradients (and the gradient norm) must match a single process run on the whole batch."""

import copy
import os

import torch
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from tests.helpers import get_toy_transformer_config
from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.distributed import wrap_model_container_for_distributed_training
from trainstation.modeling_utils import (
    IGNORE_INDEX,
    Transformer,
    get_autoregressive_language_modeling_loss,
    get_global_num_tokens,
)
from trainstation.parallel import ProcessGroupManager
from trainstation.train_utils import clip_grad_norm_


_VOCAB_SIZE = 16

zero_stage = int(os.environ["ZERO_STAGE"])
tie_lm_head = os.environ["TIE_LM_HEAD"] == "1"
ProcessGroupManager(zero_stage=zero_stage)
rank = ProcessGroupManager.get_data_parallel_rank()
world_size = ProcessGroupManager.get_data_parallel_world_size()

config = get_toy_transformer_config(vocab_size=_VOCAB_SIZE)
config.pop("model_type")
if not tie_lm_head:
    config["lm_head"] = config["embedding"]

torch.manual_seed(0)
model = Transformer.Config(**config)()
reference = copy.deepcopy(model)

# 2 sequences per rank, rank 0 trains on 2 tokens while the other ranks train on every token
input_ids = torch.randint(0, _VOCAB_SIZE, (2 * world_size, 6))
labels = torch.randint(0, _VOCAB_SIZE, (2 * world_size, 6))
labels[:2].view(-1)[2:] = IGNORE_INDEX

args = TrainingArgs(
    model_args={"pretrained_config": {"model_type": "transformer"}},
    optimizer_args={"name": "normal", "patterns": ["*"], "config": {"type": "AdamW", "lr": 1e-5}},
    dataset={"train_data_path": ["unused"], "sequence_length": 8},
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

# gradients are reduced in fp32 by default and fp32 side inputs of the sharded modules (like the RoPE cos / sin) are
# never cast to the param dtype
for module in model_container[0].modules():
    if isinstance(module, FSDPModule):
        mp_policy = module._get_fsdp_state()._mp_policy
        assert mp_policy.reduce_dtype == torch.float32
        assert not mp_policy.cast_forward_inputs

local_input_ids, local_labels = input_ids[2 * rank : 2 * rank + 2], labels[2 * rank : 2 * rank + 2]
lm_loss_multiplier = 1 / get_global_num_tokens([local_labels])

# the loss applies the LM head after the model's forward, the LM head's weight is still gathered then
output = model_container[0](local_input_ids, compute_logits=False)
get_autoregressive_language_modeling_loss(
    output.last_hidden_state, model_container[0].get_lm_head_weight(), local_labels, lm_loss_multiplier
).backward()
grad_norm = clip_grad_norm_(model_container, None)

# the reference uses the logits of all the tokens
reference_loss = (
    F.cross_entropy(
        reference(input_ids).logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX, reduction="sum"
    )
    / (labels != IGNORE_INDEX).sum()
)
reference_loss.backward()
reference_grad_norm = torch.nn.utils.get_total_norm([param.grad for param in reference.parameters()])

for (name, param), reference_param in zip(model_container[0].named_parameters(), reference.parameters()):
    grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
    torch.testing.assert_close(grad, reference_param.grad, msg=f"gradient mismatch for {name}")

torch.testing.assert_close(grad_norm, reference_grad_norm)

ProcessGroupManager.destroy_process_groups()
