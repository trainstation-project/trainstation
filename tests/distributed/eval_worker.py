"""Run under torchrun by test.py: evaluating a sharded model leaves every parameter sharded. The root FSDP unit isn't
resharded after forward and the evaluation has no backward, a captured training step replays without FSDP's
bookkeeping, so a unit left gathered would stay gathered for the rest of training."""

import os

import torch
from torch.distributed.tensor import DTensor

from tests.helpers import get_toy_transformer_config
from trainstation.arguments import TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.distributed import wrap_model_container_for_distributed_training
from trainstation.eval import evaluate
from trainstation.logging_utils import ExperimentsTracker
from trainstation.modeling_utils import Transformer
from trainstation.parallel import ProcessGroupManager


_VOCAB_SIZE = 16


class _Dataloader:
    """a single batch of a single dataset"""

    def reset(self) -> None:
        pass

    def __iter__(self):
        yield {
            "text": torch.randint(0, _VOCAB_SIZE, (2, 7)),
            "is_padding": torch.zeros(2, dtype=torch.bool),
            "dataset_id": torch.zeros(2, dtype=torch.long),
        }


zero_stage = int(os.environ["ZERO_STAGE"])
tie_lm_head = os.environ["TIE_LM_HEAD"] == "1"
ProcessGroupManager(zero_stage=zero_stage)

config = get_toy_transformer_config(vocab_size=_VOCAB_SIZE)
config.pop("model_type")
if not tie_lm_head:
    config["lm_head"] = config["embedding"]

torch.manual_seed(0)
model = Transformer.Config(**config)()

args = TrainingArgs(
    model_args={"pretrained_config": {"model_type": "transformer"}},
    optimizer_args={"name": "normal", "patterns": ["*"], "config": {"type": "Adam", "lr": 1e-5}},
    dataset={"train_data_path": ["unused"], "sequence_length": 6},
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

evaluate(
    val_dataloaders=[_Dataloader()],
    groups=[("dataset", ["dataset"])],
    model_container=model_container,
    global_step=1,
    global_step_in_tokens=12,
    global_step_in_model_flops=1e6,
    global_step_in_hardware_flops=1.5e6,
    experiments_tracker=ExperimentsTracker(None, None),
    context="val",
    torch_compile=False,
)

for name, param in model_container[0].named_parameters():
    assert isinstance(param, DTensor), f"{name} is left gathered after the evaluation"

ProcessGroupManager.destroy_process_groups()
