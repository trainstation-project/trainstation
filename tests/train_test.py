import math
import os
import re
import socket
import subprocess
import sys

import pytest
import torch
import yaml
from torch.utils.cpp_extension import is_ninja_available

from tests.utils import get_toy_transformer_config
from trainstation.arguments import OptimizerArgs, TrainingArgs
from trainstation.containers import ModelContainer
from trainstation.data.megatron import MMapIndexedDatasetBuilder, get_bin_path, get_idx_path
from trainstation.enums import LRDecaySchedule
from trainstation.logging_utils import MetricsTrackingDict
from trainstation.modeling_utils import (
    Transformer,
    get_autoregressive_language_modeling_loss,
    get_input_ids_and_labels,
    get_model_container,
)
from trainstation.optimization import (
    get_learning_rate,
    get_optimizer_container,
    get_scheduler_container,
)
from trainstation.optimization.lr_scheduler import CosineScheduler
from trainstation.parallel import ProcessGroupManager
from trainstation.utils import load_yaml


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_VOCAB_SIZE = 16

# loss


def test_input_ids_and_labels_are_shifted_by_one() -> None:
    input_ids, labels = get_input_ids_and_labels({"text": torch.arange(10).view(2, 5).int()})

    assert input_ids.dtype == labels.dtype == torch.long
    assert input_ids.tolist() == [[0, 1, 2, 3], [5, 6, 7, 8]]
    assert labels.tolist() == [[1, 2, 3, 4], [6, 7, 8, 9]]


def test_loss_is_summed_and_scaled_by_lm_loss_multiplier() -> None:
    hidden_states = torch.randn(2, 4, 8)
    lm_head_weight = torch.randn(_VOCAB_SIZE, 8)
    labels = torch.randint(0, _VOCAB_SIZE, (2, 4))

    summed = get_autoregressive_language_modeling_loss(hidden_states, lm_head_weight, labels)
    mean = get_autoregressive_language_modeling_loss(hidden_states, lm_head_weight, labels, lm_loss_multiplier=1 / 8)

    logits = torch.nn.functional.linear(hidden_states, lm_head_weight)

    assert summed.dim() == 0
    assert summed.item() == pytest.approx(
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").item()
    )
    assert mean.item() == pytest.approx(summed.item() / 8)


def test_uniform_logits_give_log_vocab_size_loss() -> None:
    # a zero LM head gives the same logit to every token
    loss = get_autoregressive_language_modeling_loss(
        torch.randn(1, 3, 8),
        torch.zeros(_VOCAB_SIZE, 8),
        torch.zeros(1, 3, dtype=torch.long),
        lm_loss_multiplier=1 / 3,
    )

    assert loss.item() == pytest.approx(math.log(_VOCAB_SIZE))


def test_get_model_container_only_supports_transformer() -> None:
    config = _training_config("unused")

    (model,) = get_model_container(TrainingArgs(**config))
    assert isinstance(model, Transformer)
    assert model(torch.randint(0, _VOCAB_SIZE, (2, 5))).logits.shape == (2, 5, _VOCAB_SIZE)

    config["model_args"]["pretrained_config"] = {"model_type": "gpt_base"}
    with pytest.raises(AssertionError, match="only model_type = transformer is supported"):
        get_model_container(TrainingArgs(**config))


# lr scheduler factory


def _optimizers(num_models: int = 2):
    optimizer_args = OptimizerArgs(
        config={"type": "AdamW", "lr": 1.0}, param_groups=[{"name": "normal", "patterns": ["*"]}]
    )
    return get_optimizer_container(
        [optimizer_args], ModelContainer([torch.nn.Linear(2, 2) for _ in range(num_models)])
    )


def _scheduler_kwargs(**overrides) -> dict:
    kwargs = dict(
        num_warmup_steps=2,
        num_constant_steps=0,
        num_decay_steps=None,
        num_training_steps=10,
        lr_decay_style=LRDecaySchedule.cosine,
        lr_decay_factor=0.1,
        extra_lr_scheduler_args={},
    )
    kwargs.update(overrides)
    return kwargs


def test_get_scheduler_container_creates_one_scheduler_per_optimizer() -> None:
    optimizers = _optimizers()
    schedulers = get_scheduler_container(optimizer_container=optimizers, **_scheduler_kwargs())

    assert len(schedulers) == len(optimizers)
    assert all(isinstance(scheduler, CosineScheduler) for scheduler in schedulers)
    assert [scheduler.optimizer for scheduler in schedulers] == list(optimizers)

    assert get_learning_rate(schedulers) == 0
    optimizers.step()
    schedulers.step()
    assert get_learning_rate(schedulers) == pytest.approx(0.5)


def test_get_scheduler_container_rejects_unknown_schedule() -> None:
    with pytest.raises(ValueError, match="invalid lr_decay_style"):
        get_scheduler_container(optimizer_container=_optimizers(), **_scheduler_kwargs(lr_decay_style="step"))


# metrics tracking


def test_metrics_tracking_dict() -> None:
    tracker = MetricsTrackingDict({}) + {"loss": 2.0} + MetricsTrackingDict({"loss": 4.0, "grad_norm": 1.0})
    assert tracker.get_dict() == {"loss": 6.0, "grad_norm": 1.0}

    tracker = tracker / 2
    assert tracker.get_dict() == {"loss": 3.0, "grad_norm": 0.5}


def test_metrics_tracking_dict_all_reduce_is_a_no_op_without_data_parallel() -> None:
    tracker = MetricsTrackingDict({"loss": torch.tensor(2.0)})

    with ProcessGroupManager.set_dummy_data_parallel_world_size(1):
        assert tracker.all_reduce() is tracker

    assert tracker["loss"] == 2


# end to end


def _training_config(tmp_path, **training_parameters) -> dict:
    return {
        "model_args": {"pretrained_config": get_toy_transformer_config(_VOCAB_SIZE)},
        "optimizer_args": {
            "config": {"type": "AdamW", "lr": 1e-2},
            "param_groups": [{"name": "normal", "patterns": ["*"]}],
        },
        "lr_scheduler_args": {"num_warmup_steps": 2, "lr_decay_style": "cosine"},
        "datasets": [
            {
                "class_name": "MegatronDataset",
                "class_args": {
                    "data_path": [f"{tmp_path}/dataset"],
                    "split": "98,1,1",
                    "sequence_length": 8,
                    "eval_steps": 2,
                    "data_cache_path": f"{tmp_path}/cache",
                    "num_workers": 0,
                },
            }
        ],
        "save_args": {"save_path": f"{tmp_path}/checkpoints", "save_interval": 1000},
        "training_parameters": {
            "num_training_steps": 40,
            "eval_interval": 20,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 2,
            **training_parameters,
        },
        "logging_args": {"log_interval": 10, "track_model_statistics": True},
    }


def _build_dataset(prefix: str, num_documents: int = 500) -> None:
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix))
    for _ in range(num_documents):
        # a fixed sequence, so the next token is fully determined by the current one
        builder.add_item(torch.arange(_VOCAB_SIZE))
        builder.end_document()
    builder.finalize(get_idx_path(prefix))


def _run_pretraining(tmp_path, nproc: int, config: dict | None = None) -> str:
    _build_dataset(f"{tmp_path}/dataset")

    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(_training_config(tmp_path) if config is None else config))

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(port),
        "--nproc_per_node",
        str(nproc),
        "-m",
        "trainstation.train",
        "--config",
        str(config_path),
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=600)
    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    return output


def _get_losses(output: str, split: str) -> list[float]:
    return [float(loss) for loss in re.findall(rf"{split}-loss = ([\d.]+)", output)]


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
@pytest.mark.parametrize("nproc", [1, 2])
def test_pretraining_reduces_loss(tmp_path, nproc: int) -> None:
    output = _run_pretraining(tmp_path, nproc)

    train_losses = _get_losses(output, "train")
    val_losses = _get_losses(output, "val")
    test_losses = _get_losses(output, "test")

    # logged every 10 of 40 steps, validated before training, every 20 steps and at the end (step 40 once)
    assert len(train_losses) == 4
    assert len(val_losses) == 3
    assert len(test_losses) == 1

    assert train_losses[-1] < train_losses[0] / 2
    assert val_losses[-1] < val_losses[0] / 2

    # the throughput is logged with every training loss (MFU and memory need a known accelerator, not the CPU)
    assert len(re.findall(r"tps = [\d,]+, tflops = [\d,.]+", output)) == 4
    assert len(re.findall(r"step_time \(sec\) = [\d.]+", output)) == 4


_DISTRIBUTED_VARIANTS = {
    "stage-0": {"distributed_args": {"stage": 0}},
    "stage-2": {"distributed_args": {"stage": 2}},
    "bf16": {"mixed_precision_args": {"dtype": "bf16"}, "distributed_args": {"communication_dtype": "fp32"}},
    "torch-compile": {"distributed_args": {"torch_compile": True}},
    "efficient-initialization": {"model_args": {"efficient_initialization": True}},
    "activation-checkpointing": {"distributed_args": {"activation_checkpointing_method": "block"}},
    "selective-activation-checkpointing": {"distributed_args": {"activation_checkpointing_method": "selective"}},
    # falls back to eager without NVIDIA GPUs (zeroes the gradients in place and reduces them every micro batch)
    "cuda-graphs": {"distributed_args": {"cuda_graphs": True}},
    "selective-activation-checkpointing-torch-compile": {
        "distributed_args": {"activation_checkpointing_method": "selective", "torch_compile": True}
    },
    "cpu-offload": {"distributed_args": {"cpu_offload": True}},
}


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
@pytest.mark.parametrize("variant", _DISTRIBUTED_VARIANTS.keys())
def test_pretraining_with_distributed_args(tmp_path, variant: str) -> None:
    config = _training_config(tmp_path)
    for key, value in _DISTRIBUTED_VARIANTS[variant].items():
        config.setdefault(key, {}).update(value)

    output = _run_pretraining(tmp_path, nproc=2, config=config)

    train_losses = _get_losses(output, "train")
    val_losses = _get_losses(output, "val")

    assert train_losses[-1] < train_losses[0] / 2
    assert val_losses[-1] < val_losses[0] / 2


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_example_config_trains(tmp_path) -> None:
    # the example config as is, only shrunk to a toy dataset and model so it runs quickly
    config = load_yaml(os.path.join(REPO_ROOT, "configs", "pretraining-examples", "transformer.yml"))
    toy_config = _training_config(tmp_path)

    config["datasets"] = toy_config["datasets"]
    config["model_args"]["pretrained_config"] = toy_config["model_args"]["pretrained_config"]
    config["training_parameters"].update(toy_config["training_parameters"])
    config["optimizer_args"]["config"]["lr"] = toy_config["optimizer_args"]["config"]["lr"]
    config["lr_scheduler_args"] = toy_config["lr_scheduler_args"]
    config["save_args"] = toy_config["save_args"]

    output = _run_pretraining(tmp_path, nproc=2, config=config)

    assert "using torch compile" in output
    assert _get_losses(output, "val")[-1] < _get_losses(output, "val")[0] / 2
