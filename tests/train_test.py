import math
import os
import re
import socket
import subprocess
import sys

import pytest
import torch
import yaml
from tokenizers import Tokenizer as RawTokenizer
from tokenizers.models import WordLevel
from torch.utils.cpp_extension import is_ninja_available
from transformers import PreTrainedTokenizerFast

from tests.helpers import get_toy_transformer_config
from tests.modeling_utils.transformer_test import _block_config, _get_transformer, _moe_config
from trainstation.constants import MOE_EXPERT_FREQUENCY, MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS
from trainstation.data.megatron import MMapIndexedDatasetBuilder, get_bin_path, get_idx_path
from trainstation.train import forward_backward
from trainstation.utils import load_yaml


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_VOCAB_SIZE = 16


def _training_config(tmp_path, **training_parameters) -> dict:
    return {
        "model_args": {"pretrained_config": get_toy_transformer_config(_VOCAB_SIZE)},
        "optimizer_args": {
            "config": {"type": "AdamW", "lr": 1e-2},
            "param_groups": [{"name": "normal", "patterns": ["*"]}],
        },
        "lr_scheduler_args": {"num_warmup_steps": 2, "lr_decay_style": "cosine"},
        "dataset": {
            "train_data_path": [f"{tmp_path}/dataset"],
            "val_data_path": [{"dataset": [f"{tmp_path}/dataset"]}],
            "test_data_path": [{"dataset": [f"{tmp_path}/dataset"]}],
            "sequence_length": 8,
            "data_cache_path": f"{tmp_path}/cache",
            "num_workers": 0,
        },
        "save_args": {"save_path": f"{tmp_path}/checkpoints", "save_interval": 1000},
        "training_parameters": {
            "num_training_steps": 40,
            "eval_interval": 20,
            # a val loss before training to compare with
            "eval_at_start": True,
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
    assert len(re.findall(r"tps = [\d,]+, model_tflops = [\d,.]+, hardware_tflops = [\d,.]+", output)) == 4
    assert len(re.findall(r"step_time \(sec\) = [\d.]+", output)) == 4


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_validates_before_training_only_when_asked(tmp_path) -> None:
    config = _training_config(tmp_path)
    config["training_parameters"].pop("eval_at_start")
    output = _run_pretraining(tmp_path, nproc=1, config=config)

    # every 20 of 40 steps (step 40 once), not before training
    assert len(_get_losses(output, "val")) == 2


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_tracks_the_eval_loss_per_dataloader_and_for_all(tmp_path) -> None:
    _build_dataset(f"{tmp_path}/other", num_documents=101)

    config = _training_config(tmp_path)
    # a dataloader of two datasets and a dataloader of one
    config["dataset"]["val_data_path"] = [
        {"both": [f"{tmp_path}/dataset", f"{tmp_path}/other"]},
        {"dataset": [f"{tmp_path}/dataset"]},
    ]
    output = _run_pretraining(tmp_path, nproc=2, config=config)

    # validated before training, every 20 steps and at the end: once for every dataset of a dataloader of several,
    # every dataloader and all of them
    for group_name in ["both/dataset", "both/other", "both", "dataset", "all"]:
        assert len(re.findall(rf"group_name = {group_name}, .*val-loss = [\d.]+", output)) == 3, group_name

    # the test datasets are a single dataloader, without the loss of all the dataloaders
    assert len(re.findall(r"group_name = dataset, .*test-loss = [\d.]+", output)) == 1
    assert "group_name = all, test-loss" not in output


_DISTRIBUTED_VARIANTS = {
    "stage-0": {"distributed_args": {"stage": 0}},
    "stage-2": {"distributed_args": {"stage": 2}},
    "bf16": {"mixed_precision_args": {"dtype": "bf16"}, "distributed_args": {"communication_dtype": "fp32"}},
    "torch-compile": {"kernel_args": {"torch_compile": True}},
    "efficient-initialization": {"model_args": {"efficient_initialization": True}},
    "activation-checkpointing": {"distributed_args": {"activation_checkpointing_method": "block"}},
    "selective-activation-checkpointing": {"distributed_args": {"activation_checkpointing_method": "selective"}},
    # falls back to eager without NVIDIA or AMD GPUs (zeroes the gradients in place and reduces them every micro batch)
    "graph-capture": {"kernel_args": {"graph_capture": True}},
    "selective-activation-checkpointing-torch-compile": {
        "distributed_args": {"activation_checkpointing_method": "selective"},
        "kernel_args": {"torch_compile": True},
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
    config = load_yaml(os.path.join(REPO_ROOT, "configs", "test.yml"))
    toy_config = _training_config(tmp_path)

    # its sharding over the test's 2 ranks
    config["distributed_args"]["zero_topology"]["data_parallel_sharding_world_size"] = 2

    config["dataset"] = toy_config["dataset"]
    config["model_args"]["pretrained_config"] = toy_config["model_args"]["pretrained_config"]
    config["training_parameters"].update(toy_config["training_parameters"], eval_during_training=True)
    config["optimizer_args"]["config"]["lr"] = toy_config["optimizer_args"]["config"]["lr"]
    config["lr_scheduler_args"] = toy_config["lr_scheduler_args"]
    config["save_args"] = toy_config["save_args"]

    output = _run_pretraining(tmp_path, nproc=2, config=config)

    assert "using torch compile" in output
    assert _get_losses(output, "val")[-1] < _get_losses(output, "val")[0] / 2


def _save_tokenizer(path: str) -> None:
    # a word level tokenizer of the toy vocabulary, the tokens t0 ... t9 have 2 bytes and t10 ... t15 have 3
    tokenizer = RawTokenizer(WordLevel({f"t{i}": i for i in range(_VOCAB_SIZE)}, unk_token="t0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(path)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_tracks_the_bits_per_byte_with_a_tokenizer(tmp_path) -> None:
    _save_tokenizer(f"{tmp_path}/tokenizer")
    config = _training_config(tmp_path)
    config["tokenizer_args"] = {"name": f"{tmp_path}/tokenizer"}

    output = _run_pretraining(tmp_path, nproc=1, config=config)

    val_losses = _get_losses(output, "val")
    val_bpbs = [float(bpb) for bpb in re.findall(r"val-bits-per-byte = ([\d.]+)", output)]
    assert len(val_bpbs) == len(val_losses) == 3

    # the labels are t0 ... t15 in turn, 38 bytes every 16 tokens
    for loss, bpb in zip(val_losses, val_bpbs):
        assert bpb == pytest.approx(loss / (math.log(2) * 38 / 16), rel=0.02, abs=1e-3)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_tracks_the_perplexity(tmp_path) -> None:
    output = _run_pretraining(tmp_path, nproc=1)

    val_losses = _get_losses(output, "val")
    val_perplexities = [float(perplexity) for perplexity in re.findall(r"val-perplexity = ([\d.]+)", output)]
    assert len(val_perplexities) == len(val_losses) == 3

    for loss, perplexity in zip(val_losses, val_perplexities):
        assert perplexity == pytest.approx(math.exp(loss), rel=0.02, abs=1e-3)


def test_forward_backward_returns_the_losses_and_the_moe_metrics() -> None:
    model = _get_transformer(block=_block_config(mlp_block=_moe_config()))
    input_ids = torch.randint(0, 32, (2, 6))
    labels = torch.randint(0, 32, (2, 6))

    losses, extra_metrics = forward_backward(
        input_ids, labels, lm_loss_multiplier=1 / 12, model=model, aux_loss_multiplier=0.5, torch_compile=False
    )

    # the unweighted MoE losses of every layer and their totals, the expert frequency of every layer
    num_layers = len(model.blocks)
    for prefix in [MOE_ROUTER_AUX_LOSS, MOE_Z_LOSS]:
        layer_losses = [extra_metrics[f"{prefix}/layer-{i}"] for i in range(num_layers)]
        assert torch.allclose(extra_metrics[prefix], sum(layer_losses))

    for i in range(num_layers):
        # every token is routed to 2 experts
        assert extra_metrics[f"{MOE_EXPERT_FREQUENCY}/layer-{i}"].sum() == 2 * input_ids.numel()

    assert all(value.dtype == torch.float32 and not value.requires_grad for value in extra_metrics.values())

    # the loss is the LM loss and the weighted MoE losses
    moe = model.blocks[0].mlp_block
    aux_loss = (
        moe.load_balancer.config.coefficient * extra_metrics[MOE_ROUTER_AUX_LOSS]
        + moe.config.z_loss_coefficient * extra_metrics[MOE_Z_LOSS]
    )
    assert torch.allclose(losses["loss"].float(), losses["lm_loss"].float() + 0.5 * aux_loss)
    assert all(param.grad is not None for param in model.parameters())
