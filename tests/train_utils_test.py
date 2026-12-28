import math
import re

import pytest
import torch
import torch.nn as nn

from tests.arguments_test import _training_config
from tests.helpers import get_toy_transformer_config
from trainstation import train_utils
from trainstation.arguments import TrainingArgs
from trainstation.constants import (
    EXTRA_METRICS,
    GRAD_NORM,
    HARDWARE_FLOPS,
    LEARNING_RATE,
    MEMORY,
    MODEL_FLOPS,
    PARAM_NORM,
    THROUGHPUT,
    TOKENS,
    TRAIN,
)
from trainstation.containers import ModelContainer
from trainstation.logging_utils import MetricsTrackingDict
from trainstation.modeling_utils import Transformer
from trainstation.parallel import ProcessGroupManager
from trainstation.train_utils import (
    clip_grad_norm_,
    get_num_flops_per_step,
    move_metrics_to_cpu,
    normalize_per_accelerator_per_second,
)


class _Tracker:
    def __init__(self) -> None:
        self.tracked = {}

    def track(self, values: dict, step: int) -> None:
        self.tracked = values


def test_track_metrics_prints_the_headline_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = []
    monkeypatch.setattr(train_utils, "log_metrics", lambda level, message: messages.append(message))

    experiments_tracker = _Tracker()
    throughput = {
        "tps": 57591.4,
        "model_tflops": 1113.56,
        "hardware_tflops": 1240.31,
        "mfu (%)": 49.49,
        "hfu (%)": 55.12,
        "billion_tokens_per_day": 159.2,
        "step_time (sec)": 2.2758,
        "data_loading (sec)": 0.01,
        "data_loading (%)": 0.44,
    }
    memory = {
        "max_active(GiB)": 180.0,
        "max_active(%)": 67.2,
        "max_reserved(GiB)": 195.05,
        "max_reserved(%)": 72.87,
        "num_alloc_retries": 0,
        "num_ooms": 0,
    }

    train_utils.track_metrics(
        global_step=10,
        global_step_in_tokens=1000,
        experiments_tracker=experiments_tracker,
        metrics_trackers=[
            (
                MetricsTrackingDict(
                    {
                        "loss": 7.5,
                        "lm_loss": 7.25,
                        LEARNING_RATE: 3e-4,
                        TOKENS: 1000,
                        MODEL_FLOPS: 6.4e18,
                        HARDWARE_FLOPS: 7.2e18,
                    }
                ),
                TRAIN,
            ),
            (
                MetricsTrackingDict(
                    {
                        "moe_z_loss": 3.0,
                        "moe_z_loss/layer-0": 1.0,
                        "moe_router_aux_loss": 2.0,
                        "moe_expert_frequency/layer-0": torch.tensor([3.0, 5.0]),
                    }
                ),
                EXTRA_METRICS,
            ),
            (MetricsTrackingDict({"norm": 1.0}), PARAM_NORM),
            (MetricsTrackingDict({"norm": 2.0}), GRAD_NORM),
            (MetricsTrackingDict(throughput), THROUGHPUT),
            (MetricsTrackingDict(memory), MEMORY),
        ],
    )

    # everything is tracked
    assert experiments_tracker.tracked["throughput/data_loading (%)"] == 0.44
    assert experiments_tracker.tracked["memory/num_ooms"] == 0
    assert experiments_tracker.tracked["extra_metrics/moe_z_loss"] == 3.0
    assert experiments_tracker.tracked["train/model_flops"] == 6.4e18
    assert experiments_tracker.tracked["train/hardware_flops"] == 7.2e18

    # only the headline metrics are printed
    message = re.sub(r"\x1b\[[0-9;]*m", "", messages[0])
    assert "train-loss = 7.5000" in message
    assert "train-lm_loss = 7.2500" in message
    # the MoE losses summed across the layers, not the metrics of every layer
    assert "extra_metrics-moe_z_loss = 3.0000" in message
    assert "extra_metrics-moe_router_aux_loss = 2.0000" in message
    assert "moe_z_loss/layer-0" not in message and "moe_expert_frequency" not in message
    assert "memory = 195.05GiB (72.87%)" in message
    assert "tps = 57,591" in message
    assert "model_tflops = 1,113.56" in message
    assert "hardware_tflops = 1,240.31" in message
    assert "mfu (%) = 49.49" in message
    assert "hfu (%) = 55.12" in message
    assert "step_time (sec) = 2.2758" in message
    assert "billion_tokens_per_day" not in message and "max_active" not in message
    # the FLOPs of the training so far, without the context
    assert "model_flops = 6.40e+18" in message and "hardware_flops = 7.20e+18" in message
    assert "train-model_flops" not in message and "train-hardware_flops" not in message
    assert "train-tokens" not in message


def _models_with_grads(grads: list[list[float]]) -> ModelContainer:
    models = []
    for grad in grads:
        model = nn.Linear(len(grad), 1, bias=False)
        model.weight.grad = torch.tensor([grad])
        models.append(model)

    return ModelContainer(models)


@pytest.mark.parametrize("max_norm,expected_scale", [(None, 1), (100, 1), (2.5, 0.5)])
def test_clip_grad_norm_uses_a_single_norm_for_every_model(max_norm: float | None, expected_scale: float) -> None:
    # every model (pipeline chunk) gets the same clipping coefficient from the global norm of 5
    model_container = _models_with_grads([[3.0], [4.0]])

    with ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1):
        grad_norm = clip_grad_norm_(model_container, max_norm)

    assert grad_norm.item() == pytest.approx(5)
    assert model_container[0].weight.grad.item() == pytest.approx(3 * expected_scale, rel=1e-5)
    assert model_container[1].weight.grad.item() == pytest.approx(4 * expected_scale, rel=1e-5)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf])
def test_clip_grad_norm_fails_on_non_finite_gradients(bad_value: float) -> None:
    model_container = _models_with_grads([[1.0, bad_value]])

    with ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1):
        with pytest.raises(RuntimeError, match="the gradient norm is not finite"):
            clip_grad_norm_(model_container, 1.0)


@pytest.mark.parametrize(
    "activation_checkpointing_method,activation_checkpointing_args,num_recomputed_blocks",
    [(None, {}, 0), ("block", {}, 3), ("block", {"num_blocks": 2}, 2), ("selective", {}, 0)],
)
def test_num_flops_per_step(
    monkeypatch: pytest.MonkeyPatch,
    activation_checkpointing_method: str | None,
    activation_checkpointing_args: dict,
    num_recomputed_blocks: int,
) -> None:
    # the optimizers' FLOPs of the model container (like Muon's Newton-Schulz iterations)
    model_container = object()
    monkeypatch.setattr(
        train_utils,
        "get_num_optimizer_flops",
        lambda optimizer_args, container: 12 if container is model_container else None,
    )

    config = get_toy_transformer_config(vocab_size=16, num_layers=3)
    config.pop("model_type")
    model_config = Transformer.Config(**config)

    args = TrainingArgs(
        **_training_config(
            dataset={"train_data_path": ["data_text"], "sequence_length": 8},
            training_parameters={
                "num_training_steps": 1000,
                "eval_interval": 100,
                "micro_batch_size": 4,
                "global_batch_size": 8,
            },
            distributed_args={
                "activation_checkpointing_method": activation_checkpointing_method,
                "activation_checkpointing_args": activation_checkpointing_args,
            },
        )
    )

    with ProcessGroupManager.set_dummy_pipeline_parallel_world_size(1):
        num_model_flops, num_hardware_flops, num_optimizer_flops = get_num_flops_per_step(
            args, model_config, model_container
        )

    num_forward_flops = model_config.get_num_flops(8, backward=False)
    num_backward_flops = model_config.get_num_flops(8, backward=True)
    # block checkpointing recomputes the forward of its blocks, selective checkpointing's recomputation isn't counted
    num_recomputed_flops = num_recomputed_blocks * model_config.blocks[0].get_num_flops(8, backward=False)

    # the model FLOPs count the backward as twice the forward, the flash attention's backward is 5 / 2 of its forward
    assert num_model_flops == round(8 * 3 * num_forward_flops)
    # the optimizers' FLOPs are once a step (not per sequence), and only in the hardware FLOPs
    assert num_hardware_flops == round(8 * (num_forward_flops + num_backward_flops + num_recomputed_flops)) + 12
    assert num_optimizer_flops == 12
    # FLOPs are counts
    assert all(type(flops) is int for flops in [num_model_flops, num_hardware_flops, num_optimizer_flops])
    assert num_hardware_flops > num_model_flops


def test_normalize_per_accelerator_per_second() -> None:
    # 8,000 tokens in a 2 second step on 4 accelerators
    assert normalize_per_accelerator_per_second(8000, step_time=2, num_accelerators=4) == 1000


def test_move_metrics_to_cpu_copies_every_tensor_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # every value read on its own is a synchronization, the values are copied to the CPU together
    num_copies = []
    cpu = torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda tensor, *args, **kwargs: num_copies.append(1) or cpu(tensor))

    train = MetricsTrackingDict({"loss": torch.tensor(2.5), "lm_loss": torch.tensor(2.25, dtype=torch.bfloat16)})
    extra = MetricsTrackingDict(
        {"moe_expert_frequency/layer-0": torch.tensor([3, 5], dtype=torch.int64), "learning_rate": 3e-4}
    )
    move_metrics_to_cpu([(train, TRAIN), (extra, EXTRA_METRICS)])

    # a single copy of every tensor (of a device)
    assert len(num_copies) == 1

    # a scalar is a Python number, the other tensors are CPU tensors of their dtype, the other values are unchanged
    assert train.get_dict() == {"loss": 2.5, "lm_loss": 2.25}
    assert type(train["loss"]) is float and type(train["lm_loss"]) is float
    assert extra["moe_expert_frequency/layer-0"].device.type == "cpu"
    assert extra["moe_expert_frequency/layer-0"].dtype == torch.int64
    assert extra["moe_expert_frequency/layer-0"].tolist() == [3, 5]
    assert extra["learning_rate"] == 3e-4


def test_move_metrics_to_cpu_without_tensors() -> None:
    train = MetricsTrackingDict({"loss": 2.5})
    move_metrics_to_cpu([(train, TRAIN), (MetricsTrackingDict({}), EXTRA_METRICS)])
    assert train.get_dict() == {"loss": 2.5}
