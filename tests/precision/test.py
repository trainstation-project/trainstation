import math
import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from trainstation.containers import ModelContainer
from trainstation.modeling_utils import (
    IGNORE_INDEX,
    get_autoregressive_language_modeling_loss,
    get_global_num_tokens,
)
from trainstation.parallel import ProcessGroupManager
from trainstation.train_utils import clip_grad_norm_


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_global_num_tokens_skips_ignored_labels() -> None:
    labels = [torch.tensor([[1, IGNORE_INDEX, 2]]), torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3]])]

    with ProcessGroupManager.set_dummy_data_parallel_world_size(1):
        assert get_global_num_tokens(labels) == 3


def test_loss_skips_ignored_labels() -> None:
    hidden_states = torch.randn(1, 3, 4)
    lm_head_weight = torch.randn(5, 4)
    labels = torch.tensor([[1, IGNORE_INDEX, 2]])

    expected = get_autoregressive_language_modeling_loss(hidden_states[:, [0, 2]], lm_head_weight, labels[:, [0, 2]])
    torch.testing.assert_close(
        get_autoregressive_language_modeling_loss(hidden_states, lm_head_weight, labels), expected
    )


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


@pytest.mark.parametrize("tie_lm_head", [True, False])
@pytest.mark.parametrize("zero_stage", [0, 3])
def test_gradients_match_a_single_process_with_unequal_tokens_per_rank(zero_stage: int, tie_lm_head: bool) -> None:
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
        "2",
        "-m",
        "tests.precision.worker",
    ]

    # hide GPUs so every worker runs the CPU (gloo) path
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "ZERO_STAGE": str(zero_stage),
        "TIE_LM_HEAD": str(int(tie_lm_head)),
    }
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stdout + result.stderr
