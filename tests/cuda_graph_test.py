import pytest
import torch
import torch.nn as nn

from trainstation.cuda_graph import cuda_graph_teardown, is_cuda_graph_supported, wrap_with_cuda_graph


_requires_cuda_graphs = pytest.mark.skipif(not is_cuda_graph_supported(), reason="CUDA graphs need an NVIDIA GPU")


def _forward_backward(model: nn.Module, x: torch.Tensor, scale: float) -> torch.Tensor:
    loss = (model(x) ** 2).sum() * scale
    loss.backward()
    return loss.detach()


def test_wrap_runs_eagerly_without_cuda_graphs() -> None:
    if is_cuda_graph_supported():
        pytest.skip("CUDA graphs are supported")

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    assert wrap_with_cuda_graph(fn, gradient_accumulation_steps=1) is fn


@_requires_cuda_graphs
@pytest.mark.parametrize("gradient_accumulation_steps", [1, 2])
def test_cuda_graph_replay_matches_eager(gradient_accumulation_steps: int) -> None:
    torch.manual_seed(0)
    model = nn.Linear(8, 4, device="cuda")
    reference = nn.Linear(8, 4, device="cuda")
    reference.load_state_dict(model.state_dict())

    wrapped = wrap_with_cuda_graph(
        lambda x: _forward_backward(model, x, scale=0.5), gradient_accumulation_steps, num_warmup_steps=2
    )

    try:
        # the warmup steps, the step that captures the graph and steps that replay it
        for _ in range(5):
            # the gradients are zeroed in place, the graph accumulates in the same tensors
            for parameter in [*model.parameters(), *reference.parameters()]:
                if parameter.grad is not None:
                    parameter.grad.zero_()

            for _ in range(gradient_accumulation_steps):
                x = torch.randn(3, 8, device="cuda")
                loss = wrapped(x).clone()
                reference_loss = _forward_backward(reference, x, scale=0.5)

                torch.testing.assert_close(loss, reference_loss)

            for parameter, reference_parameter in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter.grad, reference_parameter.grad)
    finally:
        cuda_graph_teardown()


@_requires_cuda_graphs
def test_cuda_graph_rejects_changed_inputs() -> None:
    model = nn.Linear(8, 4, device="cuda")
    wrapped = wrap_with_cuda_graph(
        lambda x: _forward_backward(model, x, scale=1.0), gradient_accumulation_steps=1, num_warmup_steps=0
    )

    try:
        wrapped(torch.randn(3, 8, device="cuda"))

        with pytest.raises(ValueError, match="same shape, dtype and device"):
            wrapped(torch.randn(5, 8, device="cuda"))
    finally:
        cuda_graph_teardown()
