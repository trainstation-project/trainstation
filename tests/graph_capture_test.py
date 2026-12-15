import pytest
import torch
import torch.nn as nn

from trainstation.graph_capture import graph_capture_teardown, is_graph_capture_supported, wrap_with_graph_capture


_requires_graph_capture = pytest.mark.skipif(
    not is_graph_capture_supported(), reason="graph capture needs an NVIDIA or AMD GPU"
)


def _forward_backward(model: nn.Module, x: torch.Tensor, scale: float) -> torch.Tensor:
    loss = (model(x) ** 2).sum() * scale
    loss.backward()
    return loss.detach()


def test_wrap_runs_eagerly_without_graph_capture() -> None:
    if is_graph_capture_supported():
        pytest.skip("graph capture is supported")

    def fn(x: torch.Tensor) -> torch.Tensor:
        return x + 1

    assert wrap_with_graph_capture(fn, gradient_accumulation_steps=1) is fn


@_requires_graph_capture
@pytest.mark.parametrize("gradient_accumulation_steps", [1, 2])
def test_graph_capture_replay_matches_eager(gradient_accumulation_steps: int) -> None:
    torch.manual_seed(0)
    model = nn.Linear(8, 4, device="cuda")
    reference = nn.Linear(8, 4, device="cuda")
    reference.load_state_dict(model.state_dict())

    wrapped = wrap_with_graph_capture(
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
        graph_capture_teardown()


@_requires_graph_capture
def test_graph_capture_rejects_changed_inputs() -> None:
    model = nn.Linear(8, 4, device="cuda")
    wrapped = wrap_with_graph_capture(
        lambda x: _forward_backward(model, x, scale=1.0), gradient_accumulation_steps=1, num_warmup_steps=0
    )

    try:
        wrapped(torch.randn(3, 8, device="cuda"))

        with pytest.raises(ValueError, match="same shape, dtype and device"):
            wrapped(torch.randn(5, 8, device="cuda"))
    finally:
        graph_capture_teardown()
