import math

import pytest
import torch
import torch.nn.functional as F

from trainstation.modeling_utils import (
    IGNORE_INDEX,
    get_autoregressive_language_modeling_loss,
    get_bits_per_byte,
    get_global_num_tokens,
    get_input_ids_and_labels,
    get_num_bytes,
)
from trainstation.parallel import ProcessGroupManager


_VOCAB_SIZE = 11
_HIDDEN_SIZE = 6


def _inputs(requires_grad: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    hidden_states = torch.randn(3, 5, _HIDDEN_SIZE, dtype=torch.float64, requires_grad=requires_grad)
    weight = torch.randn(_VOCAB_SIZE, _HIDDEN_SIZE, dtype=torch.float64, requires_grad=requires_grad)
    labels = torch.randint(0, _VOCAB_SIZE, (3, 5))
    labels[0, :2] = IGNORE_INDEX
    labels[2, 4] = IGNORE_INDEX

    return hidden_states, weight, labels


def _reference_loss(hidden_states: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden_states, weight)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX, reduction="sum")


# 15 tokens: one chunk, uneven chunks and more chunks than tokens
@pytest.mark.parametrize("torch_compile", [False, True])
@pytest.mark.parametrize("num_chunks", [1, 4, 8, 20])
def test_chunked_loss_matches_the_loss_of_the_logits(num_chunks: int, torch_compile: bool) -> None:
    hidden_states, weight, labels = _inputs()
    loss = get_autoregressive_language_modeling_loss(
        hidden_states, weight, labels, num_chunks=num_chunks, torch_compile=torch_compile
    )
    loss.backward()

    reference_hidden_states, reference_weight, _ = _inputs()
    reference_loss = _reference_loss(reference_hidden_states, reference_weight, labels)
    reference_loss.backward()

    assert torch.allclose(loss, reference_loss)
    assert torch.allclose(hidden_states.grad, reference_hidden_states.grad)
    assert torch.allclose(weight.grad, reference_weight.grad)

    # the ignored tokens get no gradient
    assert (hidden_states.grad[0, :2] == 0).all()


def test_chunked_loss_gradient_is_scaled_by_the_loss_multiplier() -> None:
    hidden_states, weight, labels = _inputs()
    get_autoregressive_language_modeling_loss(
        hidden_states, weight, labels, lm_loss_multiplier=1 / 7, num_chunks=4
    ).backward()

    reference_hidden_states, reference_weight, _ = _inputs()
    (_reference_loss(reference_hidden_states, reference_weight, labels) / 7).backward()

    assert torch.allclose(hidden_states.grad, reference_hidden_states.grad)
    assert torch.allclose(weight.grad, reference_weight.grad)


@pytest.mark.parametrize("torch_compile", [False, True])
def test_chunked_loss_without_gradients(torch_compile: bool) -> None:
    hidden_states, weight, labels = _inputs(requires_grad=False)

    with torch.no_grad():
        loss = get_autoregressive_language_modeling_loss(
            hidden_states, weight, labels, num_chunks=4, torch_compile=torch_compile
        )

    assert torch.allclose(loss, _reference_loss(hidden_states, weight, labels))
    assert not loss.requires_grad


def test_compiled_chunked_loss_in_bf16() -> None:
    # the logits are bf16 (like with mixed precision training) and the cross entropy is computed in fp32
    hidden_states, weight, labels = _inputs()
    hidden_states = hidden_states.detach().bfloat16().requires_grad_()
    weight = weight.detach().bfloat16().requires_grad_()

    loss = get_autoregressive_language_modeling_loss(hidden_states, weight, labels, num_chunks=4, torch_compile=True)
    loss.backward()

    reference_hidden_states = hidden_states.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_loss = get_autoregressive_language_modeling_loss(
        reference_hidden_states, reference_weight, labels, num_chunks=4
    )
    reference_loss.backward()

    assert loss.dtype == torch.float32
    assert hidden_states.grad.dtype == weight.grad.dtype == torch.bfloat16
    torch.testing.assert_close(loss, reference_loss)
    torch.testing.assert_close(hidden_states.grad, reference_hidden_states.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)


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


def test_num_bytes_skips_ignored_labels() -> None:
    token_byte_lengths = torch.tensor([0, 1, 2, 3])
    labels = torch.tensor([[1, 2, IGNORE_INDEX], [3, 3, 0]])

    assert get_num_bytes(labels, token_byte_lengths).item() == 1 + 2 + 3 + 3 + 0


def test_bits_per_byte_is_the_loss_in_bits_per_byte() -> None:
    # a uniform model over 256 values of a byte each needs 8 bits per byte
    num_bytes = torch.tensor(10)
    loss = num_bytes * math.log(256)

    assert get_bits_per_byte(loss, num_bytes).item() == pytest.approx(8)
