import math

import torch
import torch.nn.functional as F

from trainstation.accelerator import Accelerator
from trainstation.parallel import ProcessGroupManager


# labels with this value are not trained on
IGNORE_INDEX = -100


def get_input_ids_and_labels(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """splits a megatron batch into inputs and next token labels on the current device

    Args:
        batch (dict): batch with "text" of shape (batch_size, sequence_length + 1)

    Returns:
        tuple[torch.Tensor, torch.Tensor]: input_ids and labels, both of shape (batch_size, sequence_length)
    """

    text = batch["text"].to(Accelerator.get_current_device(), dtype=torch.long)
    return text[:, :-1], text[:, 1:]


def get_global_num_tokens(labels_list: list[torch.Tensor]) -> torch.Tensor:
    """number of trained (not ignored) tokens in the labels, summed across the data parallel ranks

    the loss is normalized by this (instead of a per rank count) so every token has the same weight, even when the
    ranks have different numbers of trained tokens

    Args:
        labels_list (list[torch.Tensor]): labels of every micro batch in the step

    Returns:
        torch.Tensor: scalar number of tokens
    """

    num_tokens = sum((labels != IGNORE_INDEX).sum() for labels in labels_list)

    if ProcessGroupManager.get_data_parallel_world_size() > 1:
        torch.distributed.all_reduce(num_tokens, group=ProcessGroupManager.get_data_parallel_group())

    return num_tokens


def get_num_bytes(labels: torch.Tensor, token_byte_lengths: torch.Tensor) -> torch.Tensor:
    """number of UTF-8 bytes of the text of the trained (not ignored) tokens in the labels

    Args:
        labels (torch.Tensor): labels, IGNORE_INDEX labels are skipped
        token_byte_lengths (torch.Tensor): number of bytes of every token of the vocabulary (`Tokenizer`), on the
            device of the labels

    Returns:
        torch.Tensor: scalar number of bytes
    """

    is_trained = labels != IGNORE_INDEX
    return (token_byte_lengths[torch.where(is_trained, labels, 0)] * is_trained).sum()


def get_bits_per_byte(loss: torch.Tensor, num_bytes: torch.Tensor) -> torch.Tensor:
    """bits per byte (bpb) of the text, the summed cross entropy (in nats) in bits divided by the number of bytes, unlike
    the loss per token it doesn't depend on the tokenizer, so models with different tokenizers can be compared

    Args:
        loss (torch.Tensor): summed cross entropy of the tokens, in nats
        num_bytes (torch.Tensor): number of UTF-8 bytes of the text of the tokens (`get_num_bytes`)

    Returns:
        torch.Tensor: bits per byte
    """

    return loss / (math.log(2) * num_bytes)


def _cross_entropy_and_logits_gradient(
    logits: torch.Tensor, labels: torch.Tensor, dtype: torch.dtype, compute_gradient: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """summed cross entropy of a chunk's logits (computed in `dtype`) and its gradient wrt the logits (in the logits'
    dtype), compiled with torch compile (like torchtitan's loss, the LM head's matmuls aren't compiled)"""

    logits_dtype = logits.dtype
    logits = logits.to(dtype)

    is_trained = labels != IGNORE_INDEX
    safe_labels = torch.where(is_trained, labels, 0)

    log_sum_exp = logits.logsumexp(dim=-1, keepdim=True)
    label_logits = logits.gather(-1, safe_labels.unsqueeze(-1))
    loss = ((log_sum_exp - label_logits).squeeze(-1) * is_trained).sum()

    logits_gradient = None
    if compute_gradient:
        # d loss / d logits = softmax - one hot (0 for the ignored tokens)
        if torch.compiler.is_compiling():
            # without in place operations, so torch compile fuses it into a kernel that reads the logits and writes
            # the gradient, the logits aren't copied in `dtype` (an fp32 copy of a chunk's logits is the largest
            # tensor of the loss)
            is_label = torch.arange(logits.size(-1), device=logits.device) == safe_labels.unsqueeze(-1)
            logits_gradient = torch.exp(logits - log_sum_exp)
            logits_gradient = torch.where(is_label, logits_gradient - 1, logits_gradient) * is_trained.unsqueeze(-1)
        else:
            # in place of the logits (eager creates a tensor for every operation)
            logits_gradient = logits.sub_(log_sum_exp).exp_()
            logits_gradient.scatter_add_(
                -1, safe_labels.unsqueeze(-1), torch.full_like(label_logits, -1, dtype=logits.dtype)
            )
            logits_gradient.mul_(is_trained.unsqueeze(-1))

        logits_gradient = logits_gradient.to(logits_dtype)

    return loss, logits_gradient


# torch compile is lazy, the function is compiled on its first call
_compiled_cross_entropy_and_logits_gradient = torch.compile(
    _cross_entropy_and_logits_gradient, backend=Accelerator.get_torch_compile_backend()
)


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """summed cross entropy of `hidden_states @ weight.T` computed `num_chunks` tokens at a time, the gradients are
    computed in forward (like Liger's fused linear cross entropy) so only one chunk's logits exist at a time and no
    matmul is recomputed, backward only scales the saved gradients"""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        num_chunks: int,
        torch_compile: bool,
    ) -> torch.Tensor:
        compute_gradients = hidden_states.requires_grad or weight.requires_grad
        # the logits and the loss are in fp32 (or in fp64 for fp64 inputs)
        dtype = torch.promote_types(hidden_states.dtype, torch.float32)

        l = hidden_states.new_zeros((), dtype=dtype)
        dx = torch.empty_like(hidden_states) if compute_gradients else None
        dW = torch.zeros_like(weight, dtype=dtype) if compute_gradients else None

        cross_entropy_and_logits_gradient = (
            _compiled_cross_entropy_and_logits_gradient if torch_compile else _cross_entropy_and_logits_gradient
        )

        for i, (h, y) in enumerate(zip(hidden_states.chunk(num_chunks), labels.chunk(num_chunks))):
            logits = F.linear(h, weight)
            chunk_loss, logits_gradient = cross_entropy_and_logits_gradient(logits, y, dtype, compute_gradients)
            l += chunk_loss

            del logits

            if compute_gradients:
                dx.chunk(num_chunks)[i].copy_(logits_gradient @ weight)
                dW.add_(logits_gradient.t() @ h)

            del logits_gradient

        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(dx, dW)

        return l

    @staticmethod
    def backward(ctx, dl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        dx, dW = ctx.saved_tensors

        dx = dx * dl.to(dx.dtype)
        dW = (dW * dl).to(ctx.weight_dtype)

        return dx, dW, None, None, None


def get_autoregressive_language_modeling_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    lm_loss_multiplier: float | torch.Tensor = 1,
    num_chunks: int = 8,
    torch_compile: bool = False,
) -> torch.Tensor:
    """summed next token cross entropy (computed in fp32) of the logits `hidden_states @ lm_head_weight.T`, multiplied
    by lm_loss_multiplier, the logits of all the tokens never exist: they are computed `num_chunks` chunks of tokens at
    a time (the logits are the largest tensor of a language model, batch_size x sequence_length x vocab_size)

    Args:
        hidden_states (torch.Tensor): input of the LM head of shape (batch_size, sequence_length, hidden_size)
        lm_head_weight (torch.Tensor): LM head weight of shape (vocab_size, hidden_size)
        labels (torch.Tensor): labels of shape (batch_size, sequence_length), IGNORE_INDEX labels are skipped
        lm_loss_multiplier (float | torch.Tensor, optional): the summed loss is multiplied by this. Defaults to 1.
        num_chunks (int, optional): number of chunks of tokens. Defaults to 8.
        torch_compile (bool, optional): compile the cross entropy of the chunks' logits (not the LM head's matmuls,
            like torchtitan). Defaults to False.

    Returns:
        torch.Tensor: scalar loss
    """

    loss = _ChunkedLinearCrossEntropy.apply(
        hidden_states.flatten(0, 1), lm_head_weight, labels.flatten(), num_chunks, torch_compile
    )

    return loss * lm_loss_multiplier
