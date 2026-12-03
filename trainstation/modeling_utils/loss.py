import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Partial, Replicate
from torch.distributed.tensor.experimental import local_map

from trainstation.accelerator import Accelerator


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
    """number of trained (not ignored) tokens in the labels, with data parallel training the labels are DTensors
    sharded on the batch so this counts the tokens of every rank

    the loss is normalized by this (instead of a per rank count) so every token has the same weight, even when the
    ranks have different numbers of trained tokens

    Args:
        labels_list (list[torch.Tensor]): labels of every micro batch in the step

    Returns:
        torch.Tensor: scalar number of tokens (replicated on every rank with DTensor labels)
    """

    num_tokens = sum((labels != IGNORE_INDEX).sum() for labels in labels_list)

    # the count of every rank's tokens is partial, summing it once here instead of at every use
    if isinstance(num_tokens, DTensor):
        num_tokens = num_tokens.redistribute(placements=[Replicate()] * num_tokens.device_mesh.ndim)

    return num_tokens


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
    """summed cross entropy of `hidden_states @ weight.T` computed in `num_chunks` chunks of the sequence, the gradients
    are computed in forward (like Liger's fused linear cross entropy) so only one chunk's logits exist at a time and no
    matmul is recomputed, backward only scales the saved gradients

    the chunks are along the sequence (not the batch, sharded with data parallel training) and the loss and the
    weight's gradient are summed in tensors created by the chunks, so with DTensors they stay partial (summed across
    the ranks when reduced)"""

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

        l = None
        dx = torch.empty_like(hidden_states) if compute_gradients else None
        dW = None

        cross_entropy_and_logits_gradient = (
            _compiled_cross_entropy_and_logits_gradient if torch_compile else _cross_entropy_and_logits_gradient
        )

        for i, (h, y) in enumerate(zip(hidden_states.chunk(num_chunks, dim=1), labels.chunk(num_chunks, dim=1))):
            # (batch_size, chunk_size, hidden_size) -> (batch_size * chunk_size, hidden_size)
            h = h.flatten(0, 1)
            logits = F.linear(h, weight)
            y = y.flatten()

            if isinstance(logits, DTensor):
                # every token's loss and gradient only depend on its logits, so they are computed on every rank's own
                # tokens (the logits and labels are sharded on the tokens): the loss is a partial sum and the gradient
                # is sharded like the logits
                function = local_map(
                    cross_entropy_and_logits_gradient,
                    out_placements=(
                        (Partial(),) * logits.device_mesh.ndim,
                        logits.placements if compute_gradients else None,
                    ),
                    in_placements=(logits.placements, y.placements, None, None),
                    device_mesh=logits.device_mesh,
                )
            else:
                function = cross_entropy_and_logits_gradient

            chunk_loss, logits_gradient = function(logits, y, dtype, compute_gradients)
            l = chunk_loss if l is None else l + chunk_loss

            del logits

            if compute_gradients:
                dx_chunk = dx.chunk(num_chunks, dim=1)[i]
                dx_chunk.copy_((logits_gradient @ weight).view_as(dx_chunk))

                # accumulated in fp32
                chunk_dW = (logits_gradient.t() @ h).to(dtype)
                # the first chunk's gradient (a new tensor) accumulates the others in place, with DTensors both are
                # partial
                if dW is None:
                    dW = chunk_dW
                else:
                    dW.add_(chunk_dW)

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
        num_chunks (int, optional): number of chunks of the sequence. Defaults to 8.
        torch_compile (bool, optional): compile the cross entropy of the chunks' logits (not the LM head's matmuls,
            like torchtitan). Defaults to False.

    Returns:
        torch.Tensor: scalar loss
    """

    loss = _ChunkedLinearCrossEntropy.apply(hidden_states, lm_head_weight, labels, num_chunks, torch_compile)

    return loss * lm_loss_multiplier
