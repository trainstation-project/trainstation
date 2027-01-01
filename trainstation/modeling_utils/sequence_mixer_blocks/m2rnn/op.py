import torch

from trainstation.kernels import Kernel, is_kernel_allowed
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.torch_implementation import m2rnn_torch
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.utils import get_num_heads
from trainstation.packages import is_triton_available


def m2rnn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    weight: torch.Tensor,
    forget_input: torch.Tensor,
    input_state: torch.Tensor | None = None,
    gradient_clipping: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """the M2RNN recurrence, the Triton kernel with `Kernel.m2rnn` enabled and torch ops otherwise:

    `h_s = f_s * h_{s - 1} + (1 - f_s) * tanh(h_{s - 1} @ W + k_s (x) v_s)` and `y_s = q_s @ h_s`

    the heads of every tensor are repeated (grouped query attention style) to N heads, the heads of the state, where
    N is the biggest of the head counts (every one of them has to divide it)

    Args:
        query (torch.Tensor): queries of shape (B, S, Nq, K)
        key (torch.Tensor): keys of shape (B, S, Nk, K)
        value (torch.Tensor): values of shape (B, S, Nv, V)
        weight (torch.Tensor): the state's transition weight of shape (Nw, V, V)
        forget_input (torch.Tensor): the forget gate of every head of shape (B, S, Nf), in [0, 1]
        input_state (torch.Tensor | None): the state before the first token of shape (B, N, K, V), None is a zero
            state. Defaults to None.
        gradient_clipping (float | None): clips the gradient of the state in the backward to +- its value, None
            doesn't clip. Defaults to None.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: the output of shape (B, S, N, V) and the state after the last token of
            shape (B, N, K, V)
    """

    B, S, _, K = query.size()
    V = value.size(-1)

    Nq, Nk, Nv, Nw, Nxf, N = get_num_heads(q=query, k=key, v=value, W=weight, xf=forget_input, run_check=True)

    assert query.size() == (B, S, Nq, K), "the queries should be of shape (B, S, Nq, K)"
    assert key.size() == (B, S, Nk, K), "the keys should be of the queries' head dimension"
    assert value.size() == (B, S, Nv, V), "the values should be of shape (B, S, Nv, V)"
    assert forget_input.size() == (B, S, Nxf), "the forget gate should be of shape (B, S, Nf)"
    assert weight.size() == (Nw, V, V), "the weight should be of shape (Nw, V, V)"

    if input_state is not None:
        assert input_state.size() == (B, N, K, V), "the input state should be of shape (B, N, K, V)"

    if gradient_clipping is not None:
        gradient_clipping = abs(gradient_clipping)

    if is_kernel_allowed(Kernel.m2rnn):
        if not is_triton_available():
            raise ValueError("the M2RNN kernel needs triton")

        # imported here so the package can be used without triton
        from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.triton_implementation import M2RNNTriton

        return M2RNNTriton.apply(query, key, value, weight, forget_input, input_state, gradient_clipping)

    return m2rnn_torch(
        q=query, k=key, v=value, W=weight, xf=forget_input, h0=input_state, gradient_clipping=gradient_clipping
    )
