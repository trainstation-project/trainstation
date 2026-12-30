import torch

from trainstation.modeling_utils.activations import clip_gradients, tanh
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.utils import get_num_heads


def m2rnn_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    W: torch.Tensor,
    xf: torch.Tensor,
    h0: torch.Tensor | None,
    gradient_clipping: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """the recurrence written with torch ops, differentiated by autograd: the reference of the Triton kernel

    `h_s = f_s * h_{s - 1} + (1 - f_s) * tanh(h_{s - 1} @ W + k_s (x) v_s)` and `y_s = q_s @ h_s`
    """

    Nq, Nk, Nv, Nw, Nxf, N = get_num_heads(q=q, k=k, v=v, W=W, xf=xf, run_check=False)

    B, S = q.size()[:2]
    K, V = q.size(-1), v.size(-1)

    if h0 is None:
        h0 = torch.zeros(B, N, K, V, device=k.device, dtype=k.dtype)

    # every tensor's heads are repeated to the N heads of the state
    q = q.repeat_interleave(N // Nq, dim=-2)
    k = k.repeat_interleave(N // Nk, dim=-2)
    v = v.repeat_interleave(N // Nv, dim=-2)
    W = W.repeat_interleave(N // Nw, dim=0)[None, ...]
    xf = xf.repeat_interleave(N // Nxf, dim=-1)

    h = h0
    y = []

    for s in range(S):
        f = xf[:, s, :, None, None]

        # (B, N, K, V) = (B, N, K, V) @ (1, N, V, V) + (B, N, K, 1) * (B, N, 1, V)
        z = h @ W + k[:, s][..., None] * v[:, s][..., None, :]
        z = tanh(z)

        h = f * h + (1 - f) * z
        h = clip_gradients(h, gradient_clipping)

        # (B, N, V) = (B, N, 1, K) @ (B, N, K, V)
        y.append((q[:, s][..., None, :] @ h).squeeze(-2))

    y = torch.stack(y, dim=1)

    return y, h
