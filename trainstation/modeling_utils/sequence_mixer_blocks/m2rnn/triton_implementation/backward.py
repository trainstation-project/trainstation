"""the backward of the M2RNN recurrence (lm-engine's kernel): one program per (batch, state head, block of the key head
dimension), walking the sequence backwards and recomputing every step from the state the forward saved"""

import torch
import triton
import triton.language as tl

from trainstation.math import ceil_divide
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.triton_implementation.forward import (
    forward_single_step,
    get_autotune_configs,
    get_block_sizes,
)
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.triton_implementation.triton_utils import (
    clamp,
    matmul,
    tanh_backward,
)
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.utils import get_num_heads


@triton.autotune(
    configs=get_autotune_configs(),
    key=["BLOCK_SIZE_K", "BLOCK_SIZE_V"],
    reset_to_zero=["dxf_ptr", "dq_ptr", "dk_ptr", "dv_ptr", "dW_ptr"],
)
@triton.jit
def _m2rnn_backward_triton_kernel(
    q_ptr,
    q_stride,
    k_ptr,
    k_stride,
    v_ptr,
    v_stride,
    W_ptr,
    W_stride,
    h_ptr,
    h_stride,
    xf_ptr,
    xf_stride,
    dxf_ptr,
    dxf_stride,
    h0_ptr,
    h0_stride,
    dy_ptr,
    dy_stride,
    dht_ptr,
    dht_stride,
    dq_ptr,
    dq_stride,
    dk_ptr,
    dk_stride,
    dv_ptr,
    dv_stride,
    dW_ptr,
    dW_stride,
    dh0_ptr,
    dh0_stride,
    gradient_clipping,
    S,
    K: tl.constexpr,
    V: tl.constexpr,
    Gq: tl.constexpr,
    Gk: tl.constexpr,
    Gv: tl.constexpr,
    Gw: tl.constexpr,
    Gxf: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
    ATOMIC_ADD: tl.constexpr,
):
    BLOCK_ID_B = tl.program_id(0)
    BLOCK_ID_N = tl.program_id(1)
    BLOCK_ID_K = tl.program_id(2)

    BLOCK_ID_Nq = BLOCK_ID_N // Gq
    BLOCK_ID_Nk = BLOCK_ID_N // Gk
    BLOCK_ID_Nv = BLOCK_ID_N // Gv

    BLOCK_ID_Nw = BLOCK_ID_N // Gw
    BLOCK_ID_Nxf = BLOCK_ID_N // Gxf

    BLOCK_K = BLOCK_ID_K * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    BLOCK_V = tl.arange(0, BLOCK_SIZE_V)

    MASK_K = BLOCK_K < K
    MASK_V = BLOCK_V < V

    MASK_KV = MASK_K[:, None] & MASK_V[None, :]
    MASK_VV = MASK_V[:, None] & MASK_V[None, :]

    W = tl.load(
        W_ptr + BLOCK_ID_Nw * W_stride[0] + BLOCK_V[:, None] * W_stride[1] + BLOCK_V[None, :] * W_stride[2],
        mask=MASK_VV,
    )

    if dht_ptr is None:
        dh = tl.zeros((BLOCK_SIZE_K, BLOCK_SIZE_V), dtype=W_ptr.dtype.element_ty)
    else:
        dh = tl.load(
            dht_ptr
            + BLOCK_ID_B * dht_stride[0]
            + BLOCK_ID_N * dht_stride[1]
            + BLOCK_K[:, None] * dht_stride[2]
            + BLOCK_V[None, :] * dht_stride[3],
            mask=MASK_KV,
        )

    dW = tl.zeros((BLOCK_SIZE_V, BLOCK_SIZE_V), dtype=tl.float32)

    # every pointer starts at the last position of the sequence and walks backwards
    _S = S - 1

    q_ptrs = q_ptr + BLOCK_ID_B * q_stride[0] + _S * q_stride[1] + BLOCK_ID_Nq * q_stride[2] + BLOCK_K * q_stride[3]
    k_ptrs = k_ptr + BLOCK_ID_B * k_stride[0] + _S * k_stride[1] + BLOCK_ID_Nk * k_stride[2] + BLOCK_K * k_stride[3]
    v_ptrs = v_ptr + BLOCK_ID_B * v_stride[0] + _S * v_stride[1] + BLOCK_ID_Nv * v_stride[2] + BLOCK_V * v_stride[3]

    dy_ptrs = (
        dy_ptr + BLOCK_ID_B * dy_stride[0] + _S * dy_stride[1] + BLOCK_ID_N * dy_stride[2] + BLOCK_V * dy_stride[3]
    )

    dq_ptrs = (
        dq_ptr + BLOCK_ID_B * dq_stride[0] + _S * dq_stride[1] + BLOCK_ID_Nq * dq_stride[2] + BLOCK_K * dq_stride[3]
    )
    dk_ptrs = (
        dk_ptr + BLOCK_ID_B * dk_stride[0] + _S * dk_stride[1] + BLOCK_ID_Nk * dk_stride[2] + BLOCK_K * dk_stride[3]
    )
    dv_ptrs = (
        dv_ptr + BLOCK_ID_B * dv_stride[0] + _S * dv_stride[1] + BLOCK_ID_Nv * dv_stride[2] + BLOCK_V * dv_stride[3]
    )

    xf_ptrs = xf_ptr + BLOCK_ID_B * xf_stride[0] + _S * xf_stride[1] + BLOCK_ID_Nxf * xf_stride[2]
    dxf_ptrs = dxf_ptr + BLOCK_ID_B * dxf_stride[0] + _S * dxf_stride[1] + BLOCK_ID_Nxf * dxf_stride[2]

    # (B, S, N, K, V) overflows int32 on a long sequence
    h_ptrs = (
        h_ptr
        + tl.cast(BLOCK_ID_B * h_stride[0], tl.uint32)
        + tl.cast(_S * h_stride[1], tl.uint32)
        + tl.cast(BLOCK_ID_N * h_stride[2], tl.uint32)
        + tl.cast(BLOCK_K[:, None] * h_stride[3], tl.uint32)
        + tl.cast(BLOCK_V[None, :] * h_stride[4], tl.uint32)
    )

    # counting backwards saves an instruction: the first step compares s == 0 instead of s == S - 1
    for s in range(S - 1, -1, -1):
        if s == 0:
            if h0_ptr is None:
                h_prev = tl.zeros((BLOCK_SIZE_K, BLOCK_SIZE_V), dtype=W.dtype)
            else:
                h_prev = tl.load(
                    h0_ptr
                    + BLOCK_ID_B * h0_stride[0]
                    + BLOCK_ID_N * h0_stride[1]
                    + BLOCK_K[:, None] * h0_stride[2]
                    + BLOCK_V[None, :] * h0_stride[3],
                    mask=MASK_KV,
                )
        else:
            h_ptrs -= h_stride[1]
            h_prev = tl.load(h_ptrs, mask=MASK_KV)

        q = tl.load(q_ptrs, mask=MASK_K)
        q_ptrs -= q_stride[1]

        k = tl.load(k_ptrs, mask=MASK_K)
        k_ptrs -= k_stride[1]

        v = tl.load(v_ptrs, mask=MASK_V)
        v_ptrs -= v_stride[1]

        f = tl.load(xf_ptrs)
        xf_ptrs -= xf_stride[1]

        # the step is recomputed from the state the forward saved
        z, h = forward_single_step(h_prev=h_prev, W=W, k=k, v=v, f=f)

        dy = tl.load(dy_ptrs, mask=MASK_V)
        dy_ptrs -= dy_stride[1]

        dq = matmul(A=h, B=dy[:, None], C=None, output_dtype=q.dtype)

        # the query heads of a group sum into the same gradient
        if Gq == 1:
            tl.store(dq_ptrs[:, None], dq, mask=MASK_K[:, None])
        else:
            tl.atomic_add(dq_ptrs[:, None], dq, mask=MASK_K[:, None], sem="relaxed")

        dq_ptrs -= dq_stride[1]

        if gradient_clipping is not None:
            dh = clamp(dh, min_value=-gradient_clipping, max_value=gradient_clipping)

        dyh = matmul(A=q[:, None], B=dy[None, :], C=dh, output_dtype=q.dtype)

        df = dyh * (h_prev - z)
        df = tl.sum(df)

        if Gxf == 1 and not ATOMIC_ADD:
            tl.store(dxf_ptrs, df)
        else:
            tl.atomic_add(dxf_ptrs, df, sem="relaxed")

        dxf_ptrs -= dxf_stride[1]

        dh = f * dyh
        dz = dyh * (1 - f)

        dx = dz * tanh_backward(z)
        dh = matmul(A=dx, B=W.T, C=dh, output_dtype=dx.dtype)
        dW = matmul(A=h_prev.T, B=dx, C=dW, output_dtype=dW.dtype)

        dv = matmul(A=dx.T, B=k[:, None], C=None, output_dtype=k.dtype)

        if Gv == 1 and not ATOMIC_ADD:
            tl.store(dv_ptrs[:, None], dv, mask=MASK_V[:, None])
        else:
            tl.atomic_add(dv_ptrs[:, None], dv, mask=MASK_V[:, None], sem="relaxed")

        dv_ptrs -= dv_stride[1]

        dk = matmul(A=dx, B=v[:, None], C=None, output_dtype=k.dtype)

        if Gk == 1:
            tl.store(dk_ptrs[:, None], dk, mask=MASK_K[:, None])
        else:
            tl.atomic_add(dk_ptrs[:, None], dk, mask=MASK_K[:, None], sem="relaxed")

        dk_ptrs -= dk_stride[1]

    if dh0_ptr is not None:
        tl.store(
            dh0_ptr
            + BLOCK_ID_B * dh0_stride[0]
            + BLOCK_ID_N * dh0_stride[1]
            + BLOCK_K[:, None] * dh0_stride[2]
            + BLOCK_V[None, :] * dh0_stride[3],
            dh,
            mask=MASK_KV,
        )

    # the state heads of a weight head and the blocks of the key head dimension sum into the same gradient
    tl.atomic_add(
        dW_ptr + BLOCK_ID_Nw * dW_stride[0] + BLOCK_V[:, None] * dW_stride[1] + BLOCK_V[None, :] * dW_stride[2],
        dW,
        mask=MASK_VV,
        sem="relaxed",
    )


def m2rnn_backward_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    W: torch.Tensor,
    xf: torch.Tensor,
    h0: torch.Tensor | None,
    dy: torch.Tensor,
    dht: torch.Tensor | None,
    h: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dW: torch.Tensor,
    dxf: torch.Tensor,
    dh0: torch.Tensor | None,
    gradient_clipping: float | None,
) -> None:
    """writes the gradients into `dq`, `dk`, `dv`, `dW`, `dxf` and `dh0`"""

    Nq, Nk, Nv, Nw, Nxf, N = get_num_heads(q=q, k=k, v=v, W=W, xf=xf, run_check=False)

    B, S, _, K, V = h.size()
    BLOCK_SIZE_K, BLOCK_SIZE_V = get_block_sizes(K, V)

    _m2rnn_backward_triton_kernel[B, N, ceil_divide(K, BLOCK_SIZE_K)](
        q_ptr=q,
        q_stride=q.stride(),
        k_ptr=k,
        k_stride=k.stride(),
        v_ptr=v,
        v_stride=v.stride(),
        W_ptr=W,
        W_stride=W.stride(),
        h_ptr=h,
        h_stride=h.stride(),
        xf_ptr=xf,
        xf_stride=xf.stride(),
        dxf_ptr=dxf,
        dxf_stride=dxf.stride(),
        h0_ptr=h0,
        h0_stride=None if h0 is None else h0.stride(),
        dy_ptr=dy,
        dy_stride=dy.stride(),
        dht_ptr=dht,
        dht_stride=None if dht is None else dht.stride(),
        dq_ptr=dq,
        dq_stride=dq.stride(),
        dk_ptr=dk,
        dk_stride=dk.stride(),
        dv_ptr=dv,
        dv_stride=dv.stride(),
        dW_ptr=dW,
        dW_stride=dW.stride(),
        dh0_ptr=dh0,
        dh0_stride=None if dh0 is None else dh0.stride(),
        gradient_clipping=gradient_clipping,
        S=S,
        K=K,
        V=V,
        Gq=N // Nq,
        Gk=N // Nk,
        Gv=N // Nv,
        Gw=N // Nw,
        Gxf=N // Nxf,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        BLOCK_SIZE_V=BLOCK_SIZE_V,
        ATOMIC_ADD=K > BLOCK_SIZE_K,
    )
