"""the forward of the M2RNN recurrence (lm-engine's kernel): one program per (batch, state head, block of the key head
dimension), walking the sequence step by step

the same kernel computes the output `y` (the forward) and the state of every step `h` (saved for the backward, which
replays the recurrence instead of keeping it from the forward)"""

import torch
import triton
import triton.language as tl

from trainstation.math import ceil_divide, get_next_power_of_2
from trainstation.modeling_utils.sequence_mixer_blocks.m2rnn.triton_implementation.triton_utils import matmul, tanh


# the key head dimension is split into blocks of at most this many elements, bigger ones accumulate `y` with atomics
MAX_BLOCK_SIZE_K = 64


def get_autotune_configs() -> list[triton.Config]:
    return [
        triton.Config({}, num_stages=num_stages, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8, 16, 32]
        for num_stages in range(1, 5)
    ]


@triton.jit
def forward_single_step(h_prev, W, k, v, f):
    """one step of the recurrence: `z = tanh(h_prev @ W + k (x) v)` and `h = f * h_prev + (1 - f) * z`, the backward
    needs `z` too"""

    x = matmul(A=k[:, None], B=v[None, :], C=None, output_dtype=k.dtype)
    z = matmul(A=h_prev, B=W, C=x, output_dtype=tl.float32)
    z = tanh(z, output_dtype=x.dtype)

    h = f * h_prev + (1 - f) * z

    return z, h


@triton.jit
def _forward(
    q_ptr,
    q_stride,
    k_ptr,
    k_stride,
    v_ptr,
    v_stride,
    W_ptr,
    W_stride,
    xf_ptr,
    xf_stride,
    h0_ptr,
    h0_stride,
    h_ptr,
    h_stride,
    ht_ptr,
    ht_stride,
    y_ptr,
    y_stride,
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

    # the head of every tensor is the state head divided by the tensor's group size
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

    if h0_ptr is None:
        h = tl.zeros((BLOCK_SIZE_K, BLOCK_SIZE_V), dtype=k_ptr.dtype.element_ty)
    else:
        h = tl.load(
            h0_ptr
            + BLOCK_ID_B * h0_stride[0]
            + BLOCK_ID_N * h0_stride[1]
            + BLOCK_K[:, None] * h0_stride[2]
            + BLOCK_V[None, :] * h0_stride[3],
            mask=MASK_KV,
        )

    k_ptrs = k_ptr + BLOCK_ID_B * k_stride[0] + BLOCK_ID_Nk * k_stride[2] + BLOCK_K * k_stride[3]
    v_ptrs = v_ptr + BLOCK_ID_B * v_stride[0] + BLOCK_ID_Nv * v_stride[2] + BLOCK_V * v_stride[3]
    xf_ptrs = xf_ptr + BLOCK_ID_B * xf_stride[0] + BLOCK_ID_Nxf * xf_stride[2]

    if h_ptr is not None:
        # (B, S, N, K, V) overflows int32 on a long sequence
        h_ptrs = (
            h_ptr
            + tl.cast(BLOCK_ID_B * h_stride[0], tl.uint32)
            + tl.cast(BLOCK_ID_N * h_stride[2], tl.uint32)
            + tl.cast(BLOCK_K[:, None] * h_stride[3], tl.uint32)
            + tl.cast(BLOCK_V[None, :] * h_stride[4], tl.uint32)
        )

    if q_ptr is not None:
        q_ptrs = q_ptr + BLOCK_ID_B * q_stride[0] + BLOCK_ID_Nq * q_stride[2] + BLOCK_K * q_stride[3]

    if y_ptr is not None:
        y_ptrs = y_ptr + BLOCK_ID_B * y_stride[0] + BLOCK_ID_N * y_stride[2] + BLOCK_V * y_stride[3]

    for s in range(S):
        k = tl.load(k_ptrs, mask=MASK_K)
        k_ptrs += k_stride[1]

        v = tl.load(v_ptrs, mask=MASK_V)
        v_ptrs += v_stride[1]

        f = tl.load(xf_ptrs)
        xf_ptrs += xf_stride[1]

        _, h = forward_single_step(h_prev=h, W=W, k=k, v=v, f=f)

        if h_ptr is not None:
            tl.store(h_ptrs, h, mask=MASK_KV)
            h_ptrs += h_stride[1]

        if y_ptr is not None:
            q = tl.load(q_ptrs, mask=MASK_K)
            q_ptrs += q_stride[1]

            y = matmul(A=q[None, :], B=h, C=None, output_dtype=q.dtype)

            # the blocks of the key head dimension sum into the same output
            if ATOMIC_ADD:
                tl.atomic_add(y_ptrs[None, :], y, mask=MASK_V[None, :])
            else:
                tl.store(y_ptrs[None, :], y, mask=MASK_V[None, :])

            y_ptrs += y_stride[1]

    if ht_ptr is not None:
        tl.store(
            ht_ptr
            + BLOCK_ID_B * ht_stride[0]
            + BLOCK_ID_N * ht_stride[1]
            + BLOCK_K[:, None] * ht_stride[2]
            + BLOCK_V[None, :] * ht_stride[3],
            h,
            mask=MASK_KV,
        )


@triton.autotune(configs=get_autotune_configs(), key=["BLOCK_SIZE_K", "BLOCK_SIZE_V"], reset_to_zero=["y_ptr"])
@triton.jit
def _m2rnn_forward_triton_kernel(
    q_ptr,
    q_stride,
    k_ptr,
    k_stride,
    v_ptr,
    v_stride,
    W_ptr,
    W_stride,
    xf_ptr,
    xf_stride,
    h0_ptr,
    h0_stride,
    h_ptr,
    h_stride,
    ht_ptr,
    ht_stride,
    y_ptr,
    y_stride,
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
    _forward(
        q_ptr=q_ptr,
        q_stride=q_stride,
        k_ptr=k_ptr,
        k_stride=k_stride,
        v_ptr=v_ptr,
        v_stride=v_stride,
        W_ptr=W_ptr,
        W_stride=W_stride,
        xf_ptr=xf_ptr,
        xf_stride=xf_stride,
        h0_ptr=h0_ptr,
        h0_stride=h0_stride,
        h_ptr=h_ptr,
        h_stride=h_stride,
        ht_ptr=ht_ptr,
        ht_stride=ht_stride,
        y_ptr=y_ptr,
        y_stride=y_stride,
        S=S,
        K=K,
        V=V,
        Gq=Gq,
        Gk=Gk,
        Gv=Gv,
        Gw=Gw,
        Gxf=Gxf,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        BLOCK_SIZE_V=BLOCK_SIZE_V,
        ATOMIC_ADD=ATOMIC_ADD,
    )


@triton.autotune(configs=get_autotune_configs(), key=["BLOCK_SIZE_K", "BLOCK_SIZE_V"])
@triton.jit
def _m2rnn_forward_no_output_triton_kernel(
    q_ptr,
    q_stride,
    k_ptr,
    k_stride,
    v_ptr,
    v_stride,
    W_ptr,
    W_stride,
    xf_ptr,
    xf_stride,
    h0_ptr,
    h0_stride,
    h_ptr,
    h_stride,
    ht_ptr,
    ht_stride,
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
):
    """the recurrence without its output: the backward only needs the state of every step"""

    _forward(
        q_ptr=q_ptr,
        q_stride=q_stride,
        k_ptr=k_ptr,
        k_stride=k_stride,
        v_ptr=v_ptr,
        v_stride=v_stride,
        W_ptr=W_ptr,
        W_stride=W_stride,
        xf_ptr=xf_ptr,
        xf_stride=xf_stride,
        h0_ptr=h0_ptr,
        h0_stride=h0_stride,
        h_ptr=h_ptr,
        h_stride=h_stride,
        ht_ptr=ht_ptr,
        ht_stride=ht_stride,
        y_ptr=None,
        y_stride=None,
        S=S,
        K=K,
        V=V,
        Gq=Gq,
        Gk=Gk,
        Gv=Gv,
        Gw=Gw,
        Gxf=Gxf,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        BLOCK_SIZE_V=BLOCK_SIZE_V,
        ATOMIC_ADD=None,
    )


def get_block_sizes(K: int, V: int) -> tuple[int, int]:
    """the blocks of the key and value head dimensions, at least 16 (`tl.dot`'s minimum)"""

    BLOCK_SIZE_K = min(MAX_BLOCK_SIZE_K, max(16, get_next_power_of_2(K)))
    BLOCK_SIZE_V = max(16, get_next_power_of_2(V))

    return BLOCK_SIZE_K, BLOCK_SIZE_V


def m2rnn_forward_triton(
    q: torch.Tensor | None,
    k: torch.Tensor,
    v: torch.Tensor,
    W: torch.Tensor,
    xf: torch.Tensor,
    h0: torch.Tensor | None,
    h: torch.Tensor | None,
    ht: torch.Tensor | None,
    y: torch.Tensor | None,
    Nq: int,
    Nk: int,
    Nv: int,
    Nw: int,
    Nxf: int,
    N: int,
) -> None:
    """runs the recurrence, writing into `h` (the state of every step), `ht` (the last state) and `y` (the output),
    each of which can be None"""

    B, S, _, K = k.size()
    V = v.size(-1)

    BLOCK_SIZE_K, BLOCK_SIZE_V = get_block_sizes(K, V)
    NUM_BLOCKS_K = ceil_divide(K, BLOCK_SIZE_K)

    kwargs = dict(
        q_ptr=q,
        q_stride=None if q is None else q.stride(),
        k_ptr=k,
        k_stride=k.stride(),
        v_ptr=v,
        v_stride=v.stride(),
        W_ptr=W,
        W_stride=W.stride(),
        xf_ptr=xf,
        xf_stride=xf.stride(),
        h0_ptr=h0,
        h0_stride=None if h0 is None else h0.stride(),
        h_ptr=h,
        h_stride=None if h is None else h.stride(),
        ht_ptr=ht,
        ht_stride=None if ht is None else ht.stride(),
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
    )

    if y is None:
        _m2rnn_forward_no_output_triton_kernel[B, N, NUM_BLOCKS_K](**kwargs)
    else:
        _m2rnn_forward_triton_kernel[B, N, NUM_BLOCKS_K](
            **kwargs, y_ptr=y, y_stride=y.stride(), ATOMIC_ADD=K > BLOCK_SIZE_K
        )
