"""the combine of the routed experts, after SonicMoE (https://github.com/Dao-AILab/sonic-moe)"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _token_gather_sum_kernel(
    y_ptr,
    stride_ym,
    weights_ptr,
    rev_ptr,
    out_ptr,
    stride_om,
    T,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    BLOCK_ID_T = tl.program_id(0)
    BLOCK_ID_D = tl.program_id(1)

    BLOCK_T = BLOCK_ID_T * BLOCK_SIZE_T + tl.arange(0, BLOCK_SIZE_T)
    BLOCK_D = BLOCK_ID_D * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D)

    MASK_T = BLOCK_T < T
    MASK = MASK_T[:, None] & (BLOCK_D[None, :] < D)

    acc = tl.zeros((BLOCK_SIZE_T, BLOCK_SIZE_D), dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        rows = tl.load(rev_ptr + BLOCK_T * TOP_K + k, mask=MASK_T, other=0)

        y = tl.load(
            y_ptr + rows[:, None].to(tl.int64) * stride_ym + BLOCK_D[None, :],
            mask=MASK,
            other=0.0,
        )

        y = y.to(tl.float32)

        if HAS_WEIGHTS:
            w = tl.load(weights_ptr + BLOCK_T * TOP_K + k, mask=MASK_T, other=0.0).to(tl.float32)
            y = y * w[:, None]

        acc += y

    tl.store(
        out_ptr + BLOCK_T[:, None].to(tl.int64) * stride_om + BLOCK_D[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=MASK,
    )


@torch.library.custom_op("trainstation::scattermoe_token_gather_sum", mutates_args={"out"})
def token_gather_sum(
    y: torch.Tensor,
    weights: torch.Tensor | None,
    rev: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
) -> None:
    """`out[t] = sum_k weights[t * K + k] * y[rev[t * K + k]]` in fp32, unweighted without `weights`"""

    T, D = out.size()

    BLOCK_SIZE_T, BLOCK_SIZE_D = 4, min(512, triton.next_power_of_2(D))
    grid = (triton.cdiv(T, BLOCK_SIZE_T), triton.cdiv(D, BLOCK_SIZE_D))

    _token_gather_sum_kernel[grid](
        y_ptr=y,
        stride_ym=y.stride(0),
        weights_ptr=weights if weights is not None else y,
        rev_ptr=rev,
        out_ptr=out,
        stride_om=out.stride(0),
        T=T,
        D=D,
        TOP_K=top_k,
        HAS_WEIGHTS=weights is not None,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
        BLOCK_SIZE_D=BLOCK_SIZE_D,
        num_warps=4,
    )
