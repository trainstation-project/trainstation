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
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = offs_t < T
    mask = t_mask[:, None] & (offs_d[None, :] < D)
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        rows = tl.load(rev_ptr + offs_t * TOP_K + k, mask=t_mask, other=0)
        y = tl.load(
            y_ptr + rows[:, None].to(tl.int64) * stride_ym + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        y = y.to(tl.float32)
        if HAS_WEIGHTS:
            w = tl.load(weights_ptr + offs_t * TOP_K + k, mask=t_mask, other=0.0).to(tl.float32)
            y = y * w[:, None]
        acc += y
    tl.store(
        out_ptr + offs_t[:, None].to(tl.int64) * stride_om + offs_d[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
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

    T, D = out.shape
    block_t, block_d = 4, min(512, triton.next_power_of_2(D))
    grid = (triton.cdiv(T, block_t), triton.cdiv(D, block_d))
    _token_gather_sum_kernel[grid](
        y,
        y.stride(0),
        weights if weights is not None else y,
        rev,
        out,
        out.stride(0),
        T,
        D=D,
        TOP_K=top_k,
        HAS_WEIGHTS=weights is not None,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )
