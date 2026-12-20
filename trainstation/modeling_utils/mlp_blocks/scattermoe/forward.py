"""the forward of the routed experts: the up projection with the SwiGLU in its epilogue and the down projection"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from trainstation.modeling_utils.mlp_blocks.scattermoe.grouped_gemm import column_parts, grouped_gemm_m, store_epilogue


@triton.jit
def _swiglu_part(acc, n0, part_args, N: tl.constexpr, BLOCK_M: tl.constexpr, EPI_N: tl.constexpr):
    offs_m, m_mask, act_ptr, stride_actm, h_ptr, stride_hm = part_args
    row_offsets = offs_m[:, None].to(tl.int64)

    offs_n = n0 + tl.arange(0, EPI_N)
    h = acc.to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + row_offsets * stride_hm + offs_n[None, :], h, mask=m_mask[:, None] & (offs_n[None, :] < N))

    # the activation from the fp32 acc, not from the rounded h
    gate, up = acc.reshape(BLOCK_M, EPI_N // 2, 2).split()
    act = gate * tl.sigmoid(gate) * up
    offs_f = n0 // 2 + tl.arange(0, EPI_N // 2)
    tl.store(
        act_ptr + row_offsets * stride_actm + offs_f[None, :],
        act.to(act_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_f[None, :] < N // 2),
    )
    return tl.zeros((BLOCK_M,), dtype=tl.float32)


@triton.jit
def _swiglu_epilogue(
    acc,
    n_block,
    offs_m,
    m_mask,
    epilogue_args,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
):
    act_ptr, stride_actm, h_ptr, stride_hm = epilogue_args
    part_args = (offs_m, m_mask, act_ptr, stride_actm, h_ptr, stride_hm)
    column_parts(acc, n_block * BLOCK_N, _swiglu_part, part_args, N, BLOCK_M, BLOCK_N, EPILOGUE_SUBTILE)


@torch.library.custom_op("trainstation::scattermoe_up_projection", mutates_args={"act", "h"})
def up_projection(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    expert_offsets: torch.Tensor,
    x_idx: torch.Tensor,
    act: torch.Tensor,
    h: torch.Tensor,
) -> None:
    """the pre-activation `h[r] = x[x_idx[r]] @ up_weight[e]^T` `(M, 2F)` of the rows `r` of expert `e`, whose columns
    interleave gate and up, and `act = silu(gate) * up` `(M, F)`"""

    grouped_gemm_m(
        x,
        up_weight,
        expert_offsets,
        a_idx=x_idx,
        b_nk=True,
        role="gate_up",
        epilogue=_swiglu_epilogue,
        epilogue_args=(act, act.stride(0), h, h.stride(0)),
    )


@torch.library.custom_op("trainstation::scattermoe_down_projection", mutates_args={"y"})
def down_projection(
    act: torch.Tensor, down_weight: torch.Tensor, expert_offsets: torch.Tensor, y: torch.Tensor
) -> None:
    """`y[r] = act[r] @ down_weight[e]^T` for the rows `r` of expert `e`"""

    grouped_gemm_m(
        act,
        down_weight,
        expert_offsets,
        a_idx=None,
        b_nk=True,
        role="down",
        epilogue=store_epilogue,
        epilogue_args=(y, y.stride(0)),
    )
