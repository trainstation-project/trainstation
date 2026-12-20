"""the backward of the routed experts: the gradient of the down projection with the SwiGLU backward in its epilogue,
the gradient of the tokens and the weight gradients"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from trainstation.modeling_utils.mlp_blocks.scattermoe.config import m_tile_cols
from trainstation.modeling_utils.mlp_blocks.scattermoe.grouped_gemm import (
    column_parts,
    grouped_gemm_k,
    grouped_gemm_m,
    store_epilogue,
)


@triton.jit
def _unpack_pairs(pairs):
    # a (gate, up) pair as one integer, gate in the low half
    if pairs.dtype.primitive_bitwidth == 32:
        gate = (pairs << 16).to(tl.float32, bitcast=True)
        up = (pairs & -65536).to(tl.float32, bitcast=True)
    else:
        gate = pairs.to(tl.int32).to(tl.float32, bitcast=True)
        up = (pairs >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    return gate, up


@triton.jit
def _pack_pairs(gate, up, PAIR: tl.constexpr):
    if PAIR.primitive_bitwidth == 32:
        low = gate.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
        high = up.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
        return low | (high << 16)
    else:
        low = gate.to(tl.uint32, bitcast=True).to(tl.int64)
        high = up.to(tl.uint32, bitcast=True).to(tl.int64)
        return low | (high << 32)


@triton.jit
def _swiglu_backward_part(acc, n0, part_args, N: tl.constexpr, BLOCK_M: tl.constexpr, EPI_N: tl.constexpr):
    offs_m, m_mask, s, dh_ptr, stride_dhm, h_ptr, stride_hm, sa_ptr, stride_sam = part_args
    row_offsets = offs_m[:, None].to(tl.int64)

    # acc is dL/da / s, dL/ds is taken from it in fp32 as it can cancel
    offs_f = n0 + tl.arange(0, EPI_N)
    f_mask = m_mask[:, None] & (offs_f[None, :] < N)
    pairs = tl.load(h_ptr + row_offsets * stride_hm + offs_f[None, :], mask=f_mask, other=0)
    gate, up = _unpack_pairs(pairs)

    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    act = silu * up
    ds = tl.sum(acc * act, axis=1)

    da = acc * s[:, None]
    d_gate = da * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    d_up = da * silu
    tl.store(dh_ptr + row_offsets * stride_dhm + offs_f[None, :], _pack_pairs(d_gate, d_up, pairs.dtype), mask=f_mask)

    if sa_ptr is not None:
        # the same 8-byte stores as dL/dh, so no layout conversion
        offs_sa = n0 + tl.max_contiguous(tl.arange(0, EPI_N), 4)
        tl.store(
            sa_ptr + row_offsets * stride_sam + offs_sa[None, :],
            (act * s[:, None]).to(sa_ptr.dtype.element_ty),
            mask=f_mask,
        )

    return ds


@triton.jit
def _swiglu_backward_epilogue(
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
    dh_ptr, stride_dhm, h_ptr, stride_hm, sa_ptr, stride_sam, scores_ptr, s_idx_ptr, ds_ptr = epilogue_args
    flat = tl.load(s_idx_ptr + offs_m, mask=m_mask, other=0)
    s = tl.load(scores_ptr + flat, mask=m_mask, other=0.0).to(tl.float32)

    part_args = (offs_m, m_mask, s, dh_ptr, stride_dhm, h_ptr, stride_hm, sa_ptr, stride_sam)
    ds = column_parts(acc, n_block * BLOCK_N, _swiglu_backward_part, part_args, N, BLOCK_M, BLOCK_N, EPILOGUE_SUBTILE)

    # per N tile partials, summed in a fixed order after the GEMM
    NUM_N: tl.constexpr = tl.cdiv(N, BLOCK_N)
    tl.store(ds_ptr + flat.to(tl.int64) * NUM_N + n_block, ds, mask=m_mask)


@torch.library.custom_op("trainstation::scattermoe_down_projection_backward", mutates_args={"dh", "sa", "ds"})
def down_projection_backward(
    grad_output: torch.Tensor,
    down_weight: torch.Tensor,
    expert_offsets: torch.Tensor,
    x_idx: torch.Tensor,
    h: torch.Tensor,
    scores: torch.Tensor,
    s_idx: torch.Tensor,
    dh: torch.Tensor,
    sa: torch.Tensor | None,
    ds: torch.Tensor,
) -> None:
    """from `grad_output[x_idx[r]] @ down_weight[e]` of the rows `r` of expert `e` and the pre-activation `h`: dL/dh to
    `dh`, `s * silu(gate) * up` to `sa` for the gradient of the down projection weight, and dL/ds to `ds` in the order
    of the routing slots `s_idx`"""

    M, F = h.size(0), down_weight.size(2)
    num_n = triton.cdiv(F, m_tile_cols("dh", grad_output, F, down_weight.size(1)))
    ds_partials = torch.empty(M, num_n, device=h.device, dtype=torch.float32)
    pair = {torch.bfloat16: torch.int32, torch.float32: torch.int64}[h.dtype]
    dh_pairs, h_pairs = dh.view(pair), h.view(pair)

    grouped_gemm_m(
        grad_output,
        down_weight,
        expert_offsets,
        a_idx=x_idx,
        b_nk=False,
        role="dh",
        epilogue=_swiglu_backward_epilogue,
        epilogue_args=(
            dh_pairs,
            dh_pairs.stride(0),
            h_pairs,
            h_pairs.stride(0),
            sa,
            0 if sa is None else sa.stride(0),
            scores,
            s_idx,
            ds_partials,
        ),
    )
    torch.sum(ds_partials, dim=1, out=ds)


@torch.library.custom_op("trainstation::scattermoe_up_projection_backward", mutates_args={"dx"})
def up_projection_backward(
    dh: torch.Tensor, up_weight: torch.Tensor, expert_offsets: torch.Tensor, dx: torch.Tensor
) -> None:
    """dL/dx of the grouped rows: `dx[r] = dh[r] @ up_weight[e]` for the rows `r` of expert `e`"""

    grouped_gemm_m(
        dh,
        up_weight,
        expert_offsets,
        a_idx=None,
        b_nk=False,
        role="dx",
        epilogue=store_epilogue,
        epilogue_args=(dx, dx.stride(0)),
    )


@torch.library.custom_op("trainstation::scattermoe_down_weight_gradient", mutates_args={"dw"})
def down_weight_gradient(
    grad_output: torch.Tensor, sa: torch.Tensor, expert_offsets: torch.Tensor, x_idx: torch.Tensor, dw: torch.Tensor
) -> None:
    """`dw[e] = grad_output[x_idx[rows of e]]^T @ sa[rows of e]`"""

    grouped_gemm_k(grad_output, sa, expert_offsets, x_idx, gather_l=True, dw=dw, role="dw_down")


@torch.library.custom_op("trainstation::scattermoe_up_weight_gradient", mutates_args={"dw"})
def up_weight_gradient(
    dh: torch.Tensor, x: torch.Tensor, expert_offsets: torch.Tensor, x_idx: torch.Tensor, dw: torch.Tensor
) -> None:
    """`dw[e] = dh[rows of e]^T @ x[x_idx[rows of e]]`"""

    grouped_gemm_k(dh, x, expert_offsets, x_idx, gather_l=False, dw=dw, role="dw_up")
