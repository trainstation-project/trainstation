"""grouped GEMMs over the expert-sorted rows of the routed experts, after ScatterMoE
(https://github.com/shawntan/scattermoe) and SonicMoE (https://github.com/Dao-AILab/sonic-moe)

the varlen-M GEMM (`grouped_gemm_m`) computes a row tile of one expert at a time and passes it to an epilogue (a Triton
function, see `store_epilogue`), the varlen-K GEMM (`grouped_gemm_k`) computes the weight gradient of every expert"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl
from triton.runtime import _allocation
from triton.tools.tensor_descriptor import TensorDescriptor

from trainstation.modeling_utils.mlp_blocks.scattermoe.config import (
    LONG_SEGMENT_ROWS,
    gemm_target,
    k_config,
    m_config,
    m_tile_rows,
)


logger = logging.getLogger(__name__)


def _input_precision(dtype: torch.dtype) -> str:
    if dtype == torch.float32 and torch.version.hip is None and torch.get_float32_matmul_precision() != "highest":
        return "tf32"

    return "ieee"


def _use_tma(preset: str, a: torch.Tensor, b: torch.Tensor) -> bool:
    if preset not in ("sm100", "sm90"):
        return False
    # the strides are aligned (D and F are multiples of 8), the base of a view may not be
    if a.data_ptr() % 16 or b.data_ptr() % 16:
        _warn_pointer_loads()
        return False
    return True


@functools.cache
def _warn_pointer_loads() -> None:
    logger.warning("ScatterMoE: GEMM input is not 16-byte aligned, using pointer loads instead of TMA (slower)")


# only the pipelining is tuned (the tiles are fixed in `config.py`), it doesn't change the bits; configs that don't fit
# in shared memory are skipped
_PIPELINE_CONFIGS = [
    triton.Config({}, num_warps=num_warps, num_stages=num_stages) for num_warps in (4, 8) for num_stages in (2, 3, 4)
]


def _descriptor_workspace(size: int, alignment: int, stream: int | None) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


@triton.jit
def _m_tile_table_kernel(
    expert_offsets_ptr,
    table_ptr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """the tiles of BLOCK_M rows of expert BLOCK_ID, a program per expert writes BLOCK_SIZE of its tiles at a time"""

    BLOCK_ID = tl.program_id(0)
    experts = tl.arange(0, E_POW2)
    starts = tl.load(expert_offsets_ptr + experts, mask=experts < E, other=0)
    ends = tl.load(expert_offsets_ptr + experts + 1, mask=experts < E, other=0)
    num_tiles = tl.cdiv(ends - starts, BLOCK_M)
    first_tile = tl.sum(tl.where(experts < BLOCK_ID, num_tiles, 0))

    if BLOCK_ID == E - 1:
        tl.store(table_ptr, tl.sum(num_tiles))

    start = tl.load(expert_offsets_ptr + BLOCK_ID)
    end = tl.load(expert_offsets_ptr + BLOCK_ID + 1)
    expert_tiles = tl.cdiv(end - start, BLOCK_M)

    for _BLOCK in tl.range(0, expert_tiles, BLOCK_SIZE):
        BLOCK = _BLOCK + tl.arange(0, BLOCK_SIZE)
        MASK = BLOCK < expert_tiles

        entry = table_ptr + 1 + 3 * (first_tile + BLOCK)
        tl.store(entry, tl.full((BLOCK_SIZE,), BLOCK_ID, tl.int32), mask=MASK)
        tl.store(entry + 1, start + BLOCK * BLOCK_M, mask=MASK)
        tl.store(entry + 2, tl.full((BLOCK_SIZE,), end, tl.int32), mask=MASK)


@torch.library.custom_op("trainstation::scattermoe_m_tile_table", mutates_args={"table"})
def _m_tile_table(expert_offsets: torch.Tensor, table: torch.Tensor, block_m: int) -> None:
    """M tiles of `block_m` rows within one expert: `table[0]` is the tile count, tile `t` is (expert, first row, row
    end) at `table[1 + 3 * t : 4 + 3 * t]`"""

    E = expert_offsets.numel() - 1
    _m_tile_table_kernel[(E,)](
        expert_offsets_ptr=expert_offsets,
        table_ptr=table,
        E=E,
        E_POW2=triton.next_power_of_2(E),
        BLOCK_M=block_m,
        BLOCK_SIZE=64,
        num_warps=1,
    )


def m_tile_tables(expert_offsets: torch.Tensor, num_rows: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """the M tile table of every role, roles with the same BLOCK_M share one"""

    device = expert_offsets.device
    num_experts = expert_offsets.numel() - 1
    rows_by_role = m_tile_rows(device.index, dtype)
    tables = {}
    for rows in set(rows_by_role.values()):
        size = 1 + 3 * (triton.cdiv(num_rows, rows) + num_experts)
        tables[rows] = torch.empty(size, dtype=torch.int32, device=device)
        _m_tile_table(expert_offsets, tables[rows], rows)
    return {role: tables[rows] for role, rows in rows_by_role.items()}


@triton.jit
def _expert_tile(m_tile, tile_table_ptr):
    entry = tile_table_ptr + 1 + 3 * m_tile
    return tl.load(entry), tl.load(entry + 1), tl.load(entry + 2)


@triton.jit
def _a_rows(offs_m, row_end, a_idx_ptr, GATHER_A: tl.constexpr, TMA_GATHER: tl.constexpr):
    if GATHER_A:
        if TMA_GATHER:
            # row -1 zero-fills
            rows = tl.load(a_idx_ptr + offs_m, mask=offs_m < row_end, other=-1)
        else:
            rows = tl.load(a_idx_ptr + offs_m, mask=offs_m < row_end, other=0)
    else:
        rows = offs_m

    return rows


@triton.jit
def _a_tile(
    rows,
    row_start,
    row_end,
    k0,
    a_desc,
    a_ptr,
    stride_am,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_k = k0 + tl.arange(0, BLOCK_K)

    if GATHER_A:
        if TMA_GATHER:
            a = a_desc.gather(rows, k0)
        else:
            a = tl.load(
                a_ptr + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :],
                mask=offs_k[None, :] < K,
                other=0.0,
            )
    elif TMA:
        # rows past row_end are masked on store
        a = a_desc.load([row_start, k0])
    else:
        a = tl.load(
            a_ptr + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :],
            mask=(rows[:, None] < row_end) & (offs_k[None, :] < K),
            other=0.0,
        )

    return a


@triton.jit
def _m_mainloop(
    e,
    row_start,
    row_end,
    n0,
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    B_NK: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_m = row_start + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    w_expert_ptr = w_ptr + e.to(tl.int64) * N * K
    rows = _a_rows(offs_m, row_end, a_idx_ptr, GATHER_A, TMA_GATHER)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = _a_tile(
            rows, row_start, row_end, k0, a_desc, a_ptr, stride_am, K, GATHER_A, TMA, TMA_GATHER, BLOCK_M, BLOCK_K
        )

        if B_NK:
            if TMA:
                b = w_desc.load([e * N + n0, k0]).T
            else:
                b = tl.load(
                    w_expert_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
                    other=0.0,
                ).T
        elif TMA:
            # 3D so the K tail zero-fills instead of reading expert e + 1
            b = w_desc.load([e, k0, n0]).reshape(BLOCK_K, BLOCK_N)
        else:
            b = tl.load(
                w_expert_ptr + offs_k[:, None] * N + offs_n[None, :],
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )

        if INPUT_PRECISION == "tf32":
            a, b = _round_to_tf32(a), _round_to_tf32(b)
        acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)

    return acc


@triton.jit
def _round_to_tf32(x):
    # tensor cores truncate TF32 operands, round to nearest like cuBLAS
    bits = x.to(tl.int32, bitcast=True)
    rounded = ((bits + 0xFFF + ((bits >> 13) & 1)) & -8192).to(tl.float32, bitcast=True)
    return tl.where(x == x, rounded, x)


@triton.jit
def _split_cols(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    return x.reshape(ROWS, 2, COLS // 2).permute(0, 2, 1).split()


@triton.jit
def column_parts(
    acc,
    n0,
    PART: tl.constexpr,
    part_args,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COLS: tl.constexpr,
    PARTS: tl.constexpr,
):
    """`PART` on each of `PARTS` column parts of `acc` (smaller parts need fewer registers), returns the sum of the row
    vectors they return"""

    if PARTS == 1:
        out = PART(acc, n0, part_args, N, BLOCK_M, COLS)
    else:
        left, right = _split_cols(acc, BLOCK_M, COLS)
        out = column_parts(left, n0, PART, part_args, N, BLOCK_M, COLS // 2, PARTS // 2)
        out += column_parts(right, n0 + COLS // 2, PART, part_args, N, BLOCK_M, COLS // 2, PARTS // 2)
    return out


@triton.jit
def _store_part(acc, n0, part_args, N: tl.constexpr, BLOCK_M: tl.constexpr, EPI_N: tl.constexpr):
    offs_m, m_mask, c_ptr, stride_cm = part_args
    offs_n = n0 + tl.arange(0, EPI_N)
    tl.store(
        c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )
    return tl.zeros((BLOCK_M,), dtype=tl.float32)


@triton.jit
def store_epilogue(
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
    """writes the tile to `c`, `epilogue_args` is `(c, c.stride(0))`"""

    c_ptr, stride_cm = epilogue_args
    part_args = (offs_m, m_mask, c_ptr, stride_cm)
    column_parts(acc, n_block * BLOCK_N, _store_part, part_args, N, BLOCK_M, BLOCK_N, EPILOGUE_SUBTILE)


@triton.autotune(
    configs=_PIPELINE_CONFIGS,
    key=[
        "N",
        "K",
        "GATHER_A",
        "TMA",
        "TMA_GATHER",
        "B_NK",
        "EPILOGUE",
        "INPUT_PRECISION",
        "PERSISTENT",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "EPILOGUE_SUBTILE",
    ],
)
@triton.jit
def _grouped_gemm_m_kernel(
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    tile_table_ptr,
    epilogue_args,
    N: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    B_NK: tl.constexpr,
    EPILOGUE: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    PERSISTENT: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
):
    num_n: tl.constexpr = tl.cdiv(N, BLOCK_N)
    total = tl.load(tile_table_ptr) * num_n

    if PERSISTENT:
        epi_tile = tl.program_id(0) - NUM_SMS
        for tile in tl.range(tl.program_id(0), total, NUM_SMS, flatten=True, warp_specialize=True):
            e, row_start, row_end = _expert_tile(tile // num_n, tile_table_ptr)
            acc = _m_mainloop(
                e,
                row_start,
                row_end,
                (tile % num_n) * BLOCK_N,
                a_desc,
                a_ptr,
                stride_am,
                a_idx_ptr,
                w_desc,
                w_ptr,
                N,
                K,
                GATHER_A,
                TMA,
                TMA_GATHER,
                B_NK,
                INPUT_PRECISION,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
            )

            epi_tile += NUM_SMS
            _, epi_row_start, epi_row_end = _expert_tile(epi_tile // num_n, tile_table_ptr)
            offs_m = epi_row_start + tl.arange(0, BLOCK_M)
            EPILOGUE(
                acc,
                epi_tile % num_n,
                offs_m,
                offs_m < epi_row_end,
                epilogue_args,
                N,
                BLOCK_M,
                BLOCK_N,
                EPILOGUE_SUBTILE,
            )
    else:
        tile = tl.program_id(0)
        if tile < total:
            e, row_start, row_end = _expert_tile(tile // num_n, tile_table_ptr)
            acc = _m_mainloop(
                e,
                row_start,
                row_end,
                (tile % num_n) * BLOCK_N,
                a_desc,
                a_ptr,
                stride_am,
                a_idx_ptr,
                w_desc,
                w_ptr,
                N,
                K,
                GATHER_A,
                TMA,
                TMA_GATHER,
                B_NK,
                INPUT_PRECISION,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
            )
            offs_m = row_start + tl.arange(0, BLOCK_M)
            EPILOGUE(acc, tile % num_n, offs_m, offs_m < row_end, epilogue_args, N, BLOCK_M, BLOCK_N, EPILOGUE_SUBTILE)


def grouped_gemm_m(
    a: torch.Tensor,
    w: torch.Tensor,
    tile_table: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    b_nk: bool,
    role: str,
    epilogue: triton.JITFunction,
    epilogue_args: tuple,
) -> None:
    """`a[a_idx[r]] @ W[e]^T` (`b_nk`) or `a[a_idx[r]] @ W[e]` for the rows `r` of expert `e`, without `a_idx` `a` is
    already grouped. `epilogue(acc, n_block, offs_m, m_mask, epilogue_args, N, BLOCK_M, BLOCK_N, EPILOGUE_SUBTILE)`
    writes every tile (see `store_epilogue`)."""

    preset, num_sms = gemm_target(a.device.index, a.dtype)
    tma = _use_tma(preset, a, w)
    E, R, C = w.shape
    N, K = (R, C) if b_nk else (C, R)
    M = a.size(0) if a_idx is None else a_idx.numel()
    config = m_config(preset, role, N, K)
    gather_a = a_idx is not None
    tma_gather = tma and gather_a and preset == "sm100"
    persistent = tma and (not gather_a or tma_gather)
    block_m, block_n, block_k = config.block_m, config.block_n, config.block_k

    if tma:
        a_desc = TensorDescriptor.from_tensor(a, [1, block_k] if gather_a else [block_m, block_k])
        if b_nk:
            w_desc = TensorDescriptor.from_tensor(w.view(E * R, C), [block_n, block_k])
        else:
            w_desc = TensorDescriptor.from_tensor(w, [1, block_k, block_n])
    else:
        a_desc, w_desc = a, w

    num_tiles = (triton.cdiv(M, block_m) + E) * triton.cdiv(N, block_n)
    grid = (min(num_tiles, num_sms) if persistent else num_tiles,)
    _grouped_gemm_m_kernel[grid](
        a_desc=a_desc,
        a_ptr=a,
        stride_am=a.stride(0),
        a_idx_ptr=a_idx if gather_a else tile_table,
        w_desc=w_desc,
        w_ptr=w,
        tile_table_ptr=tile_table,
        epilogue_args=epilogue_args,
        N=N,
        K=K,
        GATHER_A=gather_a,
        TMA=tma,
        TMA_GATHER=tma_gather,
        B_NK=b_nk,
        EPILOGUE=epilogue,
        INPUT_PRECISION=_input_precision(a.dtype),
        PERSISTENT=persistent,
        NUM_SMS=num_sms,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        EPILOGUE_SUBTILE=config.epilogue_subtile,
    )


@triton.jit
def _k_mainloop(
    start,
    end,
    p0,
    q0,
    l_desc,
    l_ptr,
    stride_lm,
    r_desc,
    r_ptr,
    stride_rm,
    idx_ptr,
    P: tl.constexpr,
    Q: tl.constexpr,
    GATHER_L: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    EXPERT_DESC: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    acc = tl.zeros((BLOCK_P, BLOCK_Q), dtype=tl.float32)
    num_steps = tl.maximum(tl.cdiv(end - start, BLOCK_M), 1)
    tl.assume(num_steps > 0)
    # gathered rows past end load as zero
    pad: tl.constexpr = -1 if TMA_GATHER else 0

    # never read the grouped operand past end: 0 * inf would leak in
    if EXPERT_DESC:
        # a descriptor dim can't be empty: an empty leading expert reads a 1-row view
        desc_rows = tl.maximum(end, 1)
        row_shift = (end == 0).to(tl.int32)
        if GATHER_L:
            r_expert_desc = tl.make_tensor_descriptor(
                r_ptr, shape=[desc_rows, Q], strides=[stride_rm, 1], block_shape=[BLOCK_M, BLOCK_Q]
            )
        else:
            l_expert_desc = tl.make_tensor_descriptor(
                l_ptr, shape=[desc_rows, P], strides=[stride_lm, 1], block_shape=[BLOCK_M, BLOCK_P]
            )

    offs_m = start + tl.arange(0, BLOCK_M)
    rows = tl.load(idx_ptr + offs_m, mask=offs_m < end, other=pad)

    for i in tl.range(num_steps):
        m0 = start + i * BLOCK_M
        cur_rows = rows
        offs_next = m0 + BLOCK_M + tl.arange(0, BLOCK_M)
        rows = tl.load(idx_ptr + offs_next, mask=offs_next < end, other=pad)
        offs_cur = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_cur < end
        offs_p = p0 + tl.arange(0, BLOCK_P)
        offs_q = q0 + tl.arange(0, BLOCK_Q)

        if GATHER_L:
            if TMA_GATHER:
                l = l_desc.gather(cur_rows, p0)
            else:
                l = tl.load(
                    l_ptr + cur_rows[:, None].to(tl.int64) * stride_lm + offs_p[None, :],
                    mask=m_mask[:, None] & (offs_p[None, :] < P),
                    other=0.0,
                )

            if EXPERT_DESC:
                r = r_expert_desc.load([m0 + row_shift, q0])
            else:
                r = tl.load(
                    r_ptr + offs_cur[:, None].to(tl.int64) * stride_rm + offs_q[None, :],
                    mask=m_mask[:, None] & (offs_q[None, :] < Q),
                    other=0.0,
                )
        else:
            if EXPERT_DESC:
                l = l_expert_desc.load([m0 + row_shift, p0])
            else:
                l = tl.load(
                    l_ptr + offs_cur[:, None].to(tl.int64) * stride_lm + offs_p[None, :],
                    mask=m_mask[:, None] & (offs_p[None, :] < P),
                    other=0.0,
                )

            if TMA_GATHER:
                r = r_desc.gather(cur_rows, q0)
            else:
                r = tl.load(
                    r_ptr + cur_rows[:, None].to(tl.int64) * stride_rm + offs_q[None, :],
                    mask=m_mask[:, None] & (offs_q[None, :] < Q),
                    other=0.0,
                )

        if INPUT_PRECISION == "tf32":
            l, r = _round_to_tf32(l), _round_to_tf32(r)
        acc = tl.dot(l.T, r, acc, input_precision=INPUT_PRECISION)

    return acc


@triton.jit
def _k_epilogue(acc, tile, dw_ptr, P: tl.constexpr, Q: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_Q: tl.constexpr):
    num_p: tl.constexpr = tl.cdiv(P, BLOCK_P)
    num_q: tl.constexpr = tl.cdiv(Q, BLOCK_Q)
    e = tile // (num_p * num_q)
    rest = tile % (num_p * num_q)
    offs_p = (rest // num_q) * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_q = (rest % num_q) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offsets = (e.to(tl.int64) * P + offs_p[:, None]) * Q + offs_q[None, :]
    tl.store(dw_ptr + offsets, acc.to(dw_ptr.dtype.element_ty), mask=(offs_p[:, None] < P) & (offs_q[None, :] < Q))


@triton.autotune(
    configs=_PIPELINE_CONFIGS,
    key=[
        "P",
        "Q",
        "E",
        "GATHER_L",
        "TMA_GATHER",
        "EXPERT_DESC",
        "INPUT_PRECISION",
        "PERSISTENT",
        "BLOCK_P",
        "BLOCK_Q",
        "BLOCK_M",
    ],
)
@triton.jit
def _grouped_gemm_k_kernel(
    l_desc,
    l_ptr,
    stride_lm,
    r_desc,
    r_ptr,
    stride_rm,
    idx_ptr,
    dw_ptr,
    expert_offsets_ptr,
    P: tl.constexpr,
    Q: tl.constexpr,
    E: tl.constexpr,
    GATHER_L: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    EXPERT_DESC: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    PERSISTENT: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    num_p: tl.constexpr = tl.cdiv(P, BLOCK_P)
    num_q: tl.constexpr = tl.cdiv(Q, BLOCK_Q)
    total = E * num_p * num_q

    if PERSISTENT:
        epi_tile = tl.program_id(0) - NUM_SMS
        for tile in tl.range(tl.program_id(0), total, NUM_SMS, flatten=True, warp_specialize=True):
            e = tile // (num_p * num_q)
            rest = tile % (num_p * num_q)
            acc = _k_mainloop(
                tl.load(expert_offsets_ptr + e),
                tl.load(expert_offsets_ptr + e + 1),
                (rest // num_q) * BLOCK_P,
                (rest % num_q) * BLOCK_Q,
                l_desc,
                l_ptr,
                stride_lm,
                r_desc,
                r_ptr,
                stride_rm,
                idx_ptr,
                P,
                Q,
                GATHER_L,
                TMA_GATHER,
                EXPERT_DESC,
                INPUT_PRECISION,
                BLOCK_P,
                BLOCK_Q,
                BLOCK_M,
            )

            epi_tile += NUM_SMS
            _k_epilogue(acc, epi_tile, dw_ptr, P, Q, BLOCK_P, BLOCK_Q)
    else:
        tile = tl.program_id(0)
        e = tile // (num_p * num_q)
        rest = tile % (num_p * num_q)
        acc = _k_mainloop(
            tl.load(expert_offsets_ptr + e),
            tl.load(expert_offsets_ptr + e + 1),
            (rest // num_q) * BLOCK_P,
            (rest % num_q) * BLOCK_Q,
            l_desc,
            l_ptr,
            stride_lm,
            r_desc,
            r_ptr,
            stride_rm,
            idx_ptr,
            P,
            Q,
            GATHER_L,
            TMA_GATHER,
            EXPERT_DESC,
            INPUT_PRECISION,
            BLOCK_P,
            BLOCK_Q,
            BLOCK_M,
        )
        _k_epilogue(acc, tile, dw_ptr, P, Q, BLOCK_P, BLOCK_Q)


def grouped_gemm_k(
    l: torch.Tensor,
    r: torch.Tensor,
    expert_offsets: torch.Tensor,
    idx: torch.Tensor,
    *,
    gather_l: bool,
    dw: torch.Tensor,
    role: str,
) -> None:
    """`dw[e] = L_e^T @ R_e` over the rows of expert `e`, `l` (`gather_l`) or `r` is gathered with `idx`"""

    preset, num_sms = gemm_target(l.device.index, l.dtype)
    tma = _use_tma(preset, l, r)
    E, P, Q = dw.shape
    num_rows = (r if gather_l else l).size(0)
    config = k_config(preset, role, P, Q, long_segments=num_rows >= LONG_SEGMENT_ROWS * E)
    tma_gather = tma and preset == "sm100"
    block_m, block_p, block_q = config.block_m, config.block_p, config.block_q

    if tma_gather:
        l_desc = TensorDescriptor.from_tensor(l, [1, block_p] if gather_l else [block_m, block_p])
        r_desc = TensorDescriptor.from_tensor(r, [block_m, block_q] if gather_l else [1, block_q])
    else:
        l_desc, r_desc = l, r

    num_tiles = E * triton.cdiv(P, block_p) * triton.cdiv(Q, block_q)
    grid = (min(num_tiles, num_sms) if tma_gather else num_tiles,)
    # only for this launch: the caller's allocator stays
    allocator = _allocation._allocator.set(_descriptor_workspace) if tma else None
    try:
        _grouped_gemm_k_kernel[grid](
            l_desc=l_desc,
            l_ptr=l,
            stride_lm=l.stride(0),
            r_desc=r_desc,
            r_ptr=r,
            stride_rm=r.stride(0),
            idx_ptr=idx,
            dw_ptr=dw,
            expert_offsets_ptr=expert_offsets,
            P=P,
            Q=Q,
            E=E,
            GATHER_L=gather_l,
            TMA_GATHER=tma_gather,
            EXPERT_DESC=tma,
            INPUT_PRECISION=_input_precision(l.dtype),
            PERSISTENT=tma_gather,
            NUM_SMS=num_sms,
            BLOCK_P=block_p,
            BLOCK_Q=block_q,
            BLOCK_M=block_m,
        )
    finally:
        if allocator is not None:
            _allocation._allocator.reset(allocator)
