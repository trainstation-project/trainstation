"""grouped GEMMs of the routed experts, after ScatterMoE (https://github.com/shawntan/scattermoe) and SonicMoE
(https://github.com/Dao-AILab/sonic-moe)"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, replace
from typing import Any

import torch
import triton
import triton.language as tl
from triton.runtime import _allocation
from triton.runtime.errors import OutOfResources
from triton.tools.tensor_descriptor import TensorDescriptor


logger = logging.getLogger(__name__)


EPILOGUE_STORE = 0
EPILOGUE_SWIGLU = 1
EPILOGUE_SWIGLU_BACKWARD = 2


@dataclass(frozen=True)
class _Features:
    tma: bool
    tma_gather: bool
    warp_specialize: bool
    num_sms: int
    arch: str


@functools.cache
def _features(device_index: int) -> _Features:
    props = torch.cuda.get_device_properties(device_index)
    num_sms = props.multi_processor_count

    if torch.version.hip is not None:
        return _Features(tma=False, tma_gather=False, warp_specialize=False, num_sms=num_sms, arch="amd")
    if props.major == 10:
        return _Features(tma=True, tma_gather=True, warp_specialize=True, num_sms=num_sms, arch="sm100")
    if props.major == 9:
        return _Features(tma=True, tma_gather=False, warp_specialize=True, num_sms=num_sms, arch="sm90")

    return _Features(tma=False, tma_gather=False, warp_specialize=False, num_sms=num_sms, arch="other")


def _pointer_loads(features: _Features) -> _Features:
    return replace(features, tma=False, tma_gather=False, warp_specialize=False)


def _dtype_features(features: _Features, dtype: torch.dtype) -> _Features:
    if dtype == torch.float32:
        return replace(_pointer_loads(features), arch="fp32")

    return features


def _input_precision(dtype: torch.dtype) -> str:
    if dtype == torch.float32 and torch.version.hip is None and torch.get_float32_matmul_precision() != "highest":
        return "tf32"

    return "ieee"


@dataclass(frozen=True)
class _MConfig:
    block_m: int
    block_n: int
    block_k: int
    epilogue_subtile: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True)
class _KConfig:
    block_p: int
    block_q: int
    block_m: int
    num_warps: int
    num_stages: int


# fixed configs, no autotuning: the same bits on every rank and run
# TODO tune sm90 on H100
_M_CONFIGS = {
    "sm100": {
        "gate_up": _MConfig(128, 256, 64, 8, 8, 4),
        "down": _MConfig(128, 256, 64, 2, 8, 4),
        "dh": _MConfig(128, 128, 64, 8, 8, 4),
        "dx": _MConfig(128, 256, 64, 2, 8, 4),
    },
    "sm90": {
        "gate_up": _MConfig(128, 256, 64, 1, 8, 3),
        "down": _MConfig(128, 256, 64, 1, 8, 3),
        "dh": _MConfig(128, 128, 64, 8, 8, 3),
        "dx": _MConfig(128, 256, 64, 1, 8, 3),
    },
    "amd": {
        "gate_up": _MConfig(256, 128, 32, 1, 8, 3),
        "down": _MConfig(256, 128, 32, 1, 8, 3),
        "dh": _MConfig(256, 128, 32, 8, 8, 3),
        "dx": _MConfig(128, 256, 32, 1, 8, 3),
    },
    "other": dict.fromkeys(("gate_up", "down", "dh", "dx"), _MConfig(128, 128, 64, 1, 8, 2)),
    "fp32": dict.fromkeys(("gate_up", "down", "dh", "dx"), _MConfig(64, 64, 32, 1, 4, 3)),
}
_K_CONFIGS = {
    "sm100": {"dw_down": _KConfig(128, 256, 64, 4, 3), "dw_up": _KConfig(256, 128, 64, 4, 3)},
    "sm90": dict.fromkeys(("dw_down", "dw_up"), _KConfig(128, 128, 64, 8, 3)),
    "amd": {"dw_down": _KConfig(128, 256, 32, 4, 2), "dw_up": _KConfig(128, 256, 32, 4, 3)},
    "other": dict.fromkeys(("dw_down", "dw_up"), _KConfig(128, 128, 64, 8, 2)),
    "fp32": dict.fromkeys(("dw_down", "dw_up"), _KConfig(64, 64, 32, 4, 2)),
}
_LONG_SEGMENT_ROWS = 1024
_K_CONFIGS_LONG_SEGMENTS = {
    "sm100": {"dw_down": _KConfig(128, 256, 128, 8, 2), "dw_up": _KConfig(256, 128, 128, 8, 2)},
}

# a launch that runs out of shared memory retries with fewer stages
_REDUCED_NUM_STAGES: dict[tuple, int] = {}


def _launch(kernel, grid: tuple[int], key: tuple, num_stages: int, args: tuple, kwargs: dict[str, Any]) -> None:
    num_stages = _REDUCED_NUM_STAGES.get(key, num_stages)

    while True:
        try:
            kernel[grid](*args, **kwargs, num_stages=num_stages)
            return
        except OutOfResources:
            if num_stages <= 2:
                raise

            num_stages -= 1
            _REDUCED_NUM_STAGES[key] = num_stages
            logger.warning(
                f"ScatterMoE: {kernel.__name__} {key} exceeds GPU resources, retrying with {num_stages} stages"
            )


def _descriptor_workspace(size: int, alignment: int, stream: int | None) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _clamp_block(block: int, size: int, minimum: int) -> int:
    return min(block, max(minimum, triton.next_power_of_2(size)))


@functools.cache
def _m_launch_config(arch: str, role: str, N: int, K: int) -> _MConfig:
    config = _M_CONFIGS[arch][role]
    block_n = _clamp_block(config.block_n, N, 32)

    return _MConfig(
        block_m=config.block_m,
        block_n=block_n,
        block_k=_clamp_block(config.block_k, K, 16),
        epilogue_subtile=min(config.epilogue_subtile, block_n // 16),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )


def _padded(size: int, block: int) -> int:
    return triton.cdiv(size, block) * block


@functools.cache
def _k_launch_config(arch: str, role: str, P: int, Q: int, long_segments: bool) -> _KConfig:
    configs = _K_CONFIGS_LONG_SEGMENTS if long_segments else _K_CONFIGS
    config = configs.get(arch, _K_CONFIGS[arch])[role]
    block_p = _clamp_block(config.block_p, P, 32)
    block_q = _clamp_block(config.block_q, Q, 32)

    if arch == "sm100" and _padded(P, block_q) * _padded(Q, block_p) < _padded(P, block_p) * _padded(Q, block_q):
        block_p, block_q = block_q, block_p

    return _KConfig(
        block_p=block_p,
        block_q=block_q,
        block_m=config.block_m,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )


# TMA needs 16-byte aligned bases and strides
_TMA_ALIGNMENT = 16


def _tma_aligned(*tensors: torch.Tensor) -> bool:
    return all(t.data_ptr() % _TMA_ALIGNMENT == 0 for t in tensors)


@functools.cache
def _warn_pointer_loads(reason: str) -> None:
    logger.warning(f"ScatterMoE: {reason}, the grouped GEMMs that read them use pointer loads instead of TMA (slower)")


@triton.jit
def _m_tile_table_kernel(
    expert_offsets_ptr, table_ptr, E: tl.constexpr, E_POW2: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_T: tl.constexpr
):
    e = tl.program_id(0)
    experts = tl.arange(0, E_POW2)
    starts = tl.load(expert_offsets_ptr + experts, mask=experts < E, other=0)
    ends = tl.load(expert_offsets_ptr + experts + 1, mask=experts < E, other=0)
    num_tiles = tl.cdiv(ends - starts, BLOCK_M)
    first_tile = tl.sum(tl.where(experts < e, num_tiles, 0))

    if e == E - 1:
        tl.store(table_ptr, tl.sum(num_tiles))

    start = tl.load(expert_offsets_ptr + e)
    end = tl.load(expert_offsets_ptr + e + 1)
    expert_tiles = tl.cdiv(end - start, BLOCK_M)

    for t0 in tl.range(0, expert_tiles, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        mask = t < expert_tiles
        entry = table_ptr + 1 + 3 * (first_tile + t)
        tl.store(entry, tl.full((BLOCK_T,), e, tl.int32), mask=mask)
        tl.store(entry + 1, start + t * BLOCK_M, mask=mask)
        tl.store(entry + 2, tl.full((BLOCK_T,), end, tl.int32), mask=mask)


def m_tile_rows(role: str, device_index: int, dtype: torch.dtype) -> int:
    """BLOCK_M of the varlen-M GEMM `role` on this device"""
    return _M_CONFIGS[_dtype_features(_features(device_index), dtype).arch][role].block_m


def m_tile_table_size(num_rows: int, num_experts: int, block_m: int) -> int:
    return 1 + 3 * (triton.cdiv(num_rows, block_m) + num_experts)


def m_tile_table(expert_offsets: torch.Tensor, table: torch.Tensor, block_m: int) -> None:
    """M tiles of `block_m` rows within one expert: `table[0]` is the tile count, tile `t` is (expert, first row, row
    end) at `table[1 + 3 * t : 4 + 3 * t]`"""

    E = expert_offsets.numel() - 1
    _m_tile_table_kernel[(E,)](
        expert_offsets, table, E=E, E_POW2=triton.next_power_of_2(E), BLOCK_M=block_m, BLOCK_T=64, num_warps=1
    )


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
def _m_epilogue_part(
    acc,
    n0,
    offs_m,
    m_mask,
    s,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    sa_ptr,
    stride_sm,
    N: tl.constexpr,
    EPILOGUE: tl.constexpr,
    STORE_SA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EPI_N: tl.constexpr,
):
    """columns n0 : n0 + EPI_N of one M tile, returns the partial dL/ds of its rows"""

    row_offsets = offs_m[:, None].to(tl.int64)
    ds = tl.zeros((BLOCK_M,), dtype=tl.float32)

    if EPILOGUE == 0:
        offs_n = n0 + tl.arange(0, EPI_N)
        tl.store(
            c_ptr + row_offsets * stride_cm + offs_n[None, :],
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & (offs_n[None, :] < N),
        )
    elif EPILOGUE == 1:
        # the activation from the fp32 acc, not from the rounded h
        offs_n = n0 + tl.arange(0, EPI_N)
        h = acc.to(h_ptr.dtype.element_ty)
        tl.store(h_ptr + row_offsets * stride_hm + offs_n[None, :], h, mask=m_mask[:, None] & (offs_n[None, :] < N))

        gate, up = acc.reshape(BLOCK_M, EPI_N // 2, 2).split()
        act = gate * tl.sigmoid(gate) * up
        offs_f = n0 // 2 + tl.arange(0, EPI_N // 2)
        tl.store(
            c_ptr + row_offsets * stride_cm + offs_f[None, :],
            act.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & (offs_f[None, :] < N // 2),
        )
    else:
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
        tl.store(
            c_ptr + row_offsets * stride_cm + offs_f[None, :], _pack_pairs(d_gate, d_up, pairs.dtype), mask=f_mask
        )

        if STORE_SA:
            # the same 8-byte stores as dL/dh, so no layout conversion
            offs_sa = n0 + tl.max_contiguous(tl.arange(0, EPI_N), 4)
            tl.store(
                sa_ptr + row_offsets * stride_sm + offs_sa[None, :],
                (act * s[:, None]).to(sa_ptr.dtype.element_ty),
                mask=f_mask,
            )

    return ds


@triton.jit
def _m_epilogue_parts(
    acc,
    n0,
    offs_m,
    m_mask,
    s,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    sa_ptr,
    stride_sm,
    N: tl.constexpr,
    EPILOGUE: tl.constexpr,
    STORE_SA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COLS: tl.constexpr,
    PARTS: tl.constexpr,
):
    if PARTS == 1:
        ds = _m_epilogue_part(
            acc,
            n0,
            offs_m,
            m_mask,
            s,
            c_ptr,
            stride_cm,
            h_ptr,
            stride_hm,
            sa_ptr,
            stride_sm,
            N,
            EPILOGUE,
            STORE_SA,
            BLOCK_M,
            COLS,
        )
    else:
        left, right = _split_cols(acc, BLOCK_M, COLS)
        ds = _m_epilogue_parts(
            left,
            n0,
            offs_m,
            m_mask,
            s,
            c_ptr,
            stride_cm,
            h_ptr,
            stride_hm,
            sa_ptr,
            stride_sm,
            N,
            EPILOGUE,
            STORE_SA,
            BLOCK_M,
            COLS // 2,
            PARTS // 2,
        )
        ds += _m_epilogue_parts(
            right,
            n0 + COLS // 2,
            offs_m,
            m_mask,
            s,
            c_ptr,
            stride_cm,
            h_ptr,
            stride_hm,
            sa_ptr,
            stride_sm,
            N,
            EPILOGUE,
            STORE_SA,
            BLOCK_M,
            COLS // 2,
            PARTS // 2,
        )
    return ds


@triton.jit
def _m_epilogue(
    acc,
    n_block,
    row_start,
    row_end,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    sa_ptr,
    stride_sm,
    scores_ptr,
    s_idx_ptr,
    ds_ptr,
    N: tl.constexpr,
    EPILOGUE: tl.constexpr,
    STORE_SA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
):
    offs_m = row_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < row_end

    if EPILOGUE == 2:
        flat = tl.load(s_idx_ptr + offs_m, mask=m_mask, other=0)
        s = tl.load(scores_ptr + flat, mask=m_mask, other=0.0).to(tl.float32)
    else:
        flat = offs_m
        s = tl.zeros((BLOCK_M,), dtype=tl.float32)

    n0 = n_block * BLOCK_N
    ds = _m_epilogue_parts(
        acc,
        n0,
        offs_m,
        m_mask,
        s,
        c_ptr,
        stride_cm,
        h_ptr,
        stride_hm,
        sa_ptr,
        stride_sm,
        N,
        EPILOGUE,
        STORE_SA,
        BLOCK_M,
        BLOCK_N,
        EPILOGUE_SUBTILE,
    )

    if EPILOGUE == 2:
        # per N tile partials, summed in a fixed order after the GEMM
        NUM_N: tl.constexpr = tl.cdiv(N, BLOCK_N)
        tl.store(ds_ptr + flat.to(tl.int64) * NUM_N + n_block, ds, mask=m_mask)


@triton.jit
def _grouped_gemm_m_kernel(
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    sa_ptr,
    stride_sm,
    scores_ptr,
    s_idx_ptr,
    ds_ptr,
    tile_table_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    B_NK: tl.constexpr,
    EPILOGUE: tl.constexpr,
    STORE_SA: tl.constexpr,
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
            _m_epilogue(
                acc,
                epi_tile % num_n,
                epi_row_start,
                epi_row_end,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                sa_ptr,
                stride_sm,
                scores_ptr,
                s_idx_ptr,
                ds_ptr,
                N,
                EPILOGUE,
                STORE_SA,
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
            _m_epilogue(
                acc,
                tile % num_n,
                row_start,
                row_end,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                sa_ptr,
                stride_sm,
                scores_ptr,
                s_idx_ptr,
                ds_ptr,
                N,
                EPILOGUE,
                STORE_SA,
                BLOCK_M,
                BLOCK_N,
                EPILOGUE_SUBTILE,
            )


def grouped_gemm_m(
    a: torch.Tensor,
    w: torch.Tensor,
    tile_table: torch.Tensor,
    *,
    a_idx: torch.Tensor | None,
    b_nk: bool,
    c: torch.Tensor,
    role: str,
    epilogue: int = EPILOGUE_STORE,
    h: torch.Tensor | None = None,
    sa: torch.Tensor | None = None,
    scores: torch.Tensor | None = None,
    s_idx: torch.Tensor | None = None,
    ds: torch.Tensor | None = None,
    features: _Features | None = None,
) -> None:
    """`c[r] = a[a_idx[r]] @ W[e]^T` (`b_nk`) or `a[a_idx[r]] @ W[e]` for the rows `r` of expert `e`.
    EPILOGUE_SWIGLU also writes the pre-activation `h` and stores `silu(gate) * up` in `c`. EPILOGUE_SWIGLU_BACKWARD
    reads `h` and writes dL/dh to `c`, `s * silu(gate) * up` to `sa` and dL/ds to `ds`.
    """

    if features is None:
        features = _features(a.device.index)

    features = _dtype_features(features, a.dtype)

    if features.tma and not _tma_aligned(a, w):
        _warn_pointer_loads("an input or weight is not 16-byte aligned")
        features = _pointer_loads(features)

    E, R, C = w.shape
    N, K = (R, C) if b_nk else (C, R)
    M = c.size(0)
    config = _m_launch_config(features.arch, role, N, K)
    gather_a = a_idx is not None
    tma_gather = gather_a and features.tma_gather
    persistent = features.warp_specialize and (tma_gather or not gather_a)
    block_m, block_n, block_k = config.block_m, config.block_n, config.block_k

    if features.tma:
        a_desc = TensorDescriptor.from_tensor(a, [1, block_k] if gather_a else [block_m, block_k])
        if b_nk:
            w_desc = TensorDescriptor.from_tensor(w.view(E * R, C), [block_n, block_k])
        else:
            w_desc = TensorDescriptor.from_tensor(w, [1, block_k, block_n])
    else:
        a_desc, w_desc = a, w

    backward = epilogue == EPILOGUE_SWIGLU_BACKWARD
    num_n = triton.cdiv(N, block_n)
    ds_partials = torch.empty(M, num_n, device=a.device, dtype=torch.float32) if backward else c
    if backward:
        pair_dtype = {torch.bfloat16: torch.int32, torch.float32: torch.int64}[h.dtype]
        c, h = c.view(pair_dtype), h.view(pair_dtype)

    num_tiles = (triton.cdiv(M, block_m) + E) * num_n
    grid = (min(num_tiles, features.num_sms) if persistent else num_tiles,)
    meta = dict(
        N=N,
        K=K,
        GATHER_A=gather_a,
        TMA=features.tma,
        TMA_GATHER=tma_gather,
        B_NK=b_nk,
        EPILOGUE=epilogue,
        STORE_SA=sa is not None,
        INPUT_PRECISION=_input_precision(a.dtype),
        PERSISTENT=persistent,
        NUM_SMS=features.num_sms,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        EPILOGUE_SUBTILE=config.epilogue_subtile,
        num_warps=config.num_warps,
    )

    _launch(
        _grouped_gemm_m_kernel,
        grid,
        tuple(meta.values()),
        config.num_stages,
        (
            a_desc,
            a,
            a.stride(0),
            a_idx if gather_a else tile_table,
            w_desc,
            w,
            c,
            c.stride(0),
            c if h is None else h,
            0 if h is None else h.stride(0),
            c if sa is None else sa,
            0 if sa is None else sa.stride(0),
            c if scores is None else scores,
            tile_table if s_idx is None else s_idx,
            ds_partials,
            tile_table,
        ),
        meta,
    )

    if backward:
        torch.sum(ds_partials, dim=1, out=ds)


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
    *,
    l_idx: torch.Tensor | None,
    r_idx: torch.Tensor | None,
    dw: torch.Tensor,
    role: str,
    features: _Features | None = None,
) -> None:
    """`dw[e] = L_e^T @ R_e` over the rows of expert `e`, one of `l` and `r` is gathered"""

    assert (l_idx is None) != (r_idx is None), "exactly one operand is gathered"

    if features is None:
        features = _features(l.device.index)

    features = _dtype_features(features, l.dtype)

    if features.tma and not _tma_aligned(l, r):
        _warn_pointer_loads("an input or upstream gradient is not 16-byte aligned")
        features = _pointer_loads(features)

    gather_l = l_idx is not None
    E, P, Q = dw.shape
    num_rows = (r if gather_l else l).size(0)
    config = _k_launch_config(features.arch, role, P, Q, num_rows >= _LONG_SEGMENT_ROWS * E)
    tma_gather = features.tma_gather
    persistent = features.warp_specialize and tma_gather
    block_m, block_p, block_q = config.block_m, config.block_p, config.block_q

    if tma_gather:
        l_desc = TensorDescriptor.from_tensor(l, [1, block_p] if gather_l else [block_m, block_p])
        r_desc = TensorDescriptor.from_tensor(r, [block_m, block_q] if gather_l else [1, block_q])
    else:
        l_desc, r_desc = l, r

    # only for this launch: the caller's allocator stays
    allocator = _allocation._allocator.set(_descriptor_workspace) if features.tma else None

    num_tiles = E * triton.cdiv(P, block_p) * triton.cdiv(Q, block_q)
    grid = (min(num_tiles, features.num_sms) if persistent else num_tiles,)
    meta = dict(
        P=P,
        Q=Q,
        E=E,
        GATHER_L=gather_l,
        TMA_GATHER=tma_gather,
        EXPERT_DESC=features.tma,
        INPUT_PRECISION=_input_precision(l.dtype),
        PERSISTENT=persistent,
        NUM_SMS=features.num_sms,
        BLOCK_P=block_p,
        BLOCK_Q=block_q,
        BLOCK_M=block_m,
        num_warps=config.num_warps,
    )

    try:
        _launch(
            _grouped_gemm_k_kernel,
            grid,
            tuple(meta.values()),
            config.num_stages,
            (
                l_desc,
                l,
                l.stride(0),
                r_desc,
                r,
                r.stride(0),
                l_idx if gather_l else r_idx,
                dw,
                expert_offsets,
            ),
            meta,
        )
    finally:
        if allocator is not None:
            _allocation._allocator.reset(allocator)
