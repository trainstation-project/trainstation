"""tile configs of the grouped GEMMs"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import torch
import triton


@functools.cache
def gemm_target(device_index: int, dtype: torch.dtype) -> tuple[str, int]:
    """the config preset of `dtype` on the device and its number of SMs (CUs on AMD)"""

    props = torch.cuda.get_device_properties(device_index)
    if dtype == torch.float32:
        preset = "fp32"
    elif torch.version.hip is not None:
        preset = "amd"
    else:
        preset = {10: "sm100", 9: "sm90"}.get(props.major, "other")
    return preset, props.multi_processor_count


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
LONG_SEGMENT_ROWS = 1024
_K_CONFIGS_LONG_SEGMENTS = {
    "sm100": {"dw_down": _KConfig(128, 256, 128, 8, 2), "dw_up": _KConfig(256, 128, 128, 8, 2)},
}


def m_tile_rows(device_index: int, dtype: torch.dtype) -> dict[str, int]:
    """BLOCK_M of every varlen-M GEMM role"""

    preset, _ = gemm_target(device_index, dtype)
    return {role: config.block_m for role, config in _M_CONFIGS[preset].items()}


def m_tile_cols(role: str, a: torch.Tensor, N: int, K: int) -> int:
    """BLOCK_N of the varlen-M GEMM `role` with the operand `a`"""

    preset, _ = gemm_target(a.device.index, a.dtype)
    return m_config(preset, role, N, K).block_n


def _clamp_block(block: int, size: int, minimum: int) -> int:
    return min(block, max(minimum, triton.next_power_of_2(size)))


@functools.cache
def m_config(preset: str, role: str, N: int, K: int) -> _MConfig:
    config = _M_CONFIGS[preset][role]
    block_n = _clamp_block(config.block_n, N, 32)

    return replace(
        config,
        block_n=block_n,
        block_k=_clamp_block(config.block_k, K, 16),
        epilogue_subtile=min(config.epilogue_subtile, block_n // 16),
    )


def _padded(size: int, block: int) -> int:
    return triton.cdiv(size, block) * block


@functools.cache
def k_config(preset: str, role: str, P: int, Q: int, long_segments: bool) -> _KConfig:
    configs = _K_CONFIGS_LONG_SEGMENTS if long_segments else _K_CONFIGS
    config = configs.get(preset, _K_CONFIGS[preset])[role]
    block_p = _clamp_block(config.block_p, P, 32)
    block_q = _clamp_block(config.block_q, Q, 32)

    if preset == "sm100" and _padded(P, block_q) * _padded(Q, block_p) < _padded(P, block_p) * _padded(Q, block_q):
        block_p, block_q = block_q, block_p

    return replace(config, block_p=block_p, block_q=block_q)
