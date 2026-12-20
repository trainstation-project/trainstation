from __future__ import annotations

import math

import torch
from pydantic import PrivateAttr

from trainstation.modeling_utils.base import BaseModule
from trainstation.modeling_utils.parameter import mark_parameter_as_initialized
from trainstation.modeling_utils.position_embedding.base import PositionEmbedding


class RoPE(BaseModule):
    """rotary position embedding of the attentions using RoPE, the cos / sin are computed once for all of them"""

    class Config(PositionEmbedding.Config):
        # theta of the rotation frequencies
        base: float
        # the rotated dimensions, the head_dim of the attentions using RoPE (inferred by the Transformer)
        _head_dim: int | None = PrivateAttr(None)

    def __init__(self, config: Config) -> RoPE:
        super().__init__()

        assert config._head_dim is not None, "the head_dim of RoPE is inferred, build it with `with_inferred`"

        self.config = config
        self.head_dim = config._head_dim
        self.max_position_embeddings = config.max_position_embeddings
        self.base = config.base
        self.mscale = self._get_mscale()

        self.reset_parameters()

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)

        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]

        return cos, sin

    def reset_parameters(self) -> None:
        self._set_cos_sin_cache(seq_len=self.max_position_embeddings)

    @torch.no_grad()
    def _set_cos_sin_cache(self, seq_len: int) -> None:
        self.max_seq_len_cached = seq_len

        t = torch.arange(self.max_seq_len_cached, dtype=torch.float32)
        freqs = torch.outer(t, self._get_inv_freq())

        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)

        device = self.cos_cached.device if hasattr(self, "cos_cached") else None

        self.register_buffer(
            "cos_cached", (emb.cos() * self.mscale).to(device=device, dtype=torch.float32), persistent=False
        )

        self.register_buffer(
            "sin_cached", (emb.sin() * self.mscale).to(device=device, dtype=torch.float32), persistent=False
        )

        mark_parameter_as_initialized(self.cos_cached)
        mark_parameter_as_initialized(self.sin_cached)

    def _get_mscale(self) -> float:
        return 1

    def _get_inv_freq(self) -> torch.Tensor:
        return 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) * (1 / self.head_dim)))


class YaRNScaledRoPE(RoPE):
    class Config(RoPE.Config):
        scale: float
        original_max_position_embeddings: int
        extrapolation_factor: float
        attn_factor: float
        beta_fast: int
        beta_slow: int

    def _get_mscale(self) -> float:
        # Get n-d magnitude scaling corrected for interpolation
        return _yarn_get_mscale(self.config.scale) * self.config.attn_factor

    def _get_inv_freq(self) -> torch.Tensor:
        config = self.config

        pos_freqs = self.base ** (torch.arange(0, self.head_dim, 2).float() * (1 / self.head_dim))
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (config.scale * pos_freqs)

        low, high = _yarn_find_correction_range(
            config.beta_fast, config.beta_slow, self.head_dim, self.base, config.original_max_position_embeddings
        )
        inv_freq_mask = (
            1 - _yarn_linear_ramp_mask(low, high, self.head_dim // 2).float()
        ) * config.extrapolation_factor  # Get n-d rotational scaling corrected for extrapolation
        inv_freq = inv_freq_interpolation * (1 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask

        return inv_freq


def apply_rotary_pos_emb(x: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = cos_sin
    original_dtype = x.dtype

    head_dim = x.size(-1)
    rope_dim = cos.size(-1)

    assert rope_dim <= head_dim

    cos = cos[..., None, :]
    sin = sin[..., None, :]

    if head_dim == rope_dim:
        x_rope = x
    else:
        x_nope, x_rope = x.split((head_dim - rope_dim, rope_dim), dim=-1)

    x_rope = (x_rope.float() * cos) + (_rotate_half(x_rope).float() * sin)

    if head_dim == rope_dim:
        x = x_rope
    else:
        x = torch.cat([x_nope, x_rope], dim=-1)

    return x.to(original_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


# Inverse dim formula to find dim based on number of rotations
def _yarn_find_correction_dim(num_rotations: int, dim: int, base: int, max_position_embeddings: int) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


# Find dim range bounds based on rotations
def _yarn_find_correction_range(
    low_rot: int, high_rot: int, dim: int, base: int, max_position_embeddings: int
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)  # Clamp values just in case


def _yarn_linear_ramp_mask(min: float, max: float, dim: int) -> torch.Tensor:
    if min == max:
        max += 0.001  # Prevent singularity

    linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


def _yarn_get_mscale(scale: float) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * math.log(scale) + 1.0
