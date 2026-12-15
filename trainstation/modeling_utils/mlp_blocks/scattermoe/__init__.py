"""ScatterMoE (https://github.com/shawntan/scattermoe) with the fused SwiGLU forward and backward of SonicMoE
(https://github.com/Dao-AILab/sonic-moe)"""

from __future__ import annotations

import torch

from trainstation.modeling_utils.mlp_blocks.scattermoe.backward import (
    down_projection_backward,
    down_weight_gradient,
    up_projection_backward,
    up_weight_gradient,
)
from trainstation.modeling_utils.mlp_blocks.scattermoe.forward import down_projection, up_projection
from trainstation.modeling_utils.mlp_blocks.scattermoe.grouped_gemm import m_tile_rows, m_tile_table, m_tile_table_size
from trainstation.modeling_utils.mlp_blocks.scattermoe.routing import routing_metadata
from trainstation.modeling_utils.mlp_blocks.scattermoe.token_gather_sum import token_gather_sum


_M_ROLES = ("gate_up", "down", "dh", "dx")


@torch.library.custom_op("trainstation::scattermoe_routing", mutates_args={"expert_offsets", "x_idx", "s_idx", "rev"})
def _routing(
    selected_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    x_idx: torch.Tensor,
    s_idx: torch.Tensor,
    rev: torch.Tensor,
) -> None:
    routing_metadata(selected_experts, expert_offsets, x_idx, s_idx, rev)


@torch.library.custom_op("trainstation::scattermoe_m_tile_table", mutates_args={"table"})
def _m_tile_table(expert_offsets: torch.Tensor, table: torch.Tensor, block_m: int) -> None:
    m_tile_table(expert_offsets, table, block_m)


@torch.library.custom_op("trainstation::scattermoe_up_projection", mutates_args={"act", "h"})
def _up_projection(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    tile_table: torch.Tensor,
    x_idx: torch.Tensor,
    act: torch.Tensor,
    h: torch.Tensor,
) -> None:
    up_projection(x, up_weight, tile_table, x_idx, act, h)


@torch.library.custom_op("trainstation::scattermoe_down_projection", mutates_args={"y"})
def _down_projection(act: torch.Tensor, down_weight: torch.Tensor, tile_table: torch.Tensor, y: torch.Tensor) -> None:
    down_projection(act, down_weight, tile_table, y)


@torch.library.custom_op("trainstation::scattermoe_down_projection_backward", mutates_args={"dh", "sa", "ds"})
def _down_projection_backward(
    grad_output: torch.Tensor,
    down_weight: torch.Tensor,
    tile_table: torch.Tensor,
    x_idx: torch.Tensor,
    h: torch.Tensor,
    scores: torch.Tensor,
    s_idx: torch.Tensor,
    dh: torch.Tensor,
    sa: torch.Tensor | None,
    ds: torch.Tensor,
) -> None:
    down_projection_backward(grad_output, down_weight, tile_table, x_idx, h, scores, s_idx, dh, sa, ds)


@torch.library.custom_op("trainstation::scattermoe_up_projection_backward", mutates_args={"dx"})
def _up_projection_backward(
    dh: torch.Tensor, up_weight: torch.Tensor, tile_table: torch.Tensor, dx: torch.Tensor
) -> None:
    up_projection_backward(dh, up_weight, tile_table, dx)


@torch.library.custom_op("trainstation::scattermoe_down_weight_gradient", mutates_args={"dw"})
def _down_weight_gradient(
    grad_output: torch.Tensor, sa: torch.Tensor, expert_offsets: torch.Tensor, x_idx: torch.Tensor, dw: torch.Tensor
) -> None:
    down_weight_gradient(grad_output, sa, expert_offsets, x_idx, dw)


@torch.library.custom_op("trainstation::scattermoe_up_weight_gradient", mutates_args={"dw"})
def _up_weight_gradient(
    dh: torch.Tensor, x: torch.Tensor, expert_offsets: torch.Tensor, x_idx: torch.Tensor, dw: torch.Tensor
) -> None:
    up_weight_gradient(dh, x, expert_offsets, x_idx, dw)


@torch.library.custom_op("trainstation::scattermoe_token_gather_sum", mutates_args={"out"})
def _token_gather_sum(
    y: torch.Tensor, weights: torch.Tensor | None, rev: torch.Tensor, out: torch.Tensor, top_k: int
) -> None:
    token_gather_sum(y, weights, rev, out, top_k)


def _standard_strides(t: torch.Tensor) -> torch.Tensor:
    """`t` with standard strides: a size-1 dim of a contiguous tensor may have any stride"""

    strides, step = [], 1
    for size in reversed(t.shape):
        strides.append(step)
        step *= size

    strides.reverse()

    return t if t.stride() == tuple(strides) else t.as_strided(t.shape, strides)


def _routing_metadata(
    selected_experts: torch.Tensor, num_experts: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """`routing_metadata` and the M tile table of every role"""

    device = selected_experts.device
    M = selected_experts.numel()

    expert_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    x_idx, s_idx, rev = (torch.empty(M, dtype=torch.int32, device=device) for _ in range(3))
    _routing(selected_experts, expert_offsets, x_idx, s_idx, rev)

    block_m = {role: m_tile_rows(role, device.index, dtype) for role in _M_ROLES}
    tables = {}
    for rows in set(block_m.values()):
        tables[rows] = torch.empty(m_tile_table_size(M, num_experts, rows), dtype=torch.int32, device=device)
        _m_tile_table(expert_offsets, tables[rows], rows)

    return expert_offsets, x_idx, s_idx, rev, {role: tables[rows] for role, rows in block_m.items()}


class _ScatterMoE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        router_weights: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, up_weight, down_weight = map(_standard_strides, (x, up_weight, down_weight))

        T, D = x.size()
        K = selected_experts.size(1)
        E, F, _ = down_weight.permute(0, 2, 1).size()
        M = T * K
        scores = router_weights.reshape(-1)

        expert_offsets, x_idx, s_idx, rev, tile_tables = _routing_metadata(selected_experts, E, x.dtype)

        h = torch.empty(M, 2 * F, device=x.device, dtype=x.dtype)
        output = torch.empty(T, D, device=x.device, dtype=x.dtype)

        if M > 0:
            act = torch.empty(M, F, device=x.device, dtype=x.dtype)
            _up_projection(x, up_weight, tile_tables["gate_up"], x_idx, act, h)

            y = torch.empty(M, D, device=x.device, dtype=x.dtype)
            _down_projection(act, down_weight, tile_tables["down"], y)
            del act

            _token_gather_sum(y, scores, rev, output, K)

        ctx.save_for_backward(
            x,
            up_weight,
            down_weight,
            scores,
            expert_offsets,
            x_idx,
            s_idx,
            rev,
            h,
            tile_tables["dh"],
            tile_tables["dx"],
        )
        ctx.top_k = K

        expert_frequency = expert_offsets.diff()
        ctx.mark_non_differentiable(expert_frequency)

        return output, expert_frequency

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, _: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, up_weight, down_weight, scores, expert_offsets, x_idx, s_idx, rev, h, dh_tile_table, dx_tile_table = (
            ctx.saved_tensors
        )

        K = ctx.top_k
        T, D = x.size()
        M = h.size(0)
        F = down_weight.size(2)
        need_dx, need_d_up_weight, need_d_down_weight = ctx.needs_input_grad[:3]

        if M == 0:
            return (
                torch.zeros_like(x) if need_dx else None,
                torch.zeros_like(up_weight) if need_d_up_weight else None,
                torch.zeros_like(down_weight) if need_d_down_weight else None,
                torch.zeros_like(scores).view(T, K),
                None,
            )

        grad_output = _standard_strides(grad_output.contiguous())
        dx = d_up_weight = d_down_weight = None

        dh = torch.empty_like(h)
        sa = torch.empty(M, F, device=x.device, dtype=x.dtype) if need_d_down_weight else None
        d_scores = torch.empty_like(scores, dtype=torch.float32)
        _down_projection_backward(grad_output, down_weight, dh_tile_table, x_idx, h, scores, s_idx, dh, sa, d_scores)

        # free each buffer before the next large one is allocated
        if need_d_down_weight:
            d_down_weight = torch.empty_like(down_weight)
            _down_weight_gradient(grad_output, sa, expert_offsets, x_idx, d_down_weight)
            del sa

        if need_dx:
            dx_grouped = torch.empty(M, D, device=x.device, dtype=x.dtype)
            _up_projection_backward(dh, up_weight, dx_tile_table, dx_grouped)
            dx = torch.empty_like(x)
            _token_gather_sum(dx_grouped, None, rev, dx, K)
            del dx_grouped

        if need_d_up_weight:
            d_up_weight = torch.empty_like(up_weight)
            _up_weight_gradient(dh, x, expert_offsets, x_idx, d_up_weight)

        return dx, d_up_weight, d_down_weight, d_scores.view(T, K).to(scores.dtype), None


def scattermoe(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    router_weights: torch.Tensor,
    selected_experts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """routed SwiGLU experts: `output[t] = sum_k router_weights[t, k] * expert_{selected_experts[t, k]}(x[t])` with
    `expert_e(x) = (silu(x @ gate_e^T) * (x @ up_e^T)) @ down_weight[e]^T`

    Args:
        x (torch.Tensor): tokens `(T, D)`, bf16 or fp32
        up_weight (torch.Tensor): `(E, 2F, D)`, the rows of gate_e and up_e interleaved (gate_0, up_0, gate_1, ...)
        down_weight (torch.Tensor): `(E, D, F)`
        router_weights (torch.Tensor): weights of the selected experts of every token `(T, K)`
        selected_experts (torch.Tensor): the experts of every token `(T, K)`, in [0, E) (checked on the GPU)

    Returns:
        tuple[torch.Tensor, torch.Tensor]: the output `(T, D)` and the int32 token count of every expert `(E,)`
    """

    if x.dim() != 2 or up_weight.dim() != 3 or down_weight.dim() != 3:
        raise ValueError("ScatterMoE needs tokens (T, D) and expert weights (E, 2F, D) and (E, D, F)")
    if router_weights.dim() != 2 or router_weights.size() != selected_experts.size() or len(router_weights) != len(x):
        raise ValueError("ScatterMoE needs router weights and selected experts of shape (T, K)")

    T, D = x.size()
    E, F = up_weight.size(0), up_weight.size(1) // 2

    if up_weight.size() != (E, 2 * F, D):
        raise ValueError(f"expected the up projection weight of shape {(E, 2 * F, D)}")
    if down_weight.size() != (E, D, F):
        raise ValueError(f"expected the down projection weight of shape {(E, D, F)}")
    if E == 0 or D == 0 or F == 0:
        raise ValueError("ScatterMoE needs experts and nonzero hidden and intermediate sizes")
    if selected_experts.size(1) == 0:
        raise ValueError("every token needs an expert")
    if selected_experts.numel() >= 2**31:
        raise ValueError("ScatterMoE indexes the T * K routing slots with int32")
    if not x.dtype == up_weight.dtype == down_weight.dtype:
        raise ValueError("ScatterMoE needs the tokens and weights in one dtype")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("ScatterMoE supports bf16 and fp32")
    if not router_weights.is_floating_point() or selected_experts.dtype not in (torch.int32, torch.int64):
        raise ValueError("ScatterMoE needs floating point router weights and int32 or int64 expert ids")
    if x.device.type != "cuda" or any(
        t.device != x.device for t in (up_weight, down_weight, router_weights, selected_experts)
    ):
        raise ValueError("ScatterMoE needs every input on one GPU")
    if D % 8 != 0 or F % 8 != 0:
        raise ValueError("ScatterMoE needs the hidden and intermediate sizes to be multiples of 8")

    torch._assert_async(((selected_experts >= 0) & (selected_experts < E)).all(), "expert ids must be in [0, E)")

    with torch.cuda.device(x.device):
        return _ScatterMoE.apply(
            x.contiguous(),
            up_weight.contiguous(),
            down_weight.contiguous(),
            router_weights.contiguous(),
            selected_experts.contiguous(),
        )
