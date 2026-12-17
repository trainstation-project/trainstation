from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _block_counts_kernel(
    ids_ptr,
    counts_ptr,
    M,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    BLOCK_ID = tl.program_id(0)
    NUM_BLOCKS = tl.num_programs(0)
    BLOCK = BLOCK_ID * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    MASK = BLOCK < M

    # top-k gives int64 ids, the histogram needs int32
    ids = tl.load(ids_ptr + BLOCK, mask=MASK, other=0).to(tl.int32)
    counts = tl.histogram(ids, E_POW2, mask=MASK)

    rows = tl.arange(0, E_POW2)
    tl.store(counts_ptr + BLOCK_ID + rows.to(tl.int64) * NUM_BLOCKS, counts, mask=rows < E)


@triton.jit
def _block_prefix_kernel(counts_ptr, totals_ptr, NUM_BLOCKS, BLOCK_SIZE: tl.constexpr):
    BLOCK_ID = tl.program_id(0)
    row_ptr = counts_ptr + BLOCK_ID.to(tl.int64) * NUM_BLOCKS
    total = 0

    for _BLOCK in tl.range(0, NUM_BLOCKS, BLOCK_SIZE):
        BLOCK = _BLOCK + tl.arange(0, BLOCK_SIZE)
        MASK = BLOCK < NUM_BLOCKS

        counts = tl.load(row_ptr + BLOCK, mask=MASK, other=0)
        tl.store(row_ptr + BLOCK, total + tl.cumsum(counts, 0) - counts, mask=MASK)

        total += tl.sum(counts, 0)

    tl.store(totals_ptr + BLOCK_ID, total)


# the blocks of the counts, the BLOCK_SIZE of the scatter is a multiple of it
_COUNT_BLOCK_SIZE = 128


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["M", "E"],
)
@triton.jit
def _scatter_kernel(
    ids_ptr,
    prefix_ptr,
    totals_ptr,
    expert_offsets_ptr,
    x_idx_ptr,
    s_idx_ptr,
    rev_ptr,
    M,
    NUM_COUNT_BLOCKS,
    K: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    COUNT_BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    BLOCK_ID = tl.program_id(0)
    LANES = tl.arange(0, BLOCK_SIZE)
    BLOCK = BLOCK_ID * BLOCK_SIZE + LANES
    MASK = BLOCK < M

    experts = tl.load(ids_ptr + BLOCK, mask=MASK, other=0).to(tl.int32)

    all_experts = tl.arange(0, E_POW2)
    e_mask = all_experts < E
    totals = tl.load(totals_ptr + all_experts, mask=e_mask, other=0)
    starts = tl.cumsum(totals, 0) - totals
    if BLOCK_ID == 0:
        tl.store(expert_offsets_ptr + all_experts, starts, mask=e_mask)
        tl.store(expert_offsets_ptr + E, M)

    # the rank of a slot within its expert and block is its sorted position minus that of the first
    counts = tl.histogram(experts, E_POW2, mask=MASK)
    # the exclusive prefix of the counts' block where this block starts: the slots of every expert before it
    before = tl.load(
        prefix_ptr + all_experts.to(tl.int64) * NUM_COUNT_BLOCKS + BLOCK_ID * (BLOCK_SIZE // COUNT_BLOCK_SIZE),
        mask=e_mask,
        other=0,
    )
    shift = starts + before - (tl.cumsum(counts, 0) - counts)
    keys = tl.sort(tl.where(MASK, experts, E) * BLOCK_SIZE + LANES)
    sorted_experts = keys // BLOCK_SIZE
    valid = sorted_experts < E
    src = BLOCK_ID * BLOCK_SIZE + keys % BLOCK_SIZE
    dst = LANES + tl.gather(shift, tl.minimum(sorted_experts, E - 1), 0)

    tl.store(s_idx_ptr + dst, src, mask=valid)
    tl.store(x_idx_ptr + dst, src // K, mask=valid)
    tl.store(rev_ptr + src, dst, mask=valid)


@torch.library.custom_op("trainstation::scattermoe_routing", mutates_args={"expert_offsets", "x_idx", "s_idx", "rev"})
def _routing(
    selected_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    x_idx: torch.Tensor,
    s_idx: torch.Tensor,
    rev: torch.Tensor,
) -> None:
    M = selected_experts.numel()
    E = expert_offsets.numel() - 1
    K = selected_experts.size(1)

    E_POW2 = triton.next_power_of_2(E)
    NUM_BLOCKS = triton.cdiv(M, _COUNT_BLOCK_SIZE)

    counts = torch.empty(E, NUM_BLOCKS, dtype=torch.int32, device=x_idx.device)
    totals = torch.empty(E, dtype=torch.int32, device=x_idx.device)

    _block_counts_kernel[NUM_BLOCKS,](
        ids_ptr=selected_experts,
        counts_ptr=counts,
        M=M,
        E=E,
        E_POW2=E_POW2,
        BLOCK_SIZE=_COUNT_BLOCK_SIZE,
        num_warps=4,
    )

    _block_prefix_kernel[E,](
        counts_ptr=counts,
        totals_ptr=totals,
        NUM_BLOCKS=NUM_BLOCKS,
        BLOCK_SIZE=min(4096, triton.next_power_of_2(NUM_BLOCKS)),
        num_warps=4,
    )

    _scatter_kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE"]),)](
        ids_ptr=selected_experts,
        prefix_ptr=counts,
        totals_ptr=totals,
        expert_offsets_ptr=expert_offsets,
        x_idx_ptr=x_idx,
        s_idx_ptr=s_idx,
        rev_ptr=rev,
        M=M,
        NUM_COUNT_BLOCKS=NUM_BLOCKS,
        K=K,
        E=E,
        E_POW2=E_POW2,
        COUNT_BLOCK_SIZE=_COUNT_BLOCK_SIZE,
    )


def routing_metadata(
    selected_experts: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # the kernels read the slot t * K + k of selected_experts at that offset
    selected_experts = selected_experts.contiguous()
    num_slots = selected_experts.numel()
    expert_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=selected_experts.device)
    x_idx, s_idx, rev = (torch.empty(num_slots, dtype=torch.int32, device=selected_experts.device) for _ in range(3))

    _routing(selected_experts, expert_offsets, x_idx, s_idx, rev)

    return expert_offsets, x_idx, s_idx, rev
