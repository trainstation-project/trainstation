"""Run under torchrun by parallel_test.py; checks ProcessGroupManager's layout on every rank."""

import argparse
import os

import torch
import torch.distributed

from trainstation.parallel import ProcessGroupManager, is_tracking_rank, run_rank_n


parser = argparse.ArgumentParser()
parser.add_argument("--tensor-parallel-world-size", type=int, default=1)
parser.add_argument("--pipeline-parallel-world-size", type=int, default=1)
parser.add_argument("--data-parallel-replication-world-size", type=int, default=None)
parser.add_argument("--data-parallel-sharding-world-size", type=int, default=None)
parser.add_argument("--zero-stage", type=int, default=3)
args = parser.parse_args()

tp = args.tensor_parallel_world_size
pp = args.pipeline_parallel_world_size

assert not ProcessGroupManager.is_initialized()

ProcessGroupManager(
    tensor_parallel_world_size=tp,
    pipeline_parallel_world_size=pp,
    data_parallel_replication_world_size=args.data_parallel_replication_world_size,
    data_parallel_sharding_world_size=args.data_parallel_sharding_world_size,
    zero_stage=args.zero_stage,
)

assert ProcessGroupManager.is_initialized()

world_size = int(os.environ["WORLD_SIZE"])
rank = int(os.environ["RANK"])

assert ProcessGroupManager.get_world_size() == world_size
assert ProcessGroupManager.get_global_rank() == rank
assert ProcessGroupManager.get_local_rank() == int(os.environ["LOCAL_RANK"])

# expected sizes
dp = world_size // (tp * pp)
if args.zero_stage == 0:
    ddp, fsdp = dp, 1
elif args.data_parallel_replication_world_size is None:
    ddp, fsdp = 1, dp
else:
    ddp, fsdp = args.data_parallel_replication_world_size, args.data_parallel_sharding_world_size

assert ProcessGroupManager.get_mesh().mesh_dim_names == ("pp", "ddp", "fsdp", "tp")
assert tuple(ProcessGroupManager.get_mesh().shape) == (pp, ddp, fsdp, tp)

assert ProcessGroupManager.get_tensor_parallel_world_size() == tp
assert ProcessGroupManager.get_pipeline_parallel_world_size() == pp
assert ProcessGroupManager.get_data_parallel_world_size() == dp
assert ProcessGroupManager.get_data_parallel_replication_world_size() == ddp
assert ProcessGroupManager.get_data_parallel_sharding_world_size() == fsdp
assert ProcessGroupManager.is_tensor_parallel_enabled() == (tp > 1)

# expected ranks: the mesh is laid out row-major as (pp, ddp, fsdp, tp)
tp_rank = rank % tp
dp_rank = (rank // tp) % dp
pp_rank = rank // (tp * dp)

assert ProcessGroupManager.get_tensor_parallel_rank() == tp_rank
assert ProcessGroupManager.get_data_parallel_rank() == dp_rank
assert ProcessGroupManager.get_pipeline_parallel_rank() == pp_rank
assert ProcessGroupManager.get_tensor_parallel_first_rank() == rank - tp_rank
assert ProcessGroupManager.is_tensor_parallel_first_rank() == (tp_rank == 0)

# exactly one rank tracks: first TP rank, first DP rank, last pipeline stage
assert is_tracking_rank() == (tp_rank == 0 and dp_rank == 0 and pp_rank == pp - 1)

tracking_ranks = torch.tensor([int(is_tracking_rank())])
torch.distributed.all_reduce(tracking_ranks)
assert tracking_ranks.item() == 1

# each group contains the ranks we expect, checked by summing global ranks over it
for group, group_ranks in [
    (
        ProcessGroupManager.get_tensor_parallel_group(),
        [rank - tp_rank + i for i in range(tp)],
    ),
    (
        ProcessGroupManager.get_data_parallel_group(),
        [pp_rank * tp * dp + i * tp + tp_rank for i in range(dp)],
    ),
    (
        ProcessGroupManager.get_pipeline_parallel_group(),
        [i * tp * dp + dp_rank * tp + tp_rank for i in range(pp)],
    ),
]:
    assert sorted(torch.distributed.get_process_group_ranks(group)) == group_ranks

    total = torch.tensor([rank])
    torch.distributed.all_reduce(total, group=group)
    assert total.item() == sum(group_ranks)

# run_rank_n only runs on the requested rank
last_rank = world_size - 1
assert run_rank_n(lambda: rank, rank=last_rank, barrier=True)() == (rank if rank == last_rank else None)

ProcessGroupManager.destroy_process_groups()
assert not ProcessGroupManager.is_initialized()
