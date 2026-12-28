# FlexShard

Vendored from TorchTitan's `torchtitan/distributed/flex_shard` (commit `9c519e68`), with absolute imports. The
changes:
- TorchTitan's `DistMuon` is `DistComputeHeavyOptimizer` (`dist_compute_heavy_optimizer.py`), the redistribution
  without the math: the subclasses implement `_prepare_local`, `_compute_update`, `_apply_update` and
  `_estimate_compute_cost` and `_hyperparameters_signature` (and the validation of the optimizer state). Muon's math,
  hyperparameters and state are in `trainstation/optimization/optimizer/muon/optimizer.py` and `build_dist_muon` is dropped
- it subclasses trainstation's `Optimizer` (not `torch.optim.Optimizer`): a list of parameters with a single config,
  no param groups, the loaded state is validated again before the next step (instead of a load state dict post hook)

FlexShard provides PyTorch-native building blocks for running optimizer compute
with layouts that differ from persistent DTensor parameter storage layouts. It
plans packed storage-to-compute redistribution and overlaps communication with
optimizer work. Muon is its initial consumer.

## Public API

The public API is exported from `trainstation.optimization.flex_shard`:

- `ComputeLayout` describes temporary optimizer-compute sharding on named
  `DeviceMesh` axes using PyTorch DTensor placements plus `BlockShard` or
  `Owned`, and optionally the order in which several axes shard one tensor
  dimension.
- `BlockShard` shards complete fixed-size blocks along one tensor dimension. It
  preserves the tensor's rank and global shape and never creates a tensor view.
- `Owned` assigns a complete subgroup-local logical tensor to one dynamically
  selected rank for the compute phase.
- `BucketConfig` groups and orders parameters by fully qualified name for
  packed redistribution and communication-compute overlap.
- `DistComputeHeavyOptimizer` consumes optimizer-agnostic per-parameter `ComputeLayout`
  values in `compute_sharding_by_fqn`. Its `BlockShard` path accepts
  only a 2D parameter `[M * R, C]` with contiguous local DTensor storage. The
  placement must target tensor dimension 0 with `block_size=R`; the leading
  dimension must be nonzero and divisible by `R`. Each consecutive `R` rows
  forms one independent `[R, C]` matrix. FlexShard routes the flat 2D compute
  tensor, and the optimizer applies a zero-copy local `[M_local, R, C]` view
  immediately before the compute. A native batch-first 3D `[M, R, C]`
  parameter uses `Shard(0)` to distribute complete matrices. A single 2D
  matrix without `BlockShard` uses whole-matrix compute such as `Owned`. The
  optimizer validates named DTensor parameters and plans their storage-to-compute
  transitions.

Storage placements describe persistent ownership only; they do not define
Muon matrix boundaries. Flat matrix-batch compute supports `BlockShard` on at
most one non-unit mesh axis. Storage on that axis may use exact `Shard(0)` or
`Replicate`; every other non-unit storage mesh axis must be replicated.

Several mesh axes may shard the same tensor dimension. By default they apply
in storage-mesh order; `shard_order_by_tensor_dim` states a different order,
outermost axis first. For example, preserving an EP-axis `Shard(0)` while
repartitioning its local expert domain over a preceding EFSDP axis uses
`Shard(0)` on both axes with `shard_order_by_tensor_dim={0: ("ep", "efsdp")}`.
FlexShard derives each axis's split factor from the bound mesh, then lowers the
EFSDP placement to subgroup-local `Shard(0)` for optimizer execution.

Compute sharding is construction-time configuration. It is validated and
frozen when the optimizer is built, but is not stored in its state dict;
checkpoint restore must rebuild the optimizer with matching values.

## Package boundary

FlexShard currently lives in TorchTitan while its API matures. We intend to
annex this directory into a standalone Python package and repository.

Keep this directory self-contained and PyTorch-only. Dependencies should flow
in one direction:

```text
TorchTitan components and models -> FlexShard -> PyTorch
```

FlexShard must not depend on TorchTitan model or training infrastructure.
