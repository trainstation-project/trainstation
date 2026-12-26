from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Literal

import torch
from torch.distributed.tensor import DTensor, Shard

from trainstation.config_utils import Buildable
from trainstation.optimization.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    DistComputeHeavyOptimizer,
    Owned,
)
from trainstation.optimization.optimizer.base import Optimizer


if TYPE_CHECKING:
    from trainstation.optimization.flex_shard.dist_compute_heavy_optimizer import _ParameterComputeLayout


# the data parallel axis the parameters are sharded on (the mesh of `ProcessGroupManager`), the optimizer's compute
# layouts redistribute on it, the parameters are replicated on the other axes
_SHARDING_MESH_AXIS = "fsdp"


def _get_compute_layouts_and_buckets(
    param_groups: list[dict], default_head_dim: int | None
) -> tuple[dict[str, ComputeLayout], list[BucketConfig]]:
    """compute layout of every parameter and the buckets (a transformer block's parameters of a layout, in model
    order) of the parameters of the param groups (keyed by their `param_names`)"""

    compute_sharding_by_fqn = {}
    bucket_fqns = {}

    for group in param_groups:
        head_dim = group.get("head_dim", default_head_dim)

        for name, param in zip(group["param_names"], group["params"], strict=True):
            assert isinstance(param, DTensor), f"Muon needs DTensor parameters, {name} isn't one"
            assert param.ndim in [2, 3], f"Muon needs parameters with 2 or 3 dimensions ({name} has {param.ndim})"

            if head_dim is not None:
                assert param.ndim == 2, f"only 2D weights can be split in heads ({name} has {param.ndim} dimensions)"
                assert param.size(0) % head_dim == 0, f"the rows of {name} should be divisible by head_dim"
                layout = "heads"
                sharding = BlockShard(dim=0, block_size=head_dim)
            elif param.ndim == 3:
                # the experts, whole experts on every rank
                layout = "experts"
                sharding = Shard(0)
            else:
                layout = "matrices"
                sharding = Owned()

            compute_sharding_by_fqn[name] = ComputeLayout(shardings_by_mesh_axis={_SHARDING_MESH_AXIS: sharding})

            # a bucket is a transformer block's parameters of one layout (the communication of a bucket is
            # homogeneous), the parameters outside the blocks (like the LM head) have their own buckets
            parts = name.split(".")
            prefix = ".".join(parts[:2]) if parts[0] == "blocks" else "other"
            bucket_fqns.setdefault((prefix, layout), []).append(name)

    bucket_configs = [
        BucketConfig(name=f"{prefix}.{layout}", patterns=tuple(names))
        for (prefix, layout), names in bucket_fqns.items()
    ]

    return compute_sharding_by_fqn, bucket_configs


class Muon(DistMuon, Buildable):
    """Muon (torch's Muon update) with TorchTitan's FlexShard redistribution (`DistMuon`): the momentum of the gradient
    of every matrix is orthogonalized with Newton-Schulz iterations, the parameters need 2 dimensions (a matrix) or 3
    (a batch of matrices like the experts of a MoE), the other parameters are trained with another optimizer (like
    AdamW) through the param groups of `optimizer_args`

    the parameters are DTensors sharded on the data parallel `fsdp` axis, FlexShard moves every matrix to the rank
    that orthogonalizes it (the work is balanced across the ranks) and the update back to the shards, in buckets of a
    transformer block that overlap the communication of one bucket with the computation of another:
        - a matrix is orthogonalized whole by a single owner rank
        - the experts (3D) are split on the expert dimension, every rank orthogonalizes whole experts
        - the 2D weights of the param groups with a `head_dim` (like the query, key and value projection of the
          attention) are split in blocks of `head_dim` rows (the heads), every rank orthogonalizes whole heads

    every parameter of the optimizer needs a gradient at every step
    """

    class Config(Optimizer.Config):
        # decoupled weight decay (scaled by the lr)
        weight_decay: float = 0.1
        # coefficient of the running average of the gradient
        momentum: float = 0.95
        # whether the orthogonalized update interpolates the gradient towards the momentum
        nesterov: bool = True
        # coefficients of the quintic Newton-Schulz iteration
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
        # number of Newton-Schulz iterations
        ns_steps: int = 5
        # added to the norm the update is divided by before the Newton-Schulz iterations
        eps: float = 1e-7
        # scale of the lr with the shape (rows, columns) of the matrices, None is "original"
        #   original: sqrt(max(1, rows / columns))
        #   match_rms_adamw: 0.2 * sqrt(max(rows, columns)), the update has the RMS of AdamW's update
        #   spectral_unclamped: sqrt(rows / columns)
        adjust_lr_fn: Literal["original", "match_rms_adamw", "spectral_unclamped"] | None = None
        # number of rows of the blocks (the heads) the 2D weights are split in, set per param group with
        # `split_heads: true` in `params_group_kwargs` (inferred from the attention of the group's module_matches)
        head_dim: int | None = None

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert self.weight_decay >= 0, f"invalid weight_decay ({self.weight_decay})"
            assert self.momentum >= 0, f"invalid momentum ({self.momentum})"
            assert 0 < self.ns_steps < 100, f"invalid ns_steps ({self.ns_steps})"

    def __init__(self, config: Config, params: Iterable[dict]) -> Muon:
        self.config = config

        params = list(params)
        compute_sharding_by_fqn, bucket_configs = _get_compute_layouts_and_buckets(params, config.head_dim)

        super().__init__(
            params,
            defaults=dict(
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.momentum,
                nesterov=config.nesterov,
                ns_coefficients=config.ns_coefficients,
                eps=config.eps,
                ns_steps=config.ns_steps,
                adjust_lr_fn=config.adjust_lr_fn,
            ),
            compute_sharding_by_fqn=compute_sharding_by_fqn,
            bucket_configs=bucket_configs,
        )

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # the momentum exists from the start (in the layout of the parameter, like the gradient)
        for group in self.param_groups:
            for param in group["params"]:
                self.state[param] = {"momentum_buffer": torch.zeros_like(param)}
