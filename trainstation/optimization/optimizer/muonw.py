from __future__ import annotations

import math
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
            assert isinstance(param, DTensor), f"MuonW needs DTensor parameters, {name} isn't one"
            assert param.ndim in [2, 3], f"MuonW needs parameters with 2 or 3 dimensions ({name} has {param.ndim})"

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


def _get_lr_ratio(adjust_lr_fn: str | None, matrix_shape: torch.Size) -> float:
    """scale of the lr with the shape (rows, columns) of the orthogonalized matrix (a head with split heads)"""

    rows, columns = matrix_shape[-2:]

    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return math.sqrt(max(1, rows / columns))
    elif adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(rows, columns))
    elif adjust_lr_fn == "spectral_unclamped":
        return math.sqrt(rows / columns)

    raise ValueError(f"unsupported adjust_lr_fn ({adjust_lr_fn})")


def _orthogonalize(
    update: torch.Tensor, steps_and_coefficients: list[tuple[int, tuple[float, float, float]]], eps: float
) -> torch.Tensor:
    """the orthogonal matrix closest to the update (its polar factor), approximated in bf16 by the quintic Newton-Schulz
    iteration (every (steps, coefficients) of steps_and_coefficients in turn), a batch of matrices (the heads or the
    experts, ndim 3) is orthogonalized matrix by matrix"""

    assert update.dim() in [2, 3], f"a matrix or a batch of matrices is orthogonalized, got {update.dim()} dimensions"

    X = update.to(dtype=torch.bfloat16, copy=True)

    # the iteration is cheaper on the wide orientation (XX^T is the smaller gram matrix)
    is_tall = X.size(-2) > X.size(-1)
    if is_tall:
        X = X.transpose(-2, -1)

    # the singular values have to be at most 1 for the iteration to converge
    X.div_(X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

    # X <- aX + (bA + cA^2)X with A = XX^T, pushes every singular value towards 1, with the fused kernels of torch's
    # Muon (addmm, bitwise like it for a single matrix, the batched kernel can round differently in bf16)
    for ns_steps, (a, b, c) in steps_and_coefficients:
        for _ in range(ns_steps):
            A = X @ X.transpose(-2, -1)

            if X.dim() == 2:
                B = torch.addmm(A, A, A, beta=b, alpha=c)
                X = torch.addmm(X, B, X, beta=a)
            else:
                B = torch.baddbmm(A, A, A, beta=b, alpha=c)
                X = torch.baddbmm(X, B, X, beta=a)

    return X.transpose(-2, -1) if is_tall else X


def _are_valid_ns_steps_and_coefficients(steps_and_coefficients: Any) -> bool:
    """a non-empty list of (number of steps in [1, 100), 3 coefficients)"""

    return len(steps_and_coefficients) > 0 and all(
        isinstance(ns_steps, int)
        and 0 < ns_steps < 100
        and len(coefficients) == 3
        and all(isinstance(value, (int, float)) for value in coefficients)
        for ns_steps, coefficients in steps_and_coefficients
    )


class MuonW(DistComputeHeavyOptimizer, Buildable):
    """MuonW (torch's Muon update) with TorchTitan's FlexShard redistribution (`DistComputeHeavyOptimizer`): the momentum of the gradient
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
        # the quintic Newton-Schulz iterations, (number of steps, coefficients)
        ns_steps_and_coefficients: list[tuple[int, tuple[float, float, float]]] = [(5, (3.4445, -4.7750, 2.0315))]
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
            assert _are_valid_ns_steps_and_coefficients(
                self.ns_steps_and_coefficients
            ), f"invalid ns_steps_and_coefficients ({self.ns_steps_and_coefficients})"

    def __init__(self, config: Config, params: Iterable[dict]) -> MuonW:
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
                ns_steps_and_coefficients=config.ns_steps_and_coefficients,
                eps=config.eps,
                adjust_lr_fn=config.adjust_lr_fn,
            ),
            compute_sharding_by_fqn=compute_sharding_by_fqn,
            bucket_configs=bucket_configs,
        )

        self.reset_parameters()

    def _validate_groups(self) -> None:
        """the hyperparameters of every param group (overridden per group or restored by a checkpoint), checked when
        the optimizer is built and after its state dict is loaded"""

        super()._validate_groups()

        for group_index, group in enumerate(self.param_groups):
            if (
                any(not 0 <= group[name] for name in ("lr", "weight_decay", "momentum", "eps"))
                or not _are_valid_ns_steps_and_coefficients(group["ns_steps_and_coefficients"])
                or group["adjust_lr_fn"] not in (None, "original", "match_rms_adamw", "spectral_unclamped")
            ):
                raise ValueError(f"unsupported MuonW group {group_index}")

    def _group_signature(self, compute_layout: _ParameterComputeLayout) -> tuple[Any, ...]:
        """the hyperparameters of the group of a parameter, the plans of every rank are checked to have the same"""

        group = self._group(compute_layout)
        return tuple(
            group[key]
            for key in (
                "lr",
                "weight_decay",
                "momentum",
                "nesterov",
                "ns_steps_and_coefficients",
                "eps",
                "adjust_lr_fn",
            )
        )

    def _estimate_compute_cost(self, compute_layout: _ParameterComputeLayout) -> int:
        """FLOPs of the orthogonalization of a matrix (balances the owner ranks): every Newton-Schulz iteration has two
        s^2 * l matmuls and one s^3 matmul (s and l are the short and the long side)"""

        short_side, long_side = sorted(compute_layout.global_compute_shape)
        num_steps = sum(ns_steps for ns_steps, _ in self._group(compute_layout)["ns_steps_and_coefficients"])
        return num_steps * short_side**2 * (2 * long_side + short_side)

    def _validate_state(self, compute_layout: _ParameterComputeLayout) -> None:
        """the momentum has the layout of the parameter (like the gradient)"""

        momentum = self.state.get(compute_layout.param, {}).get("momentum_buffer")
        if momentum is None:
            return

        if not isinstance(momentum, DTensor) or not self._has_storage_layout(momentum, compute_layout):
            raise RuntimeError(f"momentum storage layout changed for {compute_layout.fqn!r}")

    def _initialize_state(self, compute_layout: _ParameterComputeLayout, grad: DTensor) -> None:
        state = self.state[compute_layout.param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)

    def _prepare_local(self, compute_layout: _ParameterComputeLayout, out: torch.Tensor) -> None:
        """updates the momentum of the shard and writes the input of the orthogonalization to out"""

        group = self._group(compute_layout)
        beta = group["momentum"]

        param = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            param = param.detach()

        momentum_state = self.state[compute_layout.param]["momentum_buffer"]
        gradient = compute_layout.param.grad.to_local().view_as(param)
        momentum = momentum_state.to_local().view_as(param)

        # the momentum is a running average of the gradient
        momentum.lerp_(gradient, 1 - beta)

        if group["nesterov"]:
            # the gradient interpolated towards the momentum
            torch.lerp(gradient, momentum, beta, out=out)
        else:
            out.copy_(momentum)

        torch.autograd.graph.increment_version(momentum_state)

    def _compute_update(self, compute_layout: _ParameterComputeLayout, compute: torch.Tensor) -> None:
        """orthogonalizes the input in place (a whole matrix, or a batch of heads or experts)"""

        group = self._group(compute_layout)

        if compute_layout.compute_view is not None:
            compute = compute_layout.compute_view.view_as_matrix_batch(compute)

        compute.copy_(
            _orthogonalize(compute, steps_and_coefficients=group["ns_steps_and_coefficients"], eps=group["eps"])
        )

    def _apply_update(self, compute_layout: _ParameterComputeLayout, direction: torch.Tensor) -> None:
        """applies the decoupled weight decay and the orthogonalized direction to the shard of the parameter"""

        group = self._group(compute_layout)
        lr = group["lr"]

        param = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            param = param.detach()

        param.mul_(1 - lr * group["weight_decay"])
        param.add_(direction, alpha=-lr * _get_lr_ratio(group["adjust_lr_fn"], compute_layout.global_compute_shape))

        torch.autograd.graph.increment_version(compute_layout.param)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # the momentum exists from the start (in the layout of the parameter, like the gradient)
        for group in self.param_groups:
            for param in group["params"]:
                self.state[param] = {"momentum_buffer": torch.zeros_like(param)}
