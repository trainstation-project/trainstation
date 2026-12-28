from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist
from pydantic import PrivateAttr
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from trainstation.config_utils import Buildable
from trainstation.optimization.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    DistComputeHeavyOptimizer,
    Owned,
)
from trainstation.optimization.optimizer.base import Optimizer
from trainstation.optimization.optimizer.muon.coefficients import NS_COEFFICIENTS
from trainstation.utils import get_gradient_norm


if TYPE_CHECKING:
    from trainstation.optimization.flex_shard.dist_compute_heavy_optimizer import _ParameterComputeLayout


# the data parallel axis the parameters are sharded on (the mesh of `ProcessGroupManager`), the optimizer's compute
# layouts redistribute on it, the parameters are replicated on the other axes
_SHARDING_MESH_AXIS = "fsdp"


def _get_compute_layouts_and_buckets(
    params: list[DTensor], param_names: list[str], head_dim: int | None, batched_tensors: bool
) -> tuple[dict[str, ComputeLayout], list[BucketConfig]]:
    """compute layout of every parameter and the buckets (a transformer block's parameters of a layout, in model
    order), keyed by the names of the parameters"""

    compute_sharding_by_fqn = {}
    bucket_fqns = {}

    for name, param in zip(param_names, params, strict=True):
        assert isinstance(param, DTensor), f"Muon needs DTensor parameters, {name} isn't one"

        if batched_tensors:
            if param.ndim != 3:
                raise ValueError(f"batched_tensors needs 3D parameters ({name} has {param.ndim} dimensions)")
        elif param.ndim != 2:
            raise ValueError(
                f"Muon needs 2D parameters ({name} has {param.ndim} dimensions), mark the batches of matrices (like "
                "the experts of a MoE) with batched_tensors"
            )

        if head_dim is not None:
            assert param.size(0) % head_dim == 0, f"the rows of {name} should be divisible by head_dim"
            layout = "heads"
            sharding = BlockShard(dim=0, block_size=head_dim)
        elif batched_tensors:
            # a batch of matrices (like the experts), whole matrices on every rank
            layout = "batched"
            sharding = Shard(0)
        else:
            layout = "matrices"
            sharding = Owned()

        compute_sharding_by_fqn[name] = ComputeLayout(shardings_by_mesh_axis={_SHARDING_MESH_AXIS: sharding})

        # a bucket is a transformer block's parameters of one layout (the communication of a bucket is homogeneous),
        # the parameters outside the blocks (like the LM head) have their own buckets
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
    matmul_add = torch.addmm if X.dim() == 2 else torch.baddbmm

    for ns_steps, (a, b, c) in steps_and_coefficients:
        for _ in range(ns_steps):
            A = X @ X.transpose(-2, -1)

            if c == 0:
                # a cubic iteration X <- aX + bAX
                X = matmul_add(X, A, X, beta=a, alpha=b)
            else:
                B = matmul_add(A, A, A, beta=b, alpha=c)
                X = matmul_add(X, B, X, beta=a)

    return X.transpose(-2, -1) if is_tall else X


def _get_num_newton_schulz_flops(
    matrix_shape: tuple[int, int], steps_and_coefficients: list[tuple[int, tuple[float, float, float]]]
) -> int:
    """FLOPs (2 per multiply-add) of the Newton-Schulz iterations of a matrix: every iteration has two s^2 * l matmuls
    (A = XX^T and BX) and one s^3 matmul (A^2, skipped when c = 0), s and l are the short and the long side"""

    short_side, long_side = sorted(matrix_shape)

    num_flops = 0
    for ns_steps, (_, _, c) in steps_and_coefficients:
        num_flops += ns_steps * 2 * (2 * short_side**2 * long_side + (0 if c == 0 else short_side**3))

    return num_flops


def _are_valid_ns_steps_and_coefficients(steps_and_coefficients: Any) -> bool:
    """a non-empty list of (number of steps in [1, 100), 3 coefficients)"""

    return len(steps_and_coefficients) > 0 and all(
        isinstance(ns_steps, int)
        and 0 < ns_steps < 100
        and len(coefficients) == 3
        and all(isinstance(value, (int, float)) for value in coefficients)
        for ns_steps, coefficients in steps_and_coefficients
    )


@dataclass(frozen=True)
class _HyperballLayout:
    """the spheres of a parameter: every `unit_size` consecutive indices of its first dimension are on their own
    sphere (a whole matrix, a head of rows or an expert)"""

    param: DTensor
    num_units: int
    # the sphere of every index of the first dimension of the local shard
    local_unit_ids: torch.Tensor
    # the shape the radius of every local index of the first dimension is broadcast to the local shard with
    broadcast_shape: tuple[int, ...]


def _check_storage_placements(param: Any) -> None:
    """the parameters are sharded on the first dimension on the sharding axis and replicated on the other axes (FSDP),
    the norms are reduced over the sharding axis"""

    assert isinstance(param, DTensor), "Muon on the hyperball needs DTensor parameters"

    mesh = param.device_mesh
    assert (
        _SHARDING_MESH_AXIS in mesh.mesh_dim_names
    ), f"the parameters should be on a mesh with the {_SHARDING_MESH_AXIS} axis"

    for name, placement in zip(mesh.mesh_dim_names, param.placements):
        if name == _SHARDING_MESH_AXIS:
            assert placement == Shard(0) or (
                placement == Replicate() and mesh.size(mesh.mesh_dim_names.index(name)) == 1
            ), f"the parameters should be sharded on their first dimension on the {_SHARDING_MESH_AXIS} axis"
        else:
            assert (
                placement == Replicate()
            ), "the parameters should be replicated on the axes other than the sharding one"


class Muon(DistComputeHeavyOptimizer, Buildable):
    """Muon with TorchTitan's FlexShard redistribution (`DistComputeHeavyOptimizer`): the momentum
    of the gradient of every matrix is orthogonalized with Newton-Schulz iterations, the parameters need 2 dimensions (a matrix) or 3
    with `batched_tensors` (a batch of matrices on the first dimension like the experts of a MoE), the other
    parameters are trained with another optimizer of `optimizer_args` (like Adam)

    the parameters are DTensors sharded on the data parallel `fsdp` axis, FlexShard moves every matrix to the rank
    that orthogonalizes it (the work is balanced across the ranks) and the update back to the shards, in buckets of a
    transformer block that overlap the communication of one bucket with the computation of another:
        - a matrix is orthogonalized whole by a single owner rank
        - with `batched_tensors` the batches (like the experts) are split on the first dimension, every rank
          orthogonalizes whole matrices of the batch
        - with `split_heads` the 2D weights (like the query, key and value projection of the attention) are split in
          blocks of `head_dim` rows (the heads), every rank orthogonalizes whole heads

    with `hyperball` (lm-engine's MuonHyperball) every matrix (every head with a `head_dim` and every expert) keeps the
    norm R it had at the start, the orthogonalized update is normalized, every step moves the matrix by lr * R along it
    and projects the matrix back on its sphere (the weight decay and adjust_lr_fn aren't used):
        u <- NS(momentum) / ||NS(momentum)||
        W <- W - lr * R * u
        W <- R * W / ||W||
    the radii are reduced over the shards of the parameters, the norms of the updated matrices are reduced together
    (one all-reduce) after the matrices are updated

    the momentum sums the gradients (Moonlight and lm-engine, torch's Muon averages them, the input of the
    Newton-Schulz iterations is (1 - momentum) times this one, the iterations normalize it so only eps differs):
        m <- momentum * m + g
        NS input: g + momentum * m (nesterov) or m
    with `max_grad_norm` the gradients of the optimizer are clipped by their norm (the norm of every gradient of the
    optimizer together, in place) before the momentum

    every parameter of the optimizer needs a gradient at every step
    """

    class Config(Optimizer.Config):
        # decoupled weight decay (scaled by the lr)
        weight_decay: float = 0.1
        # decay of the momentum (the sum of the gradients)
        momentum: float = 0.95
        # whether the input of the orthogonalization looks ahead (g + momentum * m) or is the momentum
        nesterov: bool = True
        # the Newton-Schulz iterations, (number of steps, coefficients)
        ns_steps_and_coefficients: list[tuple[int, tuple[float, float, float]]] | None = None
        # the Newton-Schulz coefficients from the pre-defined mapping
        coefficient_type: (
            Literal["simple", "quintic", "polar_express", "cans", "aol", "deepseekv4", "cubic5"] | None
        ) = None
        # added to the norm the update is divided by before the Newton-Schulz iterations
        eps: float = 1e-7
        # scale of the lr with the shape (rows, columns) of the matrices, None is "original"
        #   original: sqrt(max(1, rows / columns))
        #   match_rms_adamw: 0.2 * sqrt(max(rows, columns)), the update has the RMS of AdamW's update
        #   spectral_unclamped: sqrt(rows / columns)
        adjust_lr_fn: Literal["original", "match_rms_adamw", "spectral_unclamped"] | None = None
        # the 2D weights are split in heads of the head_dim of the modules matched by the module_matches of the
        # optimizer (like the head_dim of the attention for its query, key and value projection),
        # get_optimizer_container sets the head_dim from them (with_head_dim)
        split_heads: bool = False
        # the parameters are batches of matrices on their first dimension (3D, like the experts of a MoE), every matrix
        # of the batch is orthogonalized on its own, without it the parameters need to be 2D
        batched_tensors: bool = False
        # Muon on the hyperball (lm-engine's MuonHyperball): every matrix (every head with a head_dim and every expert)
        # keeps the norm it had at the start, the weight decay and adjust_lr_fn aren't used
        hyperball: bool = False
        # the gradients of the optimizer are clipped by their norm before the momentum
        max_grad_norm: float | None = None

        # number of rows of the blocks (the heads) the 2D weights are split in with split_heads, None keeps the
        # matrices whole, private: it's the head_dim of the modules of the parameters (with_head_dim)
        _head_dim: int | None = PrivateAttr(default=None)

        @property
        def head_dim(self) -> int | None:
            return self._head_dim

        def with_head_dim(self, head_dim: int) -> Muon.Config:
            """a copy of the config that splits the 2D weights in heads of head_dim rows (split_heads)"""

            assert self.split_heads, "the head_dim is only for split_heads"
            assert head_dim > 0, f"invalid head_dim ({head_dim})"

            config = self.model_copy()
            config._head_dim = head_dim
            return config

        def get_ns_steps_and_coefficients(self) -> list[tuple[int, tuple[float, float, float]]]:
            if self.ns_steps_and_coefficients is None:
                return NS_COEFFICIENTS[self.coefficient_type]

            return self.ns_steps_and_coefficients

        def get_num_flops(self, shapes: list[torch.Size]) -> int:
            steps_and_coefficients = self.get_ns_steps_and_coefficients()

            num_flops = 0
            for shape in shapes:
                if self.batched_tensors:
                    num_matrices, matrix_shape = shape[0], shape[1:]
                elif self.head_dim is not None:
                    num_matrices, matrix_shape = shape[0] // self.head_dim, (self.head_dim, shape[1])
                else:
                    num_matrices, matrix_shape = 1, shape

                num_flops += num_matrices * _get_num_newton_schulz_flops(matrix_shape, steps_and_coefficients)

            return num_flops

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert self.weight_decay >= 0, f"invalid weight_decay ({self.weight_decay})"
            assert self.momentum >= 0, f"invalid momentum ({self.momentum})"
            assert self.eps >= 0, f"invalid eps ({self.eps})"

            assert (self.coefficient_type is None) != (
                self.ns_steps_and_coefficients is None
            ), "exactly one of coefficient_type or ns_steps_and_coefficients should be specified"

            assert self.ns_steps_and_coefficients is None or _are_valid_ns_steps_and_coefficients(
                self.ns_steps_and_coefficients
            ), f"invalid ns_steps_and_coefficients ({self.ns_steps_and_coefficients})"

            assert not (
                self.batched_tensors and self.split_heads
            ), "batched_tensors can't be split in heads (split_heads)"

            assert (
                self.max_grad_norm is None or self.max_grad_norm > 0
            ), f"invalid max_grad_norm ({self.max_grad_norm})"

    def __init__(self, config: Config, params: list[DTensor], param_names: list[str]) -> Muon:
        assert not config.split_heads or config.head_dim is not None, (
            "split_heads takes the head_dim of the modules of the parameters, build the optimizer with "
            "get_optimizer_container (or a config of with_head_dim)"
        )

        self._ns_steps_and_coefficients = config.get_ns_steps_and_coefficients()

        compute_sharding_by_fqn, bucket_configs = _get_compute_layouts_and_buckets(
            params, param_names, head_dim=config.head_dim, batched_tensors=config.batched_tensors
        )

        super().__init__(
            config,
            params,
            param_names,
            compute_sharding_by_fqn=compute_sharding_by_fqn,
            bucket_configs=bucket_configs,
        )

    def _hyperparameters_signature(self) -> tuple[Any, ...]:
        """the hyperparameters, the plans of every rank are checked to have the same"""

        config = self.config
        return (
            config.lr,
            config.weight_decay,
            config.momentum,
            config.nesterov,
            self._ns_steps_and_coefficients,
            config.eps,
            config.adjust_lr_fn,
            config.head_dim,
            config.batched_tensors,
            config.hyperball,
            config.max_grad_norm,
        )

    def _estimate_compute_cost(self, compute_layout: _ParameterComputeLayout) -> int:
        """FLOPs of the orthogonalization of a matrix (balances the owner ranks)"""
        return _get_num_newton_schulz_flops(compute_layout.global_compute_shape, self._ns_steps_and_coefficients)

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

        beta = self.config.momentum

        param = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            param = param.detach()

        momentum_state = self.state[compute_layout.param]["momentum_buffer"]
        gradient = compute_layout.param.grad.to_local().view_as(param)
        momentum = momentum_state.to_local().view_as(param)

        momentum.mul_(beta).add_(gradient)

        if self.config.nesterov:
            torch.add(gradient, momentum, alpha=beta, out=out)
        else:
            out.copy_(momentum)

        torch.autograd.graph.increment_version(momentum_state)

    def _compute_update(self, compute_layout: _ParameterComputeLayout, compute: torch.Tensor) -> None:
        """orthogonalizes the input in place (a whole matrix, or a batch of heads or experts)"""

        if compute_layout.compute_view is not None:
            compute = compute_layout.compute_view.view_as_matrix_batch(compute)

        compute.copy_(
            _orthogonalize(compute, steps_and_coefficients=self._ns_steps_and_coefficients, eps=self.config.eps)
        )

        if self.config.hyperball:
            # every matrix of a batch (a head or an expert) normalized on its own, the norms in at least fp32
            norms = compute.norm(dim=(-2, -1), keepdim=True, dtype=torch.promote_types(compute.dtype, torch.float32))
            compute.div_(norms.add_(self.config.eps))

    def _apply_update(self, compute_layout: _ParameterComputeLayout, direction: torch.Tensor) -> None:
        """applies the decoupled weight decay and the orthogonalized direction to the shard of the parameter, on the
        hyperball moves the shard by lr * R along the normalized direction (the projection on the sphere is after every
        parameter is updated)"""

        lr = self.lr

        param = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            param = param.detach()

        if self.config.hyperball:
            param.addcmul_(direction, self._get_local_radii(compute_layout.param), value=-lr)
        else:
            param.mul_(1 - lr * self.config.weight_decay)
            param.add_(
                direction, alpha=-lr * _get_lr_ratio(self.config.adjust_lr_fn, compute_layout.global_compute_shape)
            )

        torch.autograd.graph.increment_version(compute_layout.param)

    @torch.no_grad()
    def step(self) -> None:
        if self.config.max_grad_norm is not None:
            norm = get_gradient_norm([param.grad for param in self.params])
            torch.nn.utils.clip_grads_with_norm_(self.params, self.config.max_grad_norm, norm, foreach=True)

        super().step()

        if self.config.hyperball:
            # project every updated matrix back on its sphere
            for layout, norm in zip(self._hyperball_layouts, self._get_norms()):
                radius = self.state[layout.param]["radius"]
                scale = (radius / norm.add_(self.config.eps))[layout.local_unit_ids].view(layout.broadcast_shape)

                layout.param.to_local().mul_(scale.to(layout.param.dtype))
                torch.autograd.graph.increment_version(layout.param)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # the momentum exists from the start (in the layout of the parameter, like the gradient)
        for param in self.params:
            self.state[param] = {"momentum_buffer": torch.zeros_like(param)}

        if self.config.hyperball:
            self._hyperball_layouts = self._get_hyperball_layouts()
            self._hyperball_layout_by_param = {layout.param: layout for layout in self._hyperball_layouts}

            # the norm every sphere keeps (the same on every rank)
            for layout, norm in zip(self._hyperball_layouts, self._get_norms()):
                self.state[layout.param]["radius"] = norm

    def _get_hyperball_layouts(self) -> list[_HyperballLayout]:
        layouts = []
        head_dim = self.config.head_dim

        for param in self.params:
            _check_storage_placements(param)

            if self.config.batched_tensors:
                # a matrix of the batch (like an expert)
                unit_size = 1
            elif head_dim is not None:
                # a head
                unit_size = head_dim
            else:
                # the whole matrix
                unit_size = param.size(0)

            local_shape, global_offset = compute_local_shape_and_global_offset(
                param.shape, param.device_mesh, param.placements
            )

            local_indices = torch.arange(local_shape[0], device=param.to_local().device) + global_offset[0]

            layouts.append(
                _HyperballLayout(
                    param=param,
                    num_units=param.size(0) // unit_size,
                    local_unit_ids=local_indices // unit_size,
                    broadcast_shape=(-1,) + (1,) * (param.ndim - 1),
                )
            )

        return layouts

    def _get_local_radii(self, param: DTensor) -> torch.Tensor:
        """the radius of every index of the first dimension of the local shard, broadcast to the local shard"""

        layout = self._hyperball_layout_by_param[param]
        radius = self.state[param]["radius"]
        return radius[layout.local_unit_ids].view(layout.broadcast_shape).to(param.dtype)

    def _get_norms(self) -> list[torch.Tensor]:
        """the norm of every sphere of every parameter (fp32, the same on every rank), the sums of squares of the local
        shards are reduced over the sharding axis together (one all-reduce)"""

        squared_norms = []
        for layout in self._hyperball_layouts:
            local = layout.param.to_local().detach()
            # sum of squares of every index of the first dimension, summed per sphere
            dtype = torch.promote_types(local.dtype, torch.float32)
            squares = local.flatten(1).to(dtype).square().sum(dim=1)
            squared_norm = torch.zeros(layout.num_units, dtype=dtype, device=local.device)
            squared_norms.append(squared_norm.index_add_(0, layout.local_unit_ids, squares))

        if len(squared_norms) == 0:
            return []

        flat = torch.cat(squared_norms)

        mesh = self._hyperball_layouts[0].param.device_mesh
        if mesh.size(mesh.mesh_dim_names.index(_SHARDING_MESH_AXIS)) > 1:
            dist.all_reduce(flat, group=mesh.get_group(_SHARDING_MESH_AXIS))

        return list(flat.sqrt_().split([layout.num_units for layout in self._hyperball_layouts]))
