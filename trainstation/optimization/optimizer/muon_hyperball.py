from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from trainstation.optimization.optimizer.muonw import _SHARDING_MESH_AXIS, MuonW


if TYPE_CHECKING:
    from trainstation.optimization.flex_shard.dist_compute_heavy_optimizer import _ParameterComputeLayout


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


class MuonHyperball(MuonW):
    """Muon on the hyperball (lm-engine's MuonHyperball): every matrix keeps the norm it had at the start, the
    orthogonalized update is normalized, every step moves the matrix by lr * R along it and projects the matrix back
    on the sphere of radius R:
        u <- NS(momentum) / ||u||
        W <- W - lr * R * u
        W <- R * W / ||W||

    every matrix is on its own sphere, the heads of the param groups with split heads and the experts of a MoE are
    each on their own sphere (like they are orthogonalized), the weight decay and the scale of the lr with the shape of
    the matrix (adjust_lr_fn) aren't used. Every parameter of the optimizer is on the hyperball, the other parameters
    (the norms, the embedding, the LM head and the router) are trained with another optimizer (like AdamHyperball with
    its `hyperball: false` groups) through the param groups of `optimizer_args`

    the radii are reduced over the shards of the parameters, the norms of the updated matrices are reduced together
    (one all-reduce) after the matrices are updated
    """

    class Config(MuonW.Config):
        # not used on the hyperball
        weight_decay: float = 0

    def _compute_update(self, compute_layout: _ParameterComputeLayout, compute: torch.Tensor) -> None:
        """orthogonalizes the input and normalizes it, every matrix of a batch (a head or an expert) on its own"""

        super()._compute_update(compute_layout, compute)

        if compute_layout.compute_view is not None:
            compute = compute_layout.compute_view.view_as_matrix_batch(compute)

        # at least fp32
        norms = compute.norm(dim=(-2, -1), keepdim=True, dtype=torch.promote_types(compute.dtype, torch.float32))
        compute.div_(norms.add_(self._group(compute_layout)["eps"]))

    def _apply_update(self, compute_layout: _ParameterComputeLayout, direction: torch.Tensor) -> None:
        """moves the shard of the parameter by lr * R along the normalized update (the projection on the sphere is after
        every parameter is updated)"""

        param = compute_layout.param.to_local()
        if compute_layout.storage_is_compute_ready:
            param = param.detach()

        param.addcmul_(
            direction, self._get_local_radii(compute_layout.param), value=-self._group(compute_layout)["lr"]
        )
        torch.autograd.graph.increment_version(compute_layout.param)

    @torch.no_grad()
    def step(self) -> None:
        super().step()

        # project every updated matrix back on its sphere
        norms = self._get_norms()

        for layout, norm in zip(self._hyperball_layouts, norms):
            radius = self.state[layout.param]["radius"]
            eps = self._hyperball_eps[layout.param]
            scale = (radius / norm.add_(eps))[layout.local_unit_ids].view(layout.broadcast_shape)

            layout.param.to_local().mul_(scale.to(layout.param.dtype))
            torch.autograd.graph.increment_version(layout.param)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        super().reset_parameters()

        self._hyperball_layouts = self._get_hyperball_layouts()
        self._hyperball_layout_by_param = {layout.param: layout for layout in self._hyperball_layouts}
        self._hyperball_eps = {param: group["eps"] for group in self.param_groups for param in group["params"]}

        # the norm every sphere keeps (the same on every rank)
        for layout, norm in zip(self._hyperball_layouts, self._get_norms()):
            self.state[layout.param]["radius"] = norm

    def _get_hyperball_layouts(self) -> list[_HyperballLayout]:
        layouts = []

        for group in self.param_groups:
            head_dim = group.get("head_dim", self.config.head_dim)

            for param in group["params"]:
                _check_storage_placements(param)

                if param.ndim == 3:
                    # an expert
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


def _check_storage_placements(param: Any) -> None:
    """the parameters are sharded on the first dimension on the sharding axis and replicated on the other axes (FSDP),
    the norms are reduced over the sharding axis"""

    assert isinstance(param, DTensor), "MuonHyperball needs DTensor parameters"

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
