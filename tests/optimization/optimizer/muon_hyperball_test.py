import copy
from collections.abc import Iterator

import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from tests.helpers import distribute_like_fsdp, single_rank_data_parallel_mesh
from trainstation.optimization.optimizer import MuonHyperball
from trainstation.optimization.optimizer import muonw as muonw_module
from trainstation.optimization.state_dict import get_flat_optimizer_state_dict, load_flat_optimizer_state_dict


_LR = 0.02
_MOMENTUM = 0.95
_EPS = 1e-7
_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


@pytest.fixture(scope="module")
def mesh() -> Iterator[DeviceMesh]:
    with single_rank_data_parallel_mesh() as mesh:
        yield mesh


def _muon_hyperball(params: list[nn.Parameter], head_dim: int | None = None, **config) -> MuonHyperball:
    group = {"params": params, "param_names": [f"param_{i}" for i in range(len(params))]}
    if head_dim is not None:
        group["head_dim"] = head_dim

    return MuonHyperball.Config(lr=_LR, momentum=_MOMENTUM, eps=_EPS, **config)(params=[group])


def _parameters(mesh: DeviceMesh, *tensors: torch.Tensor) -> list[nn.Parameter]:
    return [nn.Parameter(distribute_like_fsdp(tensor, mesh)) for tensor in tensors]


def _set_gradients(params: list[nn.Parameter], gradients: list[torch.Tensor], mesh: DeviceMesh) -> None:
    for param, gradient in zip(params, gradients):
        param.grad = distribute_like_fsdp(gradient.clone(), mesh)


def _newton_schulz(G: torch.Tensor, steps_and_coefficients: list) -> torch.Tensor:
    # lm-engine's _zeropower_via_newtonschulz, in fp64 (the kernels of the optimizer round differently in bf16)
    X = G.double()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-1, -2)

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)

    for steps, (a, b, c) in steps_and_coefficients:
        for _ in range(steps):
            A = X @ X.transpose(-1, -2)
            B = b * A + c * A @ A
            X = a * X + B @ X

    return X.transpose(-1, -2) if transposed else X


class _Reference:
    """lm-engine's MuonHyperball update of a batch of matrices (every matrix on its own sphere)"""

    def __init__(self, W: torch.Tensor, steps_and_coefficients: list) -> None:
        self.W = W.clone()
        self.momentum = torch.zeros_like(W)
        self.R = W.norm(dim=(-2, -1), keepdim=True)
        self.steps_and_coefficients = steps_and_coefficients

    def step(self, gradient: torch.Tensor) -> None:
        self.momentum.mul_(_MOMENTUM).add_(gradient)
        update = gradient + _MOMENTUM * self.momentum

        u = _newton_schulz(update, self.steps_and_coefficients)
        u = u / (u.norm(dim=(-2, -1), keepdim=True) + _EPS)

        self.W -= _LR * self.R * u
        self.W = self.R * self.W / (self.W.norm(dim=(-2, -1), keepdim=True) + _EPS)


@pytest.fixture
def fp64_newton_schulz(monkeypatch: pytest.MonkeyPatch) -> None:
    """the optimizer's Newton-Schulz iterations in fp64, so the update compares exactly with the reference"""

    def orthogonalize(update: torch.Tensor, steps_and_coefficients: list, eps: float) -> torch.Tensor:
        X = update.double()
        transposed = X.size(-2) > X.size(-1)
        if transposed:
            X = X.transpose(-2, -1)

        X = X / X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)

        for steps, (a, b, c) in steps_and_coefficients:
            for _ in range(steps):
                A = X @ X.transpose(-2, -1)
                X = a * X + (b * A + c * A @ A) @ X

        return X.transpose(-2, -1) if transposed else X

    monkeypatch.setattr(muonw_module, "_orthogonalize", orthogonalize)


def _check_against_the_reference(
    mesh: DeviceMesh, W: torch.Tensor, matrices: callable, steps_and_coefficients: list, **kwargs
) -> None:
    W = W.double()
    (param,) = _parameters(mesh, W)
    optimizer = _muon_hyperball([param], **kwargs)
    reference = _Reference(matrices(W), steps_and_coefficients)

    for _ in range(5):
        gradient = torch.randn_like(W)
        _set_gradients([param], [gradient], mesh)
        optimizer.step()
        reference.step(matrices(gradient))

    W_new = matrices(param.full_tensor())
    # the eps differ a little (the norm is clamped by the optimizer and offset by lm-engine)
    torch.testing.assert_close(W_new, reference.W, rtol=0, atol=1e-6)
    # every matrix is still on its sphere
    torch.testing.assert_close(W_new.norm(dim=(-2, -1)), matrices(W).norm(dim=(-2, -1)))


@pytest.mark.parametrize("shape", [(16, 8), (4, 16)])
def test_muon_hyperball_matches_lm_engine(mesh: DeviceMesh, fp64_newton_schulz: None, shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    _check_against_the_reference(mesh, torch.randn(shape), lambda W: W, [(5, _COEFFICIENTS)])


def test_several_newton_schulz_iterations(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    # lm-engine's hybrid_ns
    torch.manual_seed(0)
    _check_against_the_reference(
        mesh,
        torch.randn(16, 8),
        lambda W: W,
        [(8, _COEFFICIENTS), (2, (2, -1.5, 0.5))],
        ns_steps_and_coefficients=[(8, _COEFFICIENTS), (2, (2, -1.5, 0.5))],
    )


def test_every_head_is_on_its_own_sphere(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    # like the query, key and value projection of the attention: 3 heads of 4 rows
    torch.manual_seed(0)
    _check_against_the_reference(
        mesh, torch.randn(12, 8), lambda W: W.view(-1, 4, 8), [(5, _COEFFICIENTS)], head_dim=4
    )


def test_every_expert_is_on_its_own_sphere(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    torch.manual_seed(0)
    _check_against_the_reference(mesh, torch.randn(3, 16, 8), lambda W: W, [(5, _COEFFICIENTS)])


@pytest.mark.parametrize(
    "shape,head_dim,spheres",
    [((16, 8), None, lambda W: W), ((12, 8), 4, lambda W: W.view(-1, 4, 8)), ((3, 16, 8), None, lambda W: W)],
)
def test_bf16_newton_schulz_keeps_every_sphere(
    mesh: DeviceMesh, shape: tuple[int, ...], head_dim: int | None, spheres: callable
) -> None:
    torch.manual_seed(0)
    W = torch.randn(shape)
    (param,) = _parameters(mesh, W)
    optimizer = _muon_hyperball([param], head_dim=head_dim)

    for _ in range(5):
        _set_gradients([param], [torch.randn_like(W)], mesh)
        optimizer.step()

    W_new = spheres(param.full_tensor())
    assert not torch.allclose(W_new, spheres(W))
    torch.testing.assert_close(W_new.norm(dim=(-2, -1)), spheres(W).norm(dim=(-2, -1)))


def test_reset_parameters_takes_the_radius_of_the_current_weights(mesh: DeviceMesh) -> None:
    torch.manual_seed(0)
    (param,) = _parameters(mesh, torch.randn(12, 8))
    optimizer = _muon_hyperball([param], head_dim=4)

    with torch.no_grad():
        param.mul_(2)
    optimizer.reset_parameters()

    torch.testing.assert_close(optimizer.state[param]["radius"], param.full_tensor().view(-1, 4, 8).norm(dim=(-2, -1)))


def test_muon_hyperball_state_round_trips_through_the_flat_state_dict(mesh: DeviceMesh) -> None:
    torch.manual_seed(0)
    W = torch.randn(16, 8)
    params = _parameters(mesh, W)
    optimizer = _muon_hyperball(params)

    _set_gradients(params, [torch.randn_like(W)], mesh)
    optimizer.step()
    # a copy, the state dict holds the tensors of the optimizer's state
    state_dict = copy.deepcopy(get_flat_optimizer_state_dict(optimizer))

    loaded_params = _parameters(mesh, params[0].full_tensor().detach())
    loaded = _muon_hyperball(loaded_params)
    load_flat_optimizer_state_dict(loaded, state_dict)

    # the radius of the start, not the one of the loaded weights
    assert torch.equal(loaded.state[loaded_params[0]]["radius"], optimizer.state[params[0]]["radius"])

    gradient = torch.randn_like(W)
    for optimizer_, params_ in ((optimizer, params), (loaded, loaded_params)):
        _set_gradients(params_, [gradient], mesh)
        optimizer_.step()

    assert torch.equal(loaded_params[0].full_tensor(), params[0].full_tensor())
