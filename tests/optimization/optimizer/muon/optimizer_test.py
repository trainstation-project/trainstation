import copy
from collections.abc import Iterator

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError
from torch.distributed.device_mesh import DeviceMesh

from tests.helpers import distribute_like_fsdp, single_rank_data_parallel_mesh
from trainstation.optimization.optimizer import NS_COEFFICIENTS, Muon
from trainstation.optimization.optimizer.muon import optimizer as muon_module


@pytest.fixture(scope="module")
def mesh() -> Iterator[DeviceMesh]:
    # Muon (FlexShard) needs DTensor parameters, on a single rank every matrix is already whole
    with single_rank_data_parallel_mesh() as mesh:
        yield mesh


def _with_coefficients(config: dict) -> dict:
    if "coefficient_type" in config or "ns_steps_and_coefficients" in config:
        return config

    return {**config, "coefficient_type": "quintic"}


def _muon_config(head_dim: int | None = None, **config) -> Muon.Config:
    """a config of Muon, with a head_dim the 2D weights are split in heads (split_heads with the head_dim the
    optimizer container takes from the modules)"""

    config = Muon.Config(**_with_coefficients(config), split_heads=head_dim is not None)
    return config if head_dim is None else config.with_head_dim(head_dim)


def _muon(params: list[nn.Parameter], **config) -> Muon:
    names = [f"param_{i}" for i in range(len(params))]
    return _muon_config(lr=0.02, **config)(params=params, param_names=names)


def _parameters(mesh: DeviceMesh, *tensors: torch.Tensor) -> list[nn.Parameter]:
    return [nn.Parameter(distribute_like_fsdp(tensor, mesh)) for tensor in tensors]


def _matrices() -> list[torch.Tensor]:
    torch.manual_seed(0)
    # a wide and a tall matrix (the tall one is orthogonalized transposed)
    return [torch.randn(16, 8), torch.randn(4, 16)]


def _torch_muon_gradient(gradient: torch.Tensor, momentum: float = 0.95) -> torch.Tensor:
    """the gradient for torch's Muon to match Muon: torch's momentum averages the gradients (lerp) and Muon's sums them,
    with the gradient divided by (1 - momentum) torch's momentum and Newton-Schulz input are Muon's"""

    return gradient / (1 - momentum)


def _set_gradients(params: list[nn.Parameter], gradients: list[torch.Tensor], mesh: DeviceMesh) -> None:
    # copies, on a single rank a distributed tensor can share the storage of the tensor
    for param, gradient in zip(params, gradients):
        param.grad = distribute_like_fsdp(gradient.clone(), mesh)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"nesterov": False},
        {"weight_decay": 0},
        {"momentum": 0.9, "ns_steps_and_coefficients": [(3, NS_COEFFICIENTS["simple"][0][1])]},
        {"ns_steps_and_coefficients": [(4, (3, -4, 2))]},
        {"adjust_lr_fn": "match_rms_adamw"},
        {"adjust_lr_fn": "spectral_unclamped"},
    ],
)
def test_muon_matches_torch_muon(mesh: DeviceMesh, config: dict) -> None:
    matrices = _matrices()
    params = _parameters(mesh, *matrices)
    torch_params = [nn.Parameter(matrix.clone()) for matrix in matrices]

    config = {"ns_steps_and_coefficients": NS_COEFFICIENTS["simple"], **config}
    optimizer = _muon(params, **config)

    # torch's Muon has a single (number of steps, coefficients)
    torch_config = dict(config)
    if "ns_steps_and_coefficients" in torch_config:
        ((torch_config["ns_steps"], torch_config["ns_coefficients"]),) = torch_config.pop("ns_steps_and_coefficients")

    torch_optimizer = torch.optim.Muon(torch_params, lr=0.02, **torch_config)

    for _ in range(5):
        gradients = [torch.randn_like(matrix) for matrix in matrices]

        _set_gradients(params, gradients, mesh)
        optimizer.step()

        for param, gradient in zip(torch_params, gradients):
            param.grad = _torch_muon_gradient(gradient, config.get("momentum", 0.95))
        torch_optimizer.step()

    # the momentum (a sum and an average of the gradients) rounds a little differently
    for param, torch_param in zip(params, torch_params):
        torch.testing.assert_close(param.full_tensor(), torch_param.detach())


def test_batched_matrices_are_orthogonalized_independently(mesh: DeviceMesh) -> None:
    # like the weights of the experts of a MoE
    torch.manual_seed(0)
    W = torch.randn(3, 16, 8)
    (param,) = _parameters(mesh, W)
    references = [nn.Parameter(W[i].clone()) for i in range(3)]

    optimizer = _muon([param], batched_tensors=True, ns_steps_and_coefficients=NS_COEFFICIENTS["simple"])
    torch_optimizer = torch.optim.Muon(references, lr=0.02)

    for _ in range(3):
        gradient = torch.randn_like(W)
        _set_gradients([param], [gradient], mesh)
        optimizer.step()

        for i, reference in enumerate(references):
            reference.grad = _torch_muon_gradient(gradient[i])
        torch_optimizer.step()

    # the batched and the single matrix kernels can round differently in bf16
    torch.testing.assert_close(param.full_tensor(), torch.stack(references).detach(), rtol=1e-2, atol=1e-3)


def test_heads_are_orthogonalized_independently(mesh: DeviceMesh) -> None:
    # like the query, key and value projection of the attention: 3 heads of 4 rows
    torch.manual_seed(0)
    W = torch.randn(12, 8)
    (param,) = _parameters(mesh, W)
    heads = [nn.Parameter(head.clone()) for head in W.split(4)]

    optimizer = _muon([param], head_dim=4, ns_steps_and_coefficients=NS_COEFFICIENTS["simple"])
    torch_optimizer = torch.optim.Muon(heads, lr=0.02)

    for _ in range(3):
        gradient = torch.randn_like(W)
        _set_gradients([param], [gradient], mesh)
        optimizer.step()

        for head, head_gradient in zip(heads, gradient.split(4)):
            head.grad = _torch_muon_gradient(head_gradient)
        torch_optimizer.step()

    # the batched and the single matrix kernels can round differently in bf16
    torch.testing.assert_close(param.full_tensor(), torch.cat(heads).detach(), rtol=1e-2, atol=1e-3)


def test_muon_leaves_the_gradients_unchanged(mesh: DeviceMesh) -> None:
    # without max_grad_norm
    params = _parameters(mesh, *_matrices())
    optimizer = _muon(params)

    gradients = [torch.randn_like(param.full_tensor()) for param in params]
    _set_gradients(params, gradients, mesh)
    optimizer.step()

    for param, gradient in zip(params, gradients):
        assert torch.equal(param.grad.full_tensor(), gradient)


@pytest.mark.parametrize("hyperball", [False, True])
def test_max_grad_norm_clips_the_gradients_of_the_optimizer_together(mesh: DeviceMesh, hyperball: bool) -> None:
    max_grad_norm = 0.5
    matrices = _matrices()
    params = _parameters(mesh, *matrices)
    reference_params = _parameters(mesh, *matrices)

    optimizer = _muon(params, max_grad_norm=max_grad_norm, hyperball=hyperball, momentum=0.9)
    reference = _muon(reference_params, hyperball=hyperball, momentum=0.9)

    for _ in range(3):
        gradients = [torch.randn_like(matrix) for matrix in matrices]
        norm = torch.linalg.vector_norm(torch.stack([gradient.norm() for gradient in gradients]))
        assert norm > max_grad_norm

        clipped_gradients = [gradient * (max_grad_norm / norm) for gradient in gradients]

        _set_gradients(params, gradients, mesh)
        optimizer.step()

        # the gradients are clipped in place
        for param, clipped_gradient in zip(params, clipped_gradients):
            torch.testing.assert_close(param.grad.full_tensor(), clipped_gradient)

        _set_gradients(reference_params, clipped_gradients, mesh)
        reference.step()

    for param, reference_param in zip(params, reference_params):
        torch.testing.assert_close(param.full_tensor(), reference_param.full_tensor())


def test_max_grad_norm_leaves_smaller_gradients_unchanged(mesh: DeviceMesh) -> None:
    matrices = _matrices()
    params = _parameters(mesh, *matrices)
    reference_params = _parameters(mesh, *matrices)

    optimizer = _muon(params, max_grad_norm=1e6)
    reference = _muon(reference_params)

    for _ in range(3):
        gradients = [torch.randn_like(matrix) for matrix in matrices]
        _set_gradients(params, gradients, mesh)
        optimizer.step()
        _set_gradients(reference_params, gradients, mesh)
        reference.step()

    for param, reference_param in zip(params, reference_params):
        assert torch.equal(param.full_tensor(), reference_param.full_tensor())


def test_muon_needs_dtensor_matrices(mesh: DeviceMesh) -> None:
    with pytest.raises(ValueError, match="Muon needs 2D parameters"):
        _muon(_parameters(mesh, torch.randn(4)))

    with pytest.raises(AssertionError, match="needs DTensor parameters"):
        _muon([nn.Parameter(torch.randn(4, 4))])


@pytest.mark.parametrize(
    "hyperparameters",
    [
        {"momentum": -1},
        {"eps": -1},
        {"weight_decay": -1},
        {"ns_steps_and_coefficients": []},
        {"ns_steps_and_coefficients": [(2.5, (1, 2, 3))]},
        {"ns_steps_and_coefficients": [(0, (1, 2, 3))]},
        {"ns_steps_and_coefficients": [(5, (1, 2))]},
        {"adjust_lr_fn": "unknown"},
        {"max_grad_norm": 0},
        {"max_grad_norm": -1},
        {"coefficient_type": "unknown"},
    ],
)
def test_muon_validates_its_hyperparameters(hyperparameters: dict) -> None:
    with pytest.raises(ValidationError):
        Muon.Config(lr=0.02, **_with_coefficients(hyperparameters))


def test_head_dim_needs_2d_weights_with_whole_heads(mesh: DeviceMesh) -> None:
    with pytest.raises(AssertionError, match="divisible by head_dim"):
        _muon(_parameters(mesh, torch.randn(12, 8)), head_dim=5)

    with pytest.raises(ValueError, match="Muon needs 2D parameters"):
        _muon(_parameters(mesh, torch.randn(2, 12, 8)), head_dim=4)

    with pytest.raises(ValidationError, match="can't be split in heads"):
        Muon.Config(lr=0.02, coefficient_type="quintic", split_heads=True, batched_tensors=True)

    # the head_dim isn't part of the config, split_heads takes it from the modules
    with pytest.raises(ValidationError, match="head_dim"):
        Muon.Config(lr=0.02, coefficient_type="quintic", head_dim=4)


def test_3d_parameters_need_batched_tensors(mesh: DeviceMesh) -> None:
    # the first dimension of a 3D parameter is only a batch of matrices when it's marked with batched_tensors
    with pytest.raises(ValueError, match="mark the batches of matrices"):
        _muon(_parameters(mesh, torch.randn(3, 16, 8)))

    with pytest.raises(ValueError, match="batched_tensors needs 3D parameters"):
        _muon(_parameters(mesh, torch.randn(16, 8)), batched_tensors=True)


def test_muon_state_round_trips_through_the_flat_state_dict(mesh: DeviceMesh) -> None:
    params = _parameters(mesh, *_matrices())
    optimizer = _muon(params)
    _set_gradients(params, [torch.randn_like(param.full_tensor()) for param in params], mesh)
    optimizer.step()

    state_dict = copy.deepcopy(optimizer.state_dict())

    new_params = _parameters(mesh, *_matrices())
    new_optimizer = _muon(new_params)
    new_optimizer.load_state_dict(state_dict)

    for param, new_param in zip(params, new_params):
        assert torch.equal(
            new_optimizer.state[new_param]["momentum_buffer"].full_tensor(),
            optimizer.state[param]["momentum_buffer"].full_tensor(),
        )


def test_reset_parameters_zeroes_the_momentum(mesh: DeviceMesh) -> None:
    params = _parameters(mesh, *_matrices())
    optimizer = _muon(params)
    _set_gradients(params, [torch.randn_like(param.full_tensor()) for param in params], mesh)
    optimizer.step()

    optimizer.reset_parameters()

    for param in params:
        assert torch.equal(optimizer.state[param]["momentum_buffer"].full_tensor(), torch.zeros(param.shape))


# with hyperball

_LR = 0.02
_MOMENTUM = 0.95
_EPS = 1e-7


def _muon_hyperball(params: list[nn.Parameter], head_dim: int | None = None, **config) -> Muon:
    config = _muon_config(head_dim=head_dim, lr=_LR, momentum=_MOMENTUM, eps=_EPS, hyperball=True, **config)
    return config(params=params, param_names=[f"param_{i}" for i in range(len(params))])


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

    monkeypatch.setattr(muon_module, "_orthogonalize", orthogonalize)


def _check_against_the_reference(
    mesh: DeviceMesh, W: torch.Tensor, matrices: callable, steps_and_coefficients: list, **kwargs
) -> None:
    W = W.double()
    (param,) = _parameters(mesh, W)
    optimizer = _muon_hyperball([param], ns_steps_and_coefficients=steps_and_coefficients, **kwargs)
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
    _check_against_the_reference(mesh, torch.randn(shape), lambda W: W, NS_COEFFICIENTS["simple"])


def test_several_newton_schulz_iterations(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    # lm-engine's hybrid_ns
    torch.manual_seed(0)
    _check_against_the_reference(
        mesh,
        torch.randn(16, 8),
        lambda W: W,
        NS_COEFFICIENTS["deepseekv4"],
    )


def test_exactly_one_of_coefficient_type_or_ns_steps_and_coefficients() -> None:
    match = "exactly one of coefficient_type or ns_steps_and_coefficients should be specified"

    with pytest.raises(ValidationError, match=match):
        Muon.Config(lr=0.02, coefficient_type="simple", ns_steps_and_coefficients=NS_COEFFICIENTS["simple"])

    with pytest.raises(ValidationError, match=match):
        Muon.Config(lr=0.02)

    Muon.Config(lr=0.02, coefficient_type="simple")
    Muon.Config(lr=0.02, ns_steps_and_coefficients=NS_COEFFICIENTS["simple"])


@pytest.mark.parametrize("coefficient_type", list(NS_COEFFICIENTS))
def test_coefficient_type_picks_its_newton_schulz_iterations(mesh: DeviceMesh, coefficient_type: str) -> None:
    optimizer = _muon(_parameters(mesh, torch.randn(16, 8)), coefficient_type=coefficient_type)
    assert optimizer._ns_steps_and_coefficients == NS_COEFFICIENTS[coefficient_type]


# a 16 x 8 matrix: every quintic iteration is 2 * (2 * 8^2 * 16 + 8^3) FLOPs, a cubic one 2 * (2 * 8^2 * 16)
_MATRIX_FLOPS = 2 * (2 * 8**2 * 16 + 8**3)
_CUBIC_MATRIX_FLOPS = 2 * (2 * 8**2 * 16)
# a head of 4 x 8
_HEAD_FLOPS = 2 * (2 * 4**2 * 8 + 4**3)


@pytest.mark.parametrize(
    "shapes,config,num_flops",
    [
        ([(16, 8)], {"coefficient_type": "simple"}, 5 * _MATRIX_FLOPS),
        # the short and the long side, not the rows and the columns
        ([(8, 16)], {"coefficient_type": "simple"}, 5 * _MATRIX_FLOPS),
        ([(16, 8), (8, 16)], {"coefficient_type": "deepseekv4"}, 2 * 10 * _MATRIX_FLOPS),
        # every head
        ([(12, 8)], {"coefficient_type": "simple", "head_dim": 4}, 3 * 5 * _HEAD_FLOPS),
        # every matrix of the batch
        ([(3, 16, 8)], {"coefficient_type": "simple", "batched_tensors": True}, 3 * 5 * _MATRIX_FLOPS),
        # c = 0 skips the A^2 matmul
        ([(16, 8)], {"coefficient_type": "cubic5"}, 5 * _CUBIC_MATRIX_FLOPS),
    ],
)
def test_the_flops_of_the_newton_schulz_iterations(
    shapes: list[tuple[int, ...]], config: dict, num_flops: int
) -> None:
    # from the shapes of the parameters, without building the optimizer
    assert _muon_config(lr=0.02, **config).get_num_flops([torch.Size(shape) for shape in shapes]) == num_flops


def test_ns_steps_and_coefficients_are_its_newton_schulz_iterations(mesh: DeviceMesh) -> None:
    optimizer = _muon(_parameters(mesh, torch.randn(16, 8)), ns_steps_and_coefficients=[(4, (3, -4, 2))])
    assert optimizer._ns_steps_and_coefficients == [(4, (3, -4, 2))]


def test_cubic_iterations_skip_the_square_of_the_gram_matrix() -> None:
    # c = 0: X <- aX + bAX, like the general iteration without the A^2 term
    torch.manual_seed(0)
    G = torch.randn(3, 16, 8)

    X = G.double().transpose(-2, -1)
    X = X / X.norm(dim=(-2, -1), keepdim=True)
    for steps, (a, b, _) in NS_COEFFICIENTS["cubic5"]:
        for _ in range(steps):
            X = a * X + b * (X @ X.transpose(-2, -1)) @ X
    expected = X.transpose(-2, -1)

    for update in [G, G[0]]:
        orthogonalized = muon_module._orthogonalize(update, NS_COEFFICIENTS["cubic5"], eps=1e-7)
        # bf16 iterations
        torch.testing.assert_close(
            orthogonalized.double(), expected if update.dim() == 3 else expected[0], rtol=0, atol=3e-2
        )


def test_quintic_newton_schulz_iterations(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    torch.manual_seed(0)
    _check_against_the_reference(mesh, torch.randn(16, 8), lambda W: W, NS_COEFFICIENTS["quintic"])


def test_every_head_is_on_its_own_sphere(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    # like the query, key and value projection of the attention: 3 heads of 4 rows
    torch.manual_seed(0)
    _check_against_the_reference(
        mesh, torch.randn(12, 8), lambda W: W.view(-1, 4, 8), NS_COEFFICIENTS["simple"], head_dim=4
    )


def test_every_expert_is_on_its_own_sphere(mesh: DeviceMesh, fp64_newton_schulz: None) -> None:
    torch.manual_seed(0)
    _check_against_the_reference(
        mesh, torch.randn(3, 16, 8), lambda W: W, NS_COEFFICIENTS["simple"], batched_tensors=True
    )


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
    optimizer = _muon_hyperball([param], head_dim=head_dim, batched_tensors=W.ndim == 3)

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
    state_dict = copy.deepcopy(optimizer.state_dict())

    loaded_params = _parameters(mesh, params[0].full_tensor().detach())
    loaded = _muon_hyperball(loaded_params)
    loaded.load_state_dict(state_dict)

    # the radius of the start, not the one of the loaded weights
    assert torch.equal(loaded.state[loaded_params[0]]["radius"], optimizer.state[params[0]]["radius"])

    gradient = torch.randn_like(W)
    for optimizer_, params_ in ((optimizer, params), (loaded, loaded_params)):
        _set_gradients(params_, [gradient], mesh)
        optimizer_.step()

    assert torch.equal(loaded_params[0].full_tensor(), params[0].full_tensor())
