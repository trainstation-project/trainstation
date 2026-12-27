import copy
from collections.abc import Iterator

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError
from torch.distributed.device_mesh import DeviceMesh

from tests.helpers import distribute_like_fsdp, single_rank_data_parallel_mesh
from trainstation.optimization.optimizer import MuonW
from trainstation.optimization.state_dict import get_flat_optimizer_state_dict, load_flat_optimizer_state_dict


@pytest.fixture(scope="module")
def mesh() -> Iterator[DeviceMesh]:
    # MuonW (FlexShard) needs DTensor parameters, on a single rank every matrix is already whole
    with single_rank_data_parallel_mesh() as mesh:
        yield mesh


def _muon(params: list[nn.Parameter], **config) -> MuonW:
    names = [f"param_{i}" for i in range(len(params))]
    return MuonW.Config(lr=0.02, **config)(params=[{"params": params, "param_names": names}])


def _parameters(mesh: DeviceMesh, *tensors: torch.Tensor) -> list[nn.Parameter]:
    return [nn.Parameter(distribute_like_fsdp(tensor, mesh)) for tensor in tensors]


def _matrices() -> list[torch.Tensor]:
    torch.manual_seed(0)
    # a wide and a tall matrix (the tall one is orthogonalized transposed)
    return [torch.randn(16, 8), torch.randn(4, 16)]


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
        {"momentum": 0.9, "ns_steps_and_coefficients": [(3, (3.4445, -4.7750, 2.0315))]},
        {"ns_steps_and_coefficients": [(4, (3, -4, 2))]},
        {"adjust_lr_fn": "match_rms_adamw"},
        {"adjust_lr_fn": "spectral_unclamped"},
    ],
)
def test_muon_matches_torch_muon(mesh: DeviceMesh, config: dict) -> None:
    matrices = _matrices()
    params = _parameters(mesh, *matrices)
    torch_params = [nn.Parameter(matrix.clone()) for matrix in matrices]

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
            param.grad = gradient
        torch_optimizer.step()

    for param, torch_param in zip(params, torch_params):
        assert torch.equal(param.full_tensor(), torch_param)


def test_batched_matrices_are_orthogonalized_independently(mesh: DeviceMesh) -> None:
    # like the weights of the experts of a MoE
    torch.manual_seed(0)
    W = torch.randn(3, 16, 8)
    (param,) = _parameters(mesh, W)
    references = [nn.Parameter(W[i].clone()) for i in range(3)]

    optimizer = _muon([param])
    torch_optimizer = torch.optim.Muon(references, lr=0.02)

    for _ in range(3):
        gradient = torch.randn_like(W)
        _set_gradients([param], [gradient], mesh)
        optimizer.step()

        for i, reference in enumerate(references):
            reference.grad = gradient[i]
        torch_optimizer.step()

    # the batched and the single matrix kernels can round differently in bf16
    torch.testing.assert_close(param.full_tensor(), torch.stack(references).detach(), rtol=1e-2, atol=1e-3)


def test_heads_are_orthogonalized_independently(mesh: DeviceMesh) -> None:
    # like the query, key and value projection of the attention: 3 heads of 4 rows
    torch.manual_seed(0)
    W = torch.randn(12, 8)
    (param,) = _parameters(mesh, W)
    heads = [nn.Parameter(head.clone()) for head in W.split(4)]

    optimizer = _muon([param], head_dim=4)
    torch_optimizer = torch.optim.Muon(heads, lr=0.02)

    for _ in range(3):
        gradient = torch.randn_like(W)
        _set_gradients([param], [gradient], mesh)
        optimizer.step()

        for head, head_gradient in zip(heads, gradient.split(4)):
            head.grad = head_gradient
        torch_optimizer.step()

    # the batched and the single matrix kernels can round differently in bf16
    torch.testing.assert_close(param.full_tensor(), torch.cat(heads).detach(), rtol=1e-2, atol=1e-3)


def test_muon_leaves_the_gradients_unchanged(mesh: DeviceMesh) -> None:
    params = _parameters(mesh, *_matrices())
    optimizer = _muon(params)

    gradients = [torch.randn_like(param.full_tensor()) for param in params]
    _set_gradients(params, gradients, mesh)
    optimizer.step()

    for param, gradient in zip(params, gradients):
        assert torch.equal(param.grad.full_tensor(), gradient)


def test_muon_needs_dtensor_matrices(mesh: DeviceMesh) -> None:
    with pytest.raises(AssertionError, match="2 or 3 dimensions"):
        _muon(_parameters(mesh, torch.randn(4)))

    with pytest.raises(AssertionError, match="needs DTensor parameters"):
        _muon([nn.Parameter(torch.randn(4, 4))])


@pytest.mark.parametrize(
    "hyperparameters",
    [
        {"momentum": -1},
        {"eps": -1},
        {"ns_steps_and_coefficients": []},
        {"ns_steps_and_coefficients": [(2.5, (1, 2, 3))]},
        {"ns_steps_and_coefficients": [(0, (1, 2, 3))]},
        {"ns_steps_and_coefficients": [(5, (1, 2))]},
        {"adjust_lr_fn": "unknown"},
    ],
)
def test_muon_validates_the_hyperparameters_of_every_param_group(mesh: DeviceMesh, hyperparameters: dict) -> None:
    # a param group can override the hyperparameters of the config
    params = _parameters(mesh, *_matrices())
    group = {"params": params, "param_names": [f"param_{i}" for i in range(len(params))], **hyperparameters}

    with pytest.raises(ValueError, match="unsupported MuonW group 0"):
        MuonW.Config(lr=0.02)(params=[group])


@pytest.mark.parametrize("ns_steps_and_coefficients", [[], [(0, (1, 2, 3))], [(5, (1, 2))]])
def test_muon_validates_the_newton_schulz_iterations_of_the_config(ns_steps_and_coefficients: list) -> None:
    with pytest.raises(ValidationError):
        MuonW.Config(lr=0.02, ns_steps_and_coefficients=ns_steps_and_coefficients)


def test_head_dim_needs_2d_weights_with_whole_heads(mesh: DeviceMesh) -> None:
    with pytest.raises(AssertionError, match="divisible by head_dim"):
        _muon(_parameters(mesh, torch.randn(12, 8)), head_dim=5)

    with pytest.raises(AssertionError, match="only 2D weights"):
        _muon(_parameters(mesh, torch.randn(2, 12, 8)), head_dim=4)


def test_muon_state_round_trips_through_the_flat_state_dict(mesh: DeviceMesh) -> None:
    params = _parameters(mesh, *_matrices())
    optimizer = _muon(params)
    _set_gradients(params, [torch.randn_like(param.full_tensor()) for param in params], mesh)
    optimizer.step()

    state_dict = copy.deepcopy(get_flat_optimizer_state_dict(optimizer))

    new_params = _parameters(mesh, *_matrices())
    new_optimizer = _muon(new_params)
    load_flat_optimizer_state_dict(new_optimizer, state_dict)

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
