from __future__ import annotations

import copy
from typing import Callable, Iterator

import pytest
import torch
from torch.nn.functional import silu

from tests.helpers import requires_graph_capture
from trainstation.constants import MOE_EXPERT_FREQUENCY
from trainstation.graph_capture import GraphCaptureWrapper, graph_capture_teardown
from trainstation.kernels import Kernel, enable_kernels
from trainstation.metrics import get_extra_metrics, reset_extra_metrics
from trainstation.modeling_utils import GELU, GLU, MoE, NormalInit, ParameterizedExperts, ParameterizedLinear, SiLU
from trainstation.packages import is_triton_available


if is_triton_available():
    from trainstation.modeling_utils.mlp_blocks.scattermoe import scattermoe


def _scattermoe(*args: torch.Tensor) -> torch.Tensor:
    return scattermoe(*args)[0]


_HIDDEN_SIZE = 128
_NUM_EXPERTS = 8
_INTERMEDIATE_SIZE = 64

_needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_triton_available(), reason="ScatterMoE needs a GPU and triton"
)


def _moe(
    bias: bool = False,
    normalized_topk: bool = True,
    activation: GLU.Config | None = None,
    sizes: tuple[int, int, int, int] = (_HIDDEN_SIZE, _INTERMEDIATE_SIZE, _NUM_EXPERTS, 2),
    std: float = 0.1,
) -> MoE:
    D, F, E, K = sizes
    normal = NormalInit.Config(std=std)

    return MoE.Config(
        router=ParameterizedLinear.Config(in_features=D, out_features=E, bias=False, weight_initializer=normal),
        up_projection=ParameterizedExperts.Config(
            num_experts=E, in_features=D, out_features=2 * F, bias=bias, weight_initializer=normal
        ),
        down_projection=ParameterizedExperts.Config(
            num_experts=E, in_features=F, out_features=D, bias=bias, weight_initializer=normal
        ),
        activation=GLU.Config(activation=SiLU.Config()) if activation is None else activation,
        num_experts_per_tok=K,
        normalized_topk=normalized_topk,
    ).with_inferred(layer_idx=0)()


def _forward_backward(moe: MoE, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    reset_extra_metrics()
    moe.zero_grad()

    x = x.detach().requires_grad_()
    y = moe(x)
    y.square().sum().backward()

    gradients = {name: parameter.grad.clone() for name, parameter in moe.named_parameters()}
    gradients["input"] = x.grad.clone()

    return y.detach(), gradients


@pytest.fixture
def _highest_float32_matmul_precision() -> Iterator[None]:
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")

    yield

    torch.set_float32_matmul_precision(precision)


@_needs_gpu
@pytest.mark.usefixtures("_highest_float32_matmul_precision")
@pytest.mark.parametrize("normalized_topk", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scattermoe_matches_the_experts_loop(dtype: torch.dtype, normalized_topk: bool) -> None:

    torch.manual_seed(0)
    moe = _moe(normalized_topk=normalized_topk).to(device="cuda", dtype=dtype)
    x = torch.randn(4, 96, _HIDDEN_SIZE, device="cuda", dtype=dtype)

    y, gradients = _forward_backward(moe, x)

    with enable_kernels([Kernel.scattermoe]):
        y_scattermoe, gradients_scattermoe = _forward_backward(moe, x)

    assert gradients_scattermoe.keys() == gradients.keys()
    for name, expected, actual in [("output", y, y_scattermoe)] + [
        (name, gradient, gradients_scattermoe[name]) for name, gradient in gradients.items()
    ]:
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        else:
            error = (actual.float() - expected.float()).abs().max() / expected.float().abs().max()
            assert error < 2e-2, f"{name}: relative error {error:.2e}"


@_needs_gpu
def test_scattermoe_rejects_the_biases_of_the_experts() -> None:
    moe = _moe(bias=True).cuda()

    with enable_kernels([Kernel.scattermoe]):
        with pytest.raises(ValueError, match="biases of the experts"):
            moe(torch.randn(2, 8, _HIDDEN_SIZE, device="cuda"))


@_needs_gpu
def test_scattermoe_rejects_experts_without_a_swiglu() -> None:
    moe = _moe(activation=GLU.Config(activation=GELU.Config())).cuda()

    with enable_kernels([Kernel.scattermoe]):
        with pytest.raises(ValueError, match="needs experts with a SwiGLU"):
            moe(torch.randn(2, 8, _HIDDEN_SIZE, device="cuda"))


@pytest.mark.skipif(is_triton_available(), reason="checks the error without triton")
def test_scattermoe_needs_triton() -> None:
    moe = _moe()

    with enable_kernels([Kernel.scattermoe]):
        with pytest.raises(ValueError, match="needs triton"):
            moe(torch.randn(2, 8, _HIDDEN_SIZE))


_NAMES = ("output", "x", "up_weight", "down_weight", "router_weights")

_SHAPES = [
    (256, 256, 128, 8, 2),
    (1000, 512, 192, 16, 4),
    (777, 1024, 384, 64, 8),
    (300, 136, 40, 12, 3),
    (5, 64, 32, 32, 4),
    (1, 128, 64, 8, 2),
    (2048, 2048, 768, 128, 8),
    (2600, 264, 136, 4, 2),
]


def _inputs(T: int, D: int, F: int, E: int, K: int, seed: int = 0) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, D, device="cuda", generator=generator)
    up_weight = torch.randn(E, 2 * F, D, device="cuda", generator=generator) / D**0.5
    down_weight = torch.randn(E, D, F, device="cuda", generator=generator) / F**0.5
    logits = torch.randn(T, E, device="cuda", generator=generator)
    router_weights, selected_experts = logits.softmax(dim=-1).topk(K, dim=-1)
    grad_output = torch.randn(T, D, device="cuda", generator=generator)

    return x, up_weight, down_weight, router_weights, selected_experts, grad_output


def _experts_loop(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    router_weights: torch.Tensor,
    selected_experts: torch.Tensor,
) -> torch.Tensor:
    output = torch.zeros_like(x)
    for e in range(up_weight.size(0)):
        t, k = torch.where(selected_experts == e)
        if t.numel() > 0:
            h = x[t] @ up_weight[e].T
            y = (silu(h[:, 0::2]) * h[:, 1::2]) @ down_weight[e].T
            output = output.index_add(0, t, (y * router_weights[t, k, None]).to(x.dtype))

    return output


def _run(fn: Callable, inputs: tuple[torch.Tensor, ...], dtype: torch.dtype) -> list[torch.Tensor]:
    x, up_weight, down_weight, router_weights, selected_experts, grad_output = inputs
    leaves = [t.detach().to(dtype).requires_grad_() for t in (x, up_weight, down_weight, router_weights)]
    output = fn(*leaves, selected_experts)
    output.backward(grad_output.to(dtype))

    return [output.detach()] + [t.grad for t in leaves]


def _relative_error(a: torch.Tensor, b: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    a, b = a.double(), b.double()
    if dim is None:
        return (a - b).norm() / b.norm().clamp_min(1e-30)

    return (a - b).norm(dim=dim) / b.norm(dim=dim).clamp_min(1e-30)


def _check_against_oracle(
    results: list[torch.Tensor], oracle: list[torch.Tensor], baseline: list[torch.Tensor], floor: float
) -> None:
    for name, actual, expected, base in zip(_NAMES, results, oracle, baseline):
        error, base_error = _relative_error(actual, expected).item(), _relative_error(base, expected).item()
        assert error <= max(2 * base_error, floor), f"{name}: relative error {error:.3e}, eager {base_error:.3e}"

    for name, actual, expected in zip(_NAMES[:4], results, oracle):
        actual, expected = actual.flatten(1), expected.flatten(1)
        nonzero = expected.norm(dim=1) > 0
        if nonzero.any():
            worst = _relative_error(actual, expected, dim=1)[nonzero].max().item()
            assert worst <= 10 * floor, f"{name}: worst relative error of a token or expert {worst:.3e}"

        assert torch.all(actual[~nonzero] == 0), f"{name}: tokens and experts without inputs must be exactly zero"


@_needs_gpu
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "T{}_D{}_F{}_E{}_K{}".format(*s))
def test_scattermoe_matches_fp64_oracle(shape: tuple[int, ...]) -> None:
    inputs = _inputs(*shape)
    results = _run(_scattermoe, inputs, torch.bfloat16)
    oracle = _run(_experts_loop, inputs, torch.float64)
    baseline = _run(_experts_loop, inputs, torch.bfloat16)
    _check_against_oracle(results, oracle, baseline, floor=5e-3)


@_needs_gpu
def test_scattermoe_is_deterministic() -> None:
    inputs = _inputs(1000, 512, 192, 16, 4)
    first = _run(_scattermoe, inputs, torch.bfloat16)
    second = _run(_scattermoe, inputs, torch.bfloat16)

    for name, a, b in zip(_NAMES, first, second):
        assert torch.equal(a, b), name


@_needs_gpu
def test_scattermoe_rejects_bad_inputs() -> None:
    x, up_weight, down_weight, router_weights, selected_experts, _ = (
        t.bfloat16() if t.is_floating_point() else t for t in _inputs(16, 64, 32, 4, 2)
    )

    with pytest.raises(ValueError, match="one dtype"):
        scattermoe(x.float(), up_weight, down_weight, router_weights, selected_experts)
    with pytest.raises(ValueError, match="bf16 and fp32"):
        scattermoe(x.half(), up_weight.half(), down_weight.half(), router_weights, selected_experts)
    with pytest.raises(ValueError, match="up projection weight of shape"):
        scattermoe(x, up_weight[:, :, :32], down_weight, router_weights, selected_experts)
    with pytest.raises(ValueError, match="up projection weight of shape"):
        scattermoe(x, up_weight[:, :63], down_weight, router_weights, selected_experts)
    with pytest.raises(ValueError, match="down projection weight of shape"):
        scattermoe(x, up_weight, down_weight[:, :32], router_weights, selected_experts)
    with pytest.raises(ValueError, match="down projection weight of shape"):
        scattermoe(x, up_weight[:, :32], down_weight, router_weights, selected_experts)
    with pytest.raises(ValueError, match="multiples of 8"):
        scattermoe(x[:, :60], up_weight[:, :, :60], down_weight[:, :60], router_weights, selected_experts)
    with pytest.raises(ValueError, match="every token needs an expert"):
        scattermoe(x, up_weight, down_weight, router_weights[:, :0], selected_experts[:, :0])
    with pytest.raises(ValueError, match="nonzero hidden and intermediate sizes"):
        scattermoe(x, up_weight[:0], down_weight[:0], router_weights, selected_experts)
    with pytest.raises(ValueError, match="nonzero hidden and intermediate sizes"):
        scattermoe(x[:, :0], up_weight[:, :, :0], down_weight[:, :0], router_weights, selected_experts)
    with pytest.raises(ValueError, match="nonzero hidden and intermediate sizes"):
        scattermoe(x, up_weight[:, :0], down_weight[:, :, :0], router_weights, selected_experts)
    T = 2**28
    with pytest.raises(ValueError, match="int32"):
        scattermoe(
            x[:1].expand(T, -1),
            up_weight,
            down_weight,
            router_weights[:1, :1].expand(T, 8),
            selected_experts[:1, :1].expand(T, 8),
        )
    with pytest.raises(ValueError, match="tokens \\(T, D\\)"):
        scattermoe(x[None], up_weight, down_weight, router_weights, selected_experts)
    with pytest.raises(ValueError, match="shape \\(T, K\\)"):
        scattermoe(x, up_weight, down_weight, router_weights[..., None], selected_experts[..., None])
    with pytest.raises(ValueError, match="shape \\(T, K\\)"):
        scattermoe(x, up_weight, down_weight, router_weights[:8], selected_experts[:8])
    with pytest.raises(ValueError, match="int32 or int64 expert ids"):
        scattermoe(x, up_weight, down_weight, router_weights, selected_experts.float())
    with pytest.raises(ValueError, match="floating point router weights"):
        scattermoe(x, up_weight, down_weight, router_weights.long(), selected_experts)
    with pytest.raises(ValueError, match="one GPU"):
        scattermoe(x, up_weight, down_weight, router_weights.cpu(), selected_experts)


_BF16_UNIT_ROUNDOFF = 2.0**-8


@_needs_gpu
@pytest.mark.parametrize("poison", ["x_nan", "grad_output_inf"])
def test_scattermoe_keeps_non_finite_values_in_their_expert(poison: str) -> None:
    """a non-finite value of one expert doesn't reach another expert's gradient"""

    T, D, F, E = 3300, 264, 40, 3
    x, up_weight, down_weight, _, _, grad_output = _inputs(T, D, F, E, 1)
    selected_experts = torch.zeros(T, 1, dtype=torch.long, device="cuda")
    selected_experts[T // 2 :] = 1
    if poison == "x_nan":
        x[T // 2, 3] = float("nan")
    else:
        grad_output[T // 2, 3] = float("inf")

    inputs = (x, up_weight, down_weight, torch.rand(T, 1, device="cuda"), selected_experts, grad_output)
    results = _run(_scattermoe, inputs, torch.bfloat16)
    expected = _run(_experts_loop, inputs, torch.bfloat16)

    for name, actual, reference in zip(_NAMES, results, expected):
        assert torch.equal((~actual.isfinite()).flatten(1).any(1), (~reference.isfinite()).flatten(1).any(1)), name


def _rounding_scale(
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    x: torch.Tensor,
    selected_experts: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """sqrt(sum_i (dy_ti y_i)^2 + sum_j (g_j a_j)^2) and sum_j |g_j a_j| of every slot, in fp64"""

    up_weight, down_weight, x, dy = (t.double() for t in (up_weight, down_weight, x, grad_output))
    T, K = selected_experts.shape
    y_scale, g_scale, g_abs = (torch.zeros(T, K, device="cuda", dtype=torch.float64) for _ in range(3))
    for e in range(up_weight.size(0)):
        t, k = torch.where(selected_experts == e)
        h = x[t] @ up_weight[e].T
        a = silu(h[:, 0::2]) * h[:, 1::2]
        g = dy[t] @ down_weight[e]
        y_scale[t, k] = (dy[t] * (a @ down_weight[e].T)).square().sum(-1)
        g_scale[t, k] = (g * a).square().sum(-1)
        g_abs[t, k] = (g * a).abs().sum(-1)

    return (y_scale + g_scale).sqrt(), g_abs


def _check_outputs_and_weight_gradients(
    actual: dict[str, torch.Tensor],
    eager: dict[str, torch.Tensor],
    oracle: dict[str, torch.Tensor],
    names: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("output", (-1,)),
        ("x", (-1,)),
        ("up_weight", (1, 2)),
        ("down_weight", (1, 2)),
    ),
) -> None:
    for name, dims in names:
        expected = oracle[name]
        floor = expected.to(actual[name].dtype).double() - expected
        error = lambda t: (t.double() - expected).abs()
        assert error(actual[name]).max() <= 2 * error(eager[name]).max() + floor.abs().max(), name

        actual_norm = (actual[name].double() - expected).norm(dim=dims)
        eager_norm = (eager[name].double() - expected).norm(dim=dims)
        bad = actual_norm > 2 * eager_norm + floor.norm(dim=dims)
        assert not bad.any(), f"{name}: {bad.sum().item()} of {bad.numel()} tokens or experts out of tolerance"


@_needs_gpu
@requires_graph_capture
def test_moe_with_scattermoe_replays_in_a_graph() -> None:
    torch.manual_seed(0)
    moe = _moe().to(device="cuda", dtype=torch.bfloat16)
    inputs = [torch.randn(4, 96, _HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) for _ in range(3)]

    def step(x: torch.Tensor) -> torch.Tensor:
        reset_extra_metrics()
        y = moe(x)
        (y.square().sum() + get_extra_metrics().aggregate_loss()).backward()
        return y.detach()

    with enable_kernels([Kernel.scattermoe]):
        expected = []
        for x in inputs:
            moe.zero_grad()
            expected.append([step(x)] + [p.grad.clone() for p in moe.parameters()])
            selected_experts = moe.router(x.view(-1, _HIDDEN_SIZE)).topk(2, dim=-1).indices
            expert_frequency = get_extra_metrics()[f"{MOE_EXPERT_FREQUENCY}/0"]
            assert torch.equal(expert_frequency.long(), selected_experts.flatten().bincount(minlength=_NUM_EXPERTS))

        # warmup, capture, replays
        captured = GraphCaptureWrapper(step, [inputs[0]])
        for x, reference in zip([inputs[0]] + inputs, [expected[0]] + expected):
            moe.zero_grad(set_to_none=False)
            actual = [captured(x)] + [p.grad for p in moe.parameters()]
            assert all(torch.equal(a, b) for a, b in zip(actual, reference))

    graph_capture_teardown()


def _moe_gradients(
    moe: MoE, x: torch.Tensor, logits: torch.Tensor, grad_output: torch.Tensor, compile: bool = False
) -> dict[str, torch.Tensor]:
    """output and gradients of the MoE with `logits` as the output of its router"""

    x, logits = (t.detach().clone().requires_grad_() for t in (x, logits))
    kept = {}
    previous = moe.__dict__.get("_compute_routing_weights")
    compute_routing_weights = moe._compute_routing_weights

    def keep_router_weights(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        router_logits, router_weights, selected_experts = compute_routing_weights(x)
        router_weights.retain_grad()
        kept["router_weights"] = router_weights
        return router_logits, router_weights, selected_experts

    moe.router.forward = lambda x: logits
    if not compile:
        moe._compute_routing_weights = keep_router_weights

    moe.zero_grad()
    reset_extra_metrics()
    output = (torch.compile(moe) if compile else moe)(x)
    output.backward(grad_output)

    del moe.router.forward
    if previous is None:
        moe.__dict__.pop("_compute_routing_weights", None)
    else:
        moe._compute_routing_weights = previous

    return dict(
        output=output.detach(),
        x=x.grad,
        up_weight=moe.up_projection.weight.grad,
        down_weight=moe.down_projection.weight.grad,
        logits=logits.grad,
        **{name: t.grad for name, t in kept.items()},
    )


@_needs_gpu
@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("routing", ["normal", "skewed"])
def test_moe_router_gradients_match_fp64_oracle(routing: str, compile: bool) -> None:
    """the MoE's own router: top-k logits, softmax and bf16 router weights"""

    T, D, F, E, K = 2048, 1024, 512, 64, 8
    torch.manual_seed(0)
    moe = _moe(sizes=(D, F, E, K), std=0.02).to(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(T, D, device="cuda", generator=generator).bfloat16()
    logits = torch.randn(T, E, device="cuda", generator=generator)
    if routing == "skewed":
        logits += 3 * torch.randn(E, device="cuda", generator=generator)
        logits[:, :2] += 4
    logits = logits.bfloat16()
    grad_output = torch.randn(T, D, device="cuda", generator=generator).bfloat16()

    with enable_kernels([Kernel.scattermoe]):
        actual = _moe_gradients(moe, x, logits, grad_output, compile)
    eager = _moe_gradients(moe, x, logits, grad_output)

    selected_experts = logits.topk(K, dim=-1).indices
    oracle_moe = copy.deepcopy(moe).double()
    oracle_moe._compute_routing_weights = lambda x: (
        lambda logits: (logits, logits.gather(-1, selected_experts).softmax(-1), selected_experts)
    )(oracle_moe.router(x))
    oracle = _moe_gradients(oracle_moe, x.double(), logits.double(), grad_output.double())

    _check_outputs_and_weight_gradients(actual, eager, oracle)

    rounding_scale, _ = _rounding_scale(
        moe.up_projection.weight, moe.down_projection.weight, x, selected_experts, grad_output
    )
    ds = oracle["router_weights"]
    error = lambda r: (r["router_weights"].double() - ds).abs()
    tolerance = 2 * error(eager) + 4 * _BF16_UNIT_ROUNDOFF * rounding_scale + _BF16_UNIT_ROUNDOFF * ds.abs()
    if not compile:
        bad = error(actual) > tolerance
        assert not bad.any(), f"router weights: {bad.sum().item()} of {bad.numel()} gradients out of tolerance"

    # dL/dlogit_e = w_e (dL/ds_e - sum_k w_k dL/ds_k), 0 for the unselected experts
    w = logits.double().gather(-1, selected_experts).softmax(-1)
    selected = torch.zeros(T, E, device="cuda", dtype=torch.bool).scatter(-1, selected_experts, True)
    assert torch.all(actual["logits"][~selected] == 0)

    dlogits = oracle["logits"].gather(-1, selected_experts)
    logits_tolerance = w * (tolerance + (w * tolerance).sum(-1, keepdim=True))
    floor = _BF16_UNIT_ROUNDOFF * dlogits.abs() + 4 * 2.0**-24 * (dlogits.abs() + w * (w * ds.abs()).sum(-1, True))
    bad = (actual["logits"].gather(-1, selected_experts).double() - dlogits).abs() > logits_tolerance + floor
    assert not bad.any(), f"router logits: {bad.sum().item()} of {bad.numel()} gradients out of tolerance"


@_needs_gpu
def test_scattermoe_router_weight_gradient_of_cancelling_units() -> None:
    """dL/ds = <dL/da / s, a> cancels between hidden units, which a bf16 dL/da would lose"""

    T, D, F, E, K = 2, 256, 128, 2, 2
    up_weight = torch.zeros(E, 2 * F, D, device="cuda", dtype=torch.bfloat16)
    up_weight[:, :, 0] = 1
    down_weight = torch.zeros(E, D, F, device="cuda", dtype=torch.bfloat16)
    down_weight[0, 0, ::2] = 1
    down_weight[1, 0, :] = 0.5
    down_weight[1, 1, ::2] = 1
    down_weight[1, 1, 1::2] = -1
    x = torch.ones(T, D, device="cuda", dtype=torch.bfloat16)
    grad_output = torch.zeros_like(x)
    grad_output[:, 0] = 1 / 256
    grad_output[:, 1] = 1
    router_weights = torch.full((T, K), 0.5, device="cuda", requires_grad=True)
    selected_experts = torch.arange(E, device="cuda").expand(T, E).contiguous()

    _scattermoe(x, up_weight, down_weight, router_weights, selected_experts).backward(grad_output)
    ds = router_weights.grad.double()
    inputs = (x, up_weight, down_weight, router_weights, selected_experts, grad_output)
    expected = _run(_experts_loop, inputs, torch.float64)[4]
    _, g_abs = _rounding_scale(up_weight, down_weight, x, selected_experts, grad_output)
    assert ((ds - expected).abs() <= 8 * 2.0**-24 * g_abs).all(), (ds, expected)


@_needs_gpu
@pytest.mark.parametrize("normalized_topk", [True, False])
def test_compiled_moe_with_scattermoe_matches_fp64_oracle(normalized_topk: bool) -> None:
    """the whole MoE in one compiled graph, the gradient of the router projection included"""

    T, D, F, E, K = 1024, 512, 256, 32, 4
    torch.manual_seed(0)
    moe = _moe(normalized_topk=normalized_topk, sizes=(D, F, E, K), std=0.02).to(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(T, D, device="cuda", generator=generator).bfloat16()
    grad_output = torch.randn(T, D, device="cuda", generator=generator).bfloat16()

    def run(module: torch.nn.Module, parameters: MoE, x: torch.Tensor) -> list[torch.Tensor]:
        parameters.zero_grad()
        x = x.detach().clone().requires_grad_()
        reset_extra_metrics()
        output = module(x)
        output.backward(grad_output.to(x.dtype))
        return [output.detach(), x.grad] + [p.grad.clone() for p in parameters.parameters()]

    with enable_kernels([Kernel.scattermoe]):
        actual = run(torch.compile(moe, fullgraph=True), moe, x)
    eager = run(moe, moe, x)

    with torch.no_grad():
        selected_experts = moe.router(x).topk(K, dim=-1).indices
    oracle_moe = copy.deepcopy(moe).double()
    oracle_moe._get_topk = lambda t: (t.gather(-1, selected_experts), selected_experts)
    oracle = run(oracle_moe, oracle_moe, x.double())

    names = ["output", "x"] + [name for name, _ in moe.named_parameters()]
    for name, a, e, o in zip(names, actual, eager, oracle, strict=True):
        error, eager_error = _relative_error(a, o).item(), _relative_error(e, o).item()
        assert error <= 2 * eager_error, f"{name}: relative error {error:.3e}, eager {eager_error:.3e}"
