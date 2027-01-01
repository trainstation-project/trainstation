import pytest
import torch
from pydantic import ValidationError
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from tests.helpers import needs_nvidia_gpu, single_rank_data_parallel_mesh
from trainstation.generation_cache import GenerationCache
from trainstation.kernels import Kernel, enable_kernels
from trainstation.modeling_utils import (
    M2RNN,
    AttentionMaskInfo,
    DepthwiseCausalConvolution,
    Linear,
    NormalInit,
    RMSNorm,
    SoftplusDecayGate,
    m2rnn,
)
from trainstation.modeling_utils.activations import tanh


_HIDDEN_SIZE = 16
_K_HEAD_DIM = 8
_V_HEAD_DIM = 8
_NUM_Q_HEADS = 4
_NUM_K_HEADS = 2
_NUM_V_HEADS = 2
_NUM_F_HEADS = 4
_NUM_G_HEADS = 2
_NUM_WEIGHT_HEADS = 4
_NUM_HEADS = 4


def _m2rnn_config(layer_idx: int | None = 0, kernel_size: int | None = 4, **kwargs) -> M2RNN.Config:
    convolution_size = (_NUM_Q_HEADS + _NUM_K_HEADS) * _K_HEAD_DIM + _NUM_V_HEADS * _V_HEAD_DIM
    input_size = convolution_size + _NUM_F_HEADS + _NUM_G_HEADS * _V_HEAD_DIM

    return M2RNN.Config(
        **{
            "input_projection": Linear.Config(
                in_features=_HIDDEN_SIZE,
                out_features=input_size,
                bias=False,
                weight_initializer=NormalInit.Config(std=0.3),
            ),
            "output_projection": Linear.Config(
                in_features=_NUM_HEADS * _V_HEAD_DIM, out_features=_HIDDEN_SIZE, bias=False
            ),
            "decay_gate": SoftplusDecayGate.Config(output_size=_NUM_F_HEADS),
            "convolution": (
                None
                if kernel_size is None
                else DepthwiseCausalConvolution.Config(
                    hidden_size=convolution_size, kernel_size=kernel_size, activation={"type": "SiLU"}
                )
            ),
            "norm": RMSNorm.Config(normalized_shape=_NUM_HEADS * _V_HEAD_DIM),
            "k_head_dim": _K_HEAD_DIM,
            "v_head_dim": _V_HEAD_DIM,
            "num_q_heads": _NUM_Q_HEADS,
            "num_k_heads": _NUM_K_HEADS,
            "num_v_heads": _NUM_V_HEADS,
            "num_f_heads": _NUM_F_HEADS,
            "num_g_heads": _NUM_G_HEADS,
            "num_weight_heads": _NUM_WEIGHT_HEADS,
            **kwargs,
        }
    ).with_inferred(layer_idx=layer_idx)


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    W: torch.Tensor,
    xf: torch.Tensor,
    h0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """the recurrence computed head by head"""

    B, S = q.size()[:2]
    K, V = q.size(-1), v.size(-1)
    N = max(q.size(-2), k.size(-2), v.size(-2), W.size(0), xf.size(-1))

    h = torch.zeros(B, N, K, V, dtype=q.dtype) if h0 is None else h0.clone()
    outputs = []

    for s in range(S):
        states = []
        for n in range(N):
            q_n = q[:, s, n // (N // q.size(-2))]
            k_n = k[:, s, n // (N // k.size(-2))]
            v_n = v[:, s, n // (N // v.size(-2))]
            W_n = W[n // (N // W.size(0))]
            f_n = xf[:, s, n // (N // xf.size(-1))][:, None, None]

            z = tanh(h[:, n] @ W_n + k_n[..., None] * v_n[:, None, :])
            states.append(f_n * h[:, n] + (1 - f_n) * z)

        h = torch.stack(states, dim=1)

        q_s = q[:, s].repeat_interleave(N // q.size(-2), dim=-2)
        outputs.append((q_s[..., None, :] @ h).squeeze(-2))

    return torch.stack(outputs, dim=1), h


def _get_op_tensors(
    batch_size: int = 2, sequence_length: int = 6, requires_grad: bool = False
) -> tuple[torch.Tensor, ...]:
    kwargs = dict(dtype=torch.float64, requires_grad=requires_grad)

    q = torch.randn(batch_size, sequence_length, _NUM_Q_HEADS, _K_HEAD_DIM, **kwargs)
    k = torch.randn(batch_size, sequence_length, _NUM_K_HEADS, _K_HEAD_DIM, **kwargs)
    v = torch.randn(batch_size, sequence_length, _NUM_V_HEADS, _V_HEAD_DIM, **kwargs)
    W = torch.randn(_NUM_WEIGHT_HEADS, _V_HEAD_DIM, _V_HEAD_DIM, **kwargs)
    xf = torch.rand(batch_size, sequence_length, _NUM_F_HEADS, **kwargs)

    return q, k, v, W, xf


@pytest.mark.parametrize("has_input_state", [False, True])
def test_op_matches_reference(has_input_state: bool) -> None:
    torch.manual_seed(0)
    q, k, v, W, xf = _get_op_tensors()
    h0 = torch.randn(2, _NUM_HEADS, _K_HEAD_DIM, _V_HEAD_DIM, dtype=torch.float64) if has_input_state else None

    y, h = m2rnn(query=q, key=k, value=v, weight=W, forget_input=xf, input_state=h0)
    y_reference, h_reference = _reference(q, k, v, W, xf, h0)

    assert torch.allclose(y, y_reference)
    assert torch.allclose(h, h_reference)


def test_op_state_continues_a_chunked_sequence() -> None:
    """running the sequence in two chunks, the second starting from the first's state, is the whole sequence"""

    torch.manual_seed(0)
    q, k, v, W, xf = _get_op_tensors(sequence_length=10)
    split = 4

    y, h = m2rnn(query=q, key=k, value=v, weight=W, forget_input=xf)

    y_first, h_first = m2rnn(
        query=q[:, :split], key=k[:, :split], value=v[:, :split], weight=W, forget_input=xf[:, :split]
    )
    y_second, h_second = m2rnn(
        query=q[:, split:],
        key=k[:, split:],
        value=v[:, split:],
        weight=W,
        forget_input=xf[:, split:],
        input_state=h_first,
    )

    assert torch.allclose(torch.cat([y_first, y_second], dim=1), y)
    assert torch.allclose(h_second, h)


def test_op_checks_the_head_counts() -> None:
    torch.manual_seed(0)
    q, k, v, W, xf = _get_op_tensors()

    with pytest.raises(AssertionError, match="should divide the"):
        m2rnn(query=q, key=k, value=v, weight=W, forget_input=xf[..., :3])


def test_op_gradient_clipping_clips_the_state_gradient() -> None:
    torch.manual_seed(0)
    q, k, v, W, xf = _get_op_tensors(requires_grad=True)

    y, _ = m2rnn(query=q, key=k, value=v, weight=W, forget_input=xf, gradient_clipping=1e-8)
    y.sum().backward()

    # the gradient of every step's state is clipped to +- 1e-8, so what reaches the keys is tiny
    assert k.grad.abs().max() < 1e-6
    assert all(torch.isfinite(t.grad).all() for t in [q, k, v, W, xf])


@pytest.mark.parametrize("kernel_size", [None, 4])
def test_m2rnn_forward_backward(kernel_size: int | None) -> None:
    torch.manual_seed(0)
    module = _m2rnn_config(kernel_size=kernel_size)().double()
    x = torch.randn(2, 7, _HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)

    y = module(x)
    y.sum().backward()

    assert y.size() == x.size()
    assert all(torch.isfinite(p.grad).all() for p in [x, *module.parameters()])


def test_m2rnn_is_causal() -> None:
    torch.manual_seed(0)
    module = _m2rnn_config()().double()
    x = torch.randn(1, 7, _HIDDEN_SIZE, dtype=torch.float64)

    x_changed = x.clone()
    x_changed[:, 4:] += 1

    y = module(x)
    y_changed = module(x_changed)

    assert torch.allclose(y[:, :4], y_changed[:, :4])
    assert not torch.allclose(y[:, 4:], y_changed[:, 4:])


def test_m2rnn_generation_matches_full_sequence() -> None:
    torch.manual_seed(0)
    module = _m2rnn_config()().double()
    x = torch.randn(2, 6, _HIDDEN_SIZE, dtype=torch.float64)

    full = module(x)

    cache_params = GenerationCache()
    outputs = [module(x[:, s : s + 1], cache_params=cache_params) for s in range(6)]

    assert torch.allclose(torch.cat(outputs, dim=1), full)
    assert cache_params.get_seq_length() == 6


def test_m2rnn_prefill_then_decode_matches_full_sequence() -> None:
    torch.manual_seed(0)
    module = _m2rnn_config()().double()
    x = torch.randn(2, 6, _HIDDEN_SIZE, dtype=torch.float64)

    full = module(x)

    cache_params = GenerationCache()
    prefill = module(x[:, :4], cache_params=cache_params)
    decoded = [module(x[:, s : s + 1], cache_params=cache_params) for s in range(4, 6)]

    assert torch.allclose(torch.cat([prefill, *decoded], dim=1), full)


def test_m2rnn_padding_mask() -> None:
    """a left padded sequence gives the same output as the sequence without its padding: the padded positions
    leave the state untouched and the convolution doesn't see them"""

    torch.manual_seed(0)
    module = _m2rnn_config()().double()
    x = torch.randn(2, 5, _HIDDEN_SIZE, dtype=torch.float64)

    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    padded = module(x, attention_mask_info=AttentionMaskInfo(attention_mask=attention_mask))

    assert torch.allclose(padded[0, 2:], module(x[:1, 2:])[0])
    assert torch.allclose(padded[1], module(x[1:])[0])


def test_m2rnn_generation_needs_layer_idx() -> None:
    torch.manual_seed(0)
    module = _m2rnn_config(layer_idx=None)().double()
    x = torch.randn(1, 1, _HIDDEN_SIZE, dtype=torch.float64)

    with pytest.raises(AssertionError, match="layer_idx"):
        module(x, cache_params=GenerationCache())


def test_m2rnn_state_weight_starts_as_the_identity() -> None:
    module = _m2rnn_config()()
    identity = torch.eye(_V_HEAD_DIM).expand(_NUM_WEIGHT_HEADS, -1, -1)

    assert torch.equal(module.state_weight, identity)
    assert torch.equal(module.D, torch.ones(_NUM_HEADS, _V_HEAD_DIM))


@pytest.mark.parametrize("shard_dim", [0, 1, 2])
def test_m2rnn_state_weight_initialization_on_a_sharded_parameter(shard_dim: int) -> None:
    """FSDP can shard the transition weight along any of its dimensions, and a shard of the identity isn't the
    identity, so the initialization has to build it whole and slice it"""

    module = _m2rnn_config()()
    identity = torch.eye(_V_HEAD_DIM).expand(_NUM_WEIGHT_HEADS, -1, -1)

    with single_rank_data_parallel_mesh() as mesh:
        sharded = distribute_tensor(torch.empty_like(module.state_weight), mesh, [Replicate(), Shard(shard_dim)])
        module.state_weight = torch.nn.Parameter(sharded)
        module.reset_parameters()

        assert torch.equal(module.state_weight.full_tensor(), identity)


def test_m2rnn_efficient_initialization() -> None:
    config = _m2rnn_config()

    with torch.device("meta"):
        module = config()

    module = module.to_empty(device="cpu")
    for submodule in module.modules():
        if hasattr(submodule, "reset_parameters"):
            submodule.reset_parameters()

    assert all(torch.isfinite(p).all() for p in module.parameters())


@pytest.mark.parametrize("use_residual", [False, True])
def test_m2rnn_num_parameters(use_residual: bool) -> None:
    config = _m2rnn_config(use_residual=use_residual)
    module = config()

    assert config.get_num_parameters(active=True) == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("backward", [False, True])
def test_m2rnn_flops(backward: bool) -> None:
    sequence_length = 8
    config = _m2rnn_config()

    projection_flops = _HIDDEN_SIZE * config.get_input_projection_size()
    projection_flops += _NUM_HEADS * _V_HEAD_DIM * _HIDDEN_SIZE
    projection_flops *= (4 if backward else 2) * sequence_length

    K, V = _K_HEAD_DIM, _V_HEAD_DIM
    if backward:
        recurrence_flops = 2 * (2 * K * V * V) + 4 * (2 * K * V)
    else:
        recurrence_flops = 2 * K * V * V + K * V + 2 * K * V
    recurrence_flops *= sequence_length * _NUM_HEADS

    assert config.get_num_flops(sequence_length, backward=backward) == projection_flops + recurrence_flops


@pytest.mark.parametrize(
    "update,match",
    [
        ({"input_projection": {"out_features": 24}}, "input_projection should output"),
        ({"output_projection": {"in_features": 8}}, "output_projection should take every head"),
        ({"output_projection": {"out_features": 8}}, "the M2RNN should output its input size"),
        ({"num_q_heads": 3}, "should divide the"),
        ({"decay_gate": {"output_size": 2}}, "decay_gate should output the forget gate"),
        ({"convolution": {"hidden_size": 8}}, "convolution should be over the queries"),
        ({"norm": {"normalized_shape": 8}}, "norm should be of the size"),
    ],
)
def test_m2rnn_config_checks_the_sizes(update: dict, match: str) -> None:
    config = _m2rnn_config().model_dump()

    for key, value in update.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value

    with pytest.raises(ValidationError, match=match):
        M2RNN.Config(**config)


def test_m2rnn_from_yaml() -> None:
    module = M2RNN.Config(
        **{
            "input_projection": {"in_features": _HIDDEN_SIZE, "out_features": 68, "bias": False},
            "output_projection": {"in_features": 16, "out_features": _HIDDEN_SIZE, "bias": False},
            "decay_gate": {"output_size": 4},
            "convolution": {"hidden_size": 48, "kernel_size": 4},
            "norm": {"type": "RMSNorm", "normalized_shape": 16},
            "k_head_dim": 4,
            "v_head_dim": 4,
            "num_q_heads": 4,
            "num_k_heads": 4,
            "num_v_heads": 4,
            "num_f_heads": 4,
            "num_g_heads": 4,
            "num_weight_heads": 4,
        }
    )()

    assert module.num_heads == 4
    assert module.input_projection.bias is None
    assert module.convolution.kernel_size == (4,)


def test_m2rnn_config_round_trips_through_its_dump() -> None:
    config = _m2rnn_config(layer_idx=None)

    assert M2RNN.Config(**config.model_dump()) == config
    # the dump names the component, so a field typed with a base config picks it again
    assert config.model_dump()["type"] == "M2RNN"


@needs_nvidia_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_m2rnn_kernel_matches_torch(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    module = _m2rnn_config()().to(device="cuda", dtype=dtype).eval()
    x = torch.randn(2, 16, _HIDDEN_SIZE, device="cuda", dtype=dtype)

    with enable_kernels([Kernel.m2rnn]):
        kernel_output = module(x)

    torch.testing.assert_close(kernel_output, module(x), atol=1e-2, rtol=1e-2)


@needs_nvidia_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_m2rnn_kernel_backward_matches_torch(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    q, k, v, W, xf = [t.to(device="cuda", dtype=dtype) for t in _get_op_tensors(sequence_length=32)]
    kernel_tensors = [t.detach().clone().requires_grad_() for t in (q, k, v, W, xf)]
    torch_tensors = [t.detach().clone().requires_grad_() for t in (q, k, v, W, xf)]

    names = ["query", "key", "value", "weight", "forget_input"]

    with enable_kernels([Kernel.m2rnn]):
        kernel_output, _ = m2rnn(**dict(zip(names, kernel_tensors)))

    torch_output, _ = m2rnn(**dict(zip(names, torch_tensors)))

    kernel_output.sum().backward()
    torch_output.sum().backward()

    torch.testing.assert_close(kernel_output, torch_output, atol=1e-2, rtol=1e-2)
    for kernel_tensor, torch_tensor in zip(kernel_tensors, torch_tensors):
        torch.testing.assert_close(kernel_tensor.grad, torch_tensor.grad, atol=1e-2, rtol=1e-2)
