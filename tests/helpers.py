from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from trainstation.graph_capture import is_graph_capture_supported
from trainstation.modeling_utils import Transformer


# skips the tests without an NVIDIA GPU (no GPU or a ROCm build of torch)
needs_nvidia_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None, reason="needs an NVIDIA GPU"
)

# skips the tests without graph capture (CUDA graphs on NVIDIA GPUs, HIP graphs on AMD GPUs)
requires_graph_capture = pytest.mark.skipif(
    not is_graph_capture_supported(), reason="graph capture needs an NVIDIA or AMD GPU"
)

_DEFAULT_TOLERANCES = {
    torch.float32: dict(atol=1e-5, rtol=1e-5),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
    torch.bfloat16: dict(atol=1e-2, rtol=1e-2),
}


def skip_test_if_device_unavailable(device: torch.device) -> None:
    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("skipping test because cuda is unavailable")


def assert_equal_tensors(x: torch.Tensor, y: torch.Tensor, exact_match: bool, **kwargs) -> None:
    """compares x and y; pass exact_match=True to require bitwise equality, otherwise falls back to
    a per-dtype default tolerance that can be overridden per call with atol_<dtype>/rtol_<dtype>
    kwargs (e.g. atol_bfloat16=1e-2)."""

    if exact_match:
        assert torch.equal(x, y)
        return

    dtype_name = str(x.dtype).rsplit(".", 1)[-1]
    defaults = _DEFAULT_TOLERANCES[x.dtype]

    atol = kwargs.get(f"atol_{dtype_name}", defaults["atol"])
    rtol = kwargs.get(f"rtol_{dtype_name}", defaults["rtol"])

    torch.testing.assert_close(x, y, atol=atol, rtol=rtol)


def get_toy_transformer_config(vocab_size: int, hidden_size: int = 16, num_layers: int = 2) -> dict:
    """a small transformer config (`pretrained_config` with `model_type`), every value is plain data so it can be
    written to a YAML config"""

    norm = {"type": "RMSNorm", "normalized_shape": hidden_size}
    block = {
        "sequence_mixer_norm": norm,
        # 4 query and 2 key / value heads
        "sequence_mixer": {
            "input_projection": {"in_features": hidden_size, "out_features": 2 * hidden_size, "bias": False},
            "output_projection": {"in_features": hidden_size, "out_features": hidden_size, "bias": False},
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": hidden_size // 4,
        },
        "mlp_block_norm": norm,
        "mlp_block": {
            "type": "MLP",
            "up_projection": {"in_features": hidden_size, "out_features": 4 * hidden_size, "bias": False},
            "down_projection": {"in_features": 2 * hidden_size, "out_features": hidden_size, "bias": False},
            "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
        },
    }

    return {
        "model_type": "transformer",
        "embedding": {"num_embeddings": vocab_size, "embedding_dim": hidden_size},
        "blocks": [block] * num_layers,
        "norm": norm,
        "position_embedding": {"type": "RoPE", "max_position_embeddings": 64, "base": 10000},
    }


def get_toy_transformer(vocab_size: int, hidden_size: int = 16, num_layers: int = 2) -> Transformer:
    config = get_toy_transformer_config(vocab_size, hidden_size, num_layers)
    config.pop("model_type")

    return Transformer.Config(**config)()


@contextmanager
def single_rank_data_parallel_mesh() -> Iterator[DeviceMesh]:
    """a 1-rank gloo process group and its data parallel mesh (the `ddp` and `fsdp` axes of `ProcessGroupManager`),
    for code that needs DTensors on the data parallel mesh without launching torchrun"""

    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1, 1), mesh_dim_names=("ddp", "fsdp"))
    finally:
        dist.destroy_process_group()


def distribute_like_fsdp(tensor: torch.Tensor, mesh: DeviceMesh) -> DTensor:
    """the tensor replicated on the `ddp` axis and sharded on the `fsdp` axis (the parameters with FSDP)"""

    return distribute_tensor(tensor, mesh, [Replicate(), Shard(0)])


def get_optimizer(config, module: torch.nn.Module):
    """the optimizer of the config for the parameters of the module, named like the module's state dict"""

    named_parameters = list(module.named_parameters())
    return config(params=[param for _, param in named_parameters], param_names=[name for name, _ in named_parameters])
