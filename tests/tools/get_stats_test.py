import os

import pytest
import torch
import yaml

from tests.helpers import get_toy_transformer_config
from tools.get_stats import (
    get_model_config,
    get_moe_shapes,
    get_num_parameters_per_component,
    get_training_stats,
    main,
)
from trainstation.optimization.optimizer import Muon
from trainstation.utils import load_yaml


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CONFIG = os.path.join(_REPO_ROOT, "configs", "scaling", "hyperparams", "30b-3b.yml")


def _toy_moe_config() -> dict:
    config = get_toy_transformer_config(vocab_size=64, hidden_size=16, num_layers=2)
    config["blocks"] = [
        config["blocks"][0],
        {
            **config["blocks"][0],
            "mlp_block": {
                "type": "MoE",
                "router": {"in_features": 16, "out_features": 8, "bias": False},
                "up_projection": {"num_experts": 8, "in_features": 16, "out_features": 32, "bias": False},
                "down_projection": {"num_experts": 8, "in_features": 16, "out_features": 16, "bias": False},
                "activation": {"type": "GLU", "activation": {"type": "SiLU"}},
                "num_experts_per_tok": 2,
                "load_balancer": {"type": "SwitchLossLoadBalancer"},
            },
        },
    ]
    return {"model_args": {"pretrained_config": config}}


def test_num_parameters_of_the_30b_3b_config_matches_the_model() -> None:
    model_config = get_model_config(load_yaml(_CONFIG))

    with torch.device("meta"):
        model = model_config()

    total = get_num_parameters_per_component(model_config, active=False)
    assert sum(total.values()) == sum(param.numel() for param in model.parameters())


def test_active_parameters_count_only_the_experts_a_token_goes_through() -> None:
    model_config = get_model_config(_toy_moe_config())
    total = get_num_parameters_per_component(model_config, active=False)
    active = get_num_parameters_per_component(model_config, active=True)

    # 2 of the 8 experts of the MoE, the router and the dense MLP are always active
    experts = 8 * (16 * 32 + 16 * 16)
    assert total["mlp_blocks"] - active["mlp_blocks"] == experts - experts * 2 // 8
    for name in ["embedding", "position_embedding", "lm_head", "norms", "sequence_mixers"]:
        assert total[name] == active[name], name

    with torch.device("meta"):
        model = model_config()
    assert sum(total.values()) == sum(param.numel() for param in model.parameters())


def test_moe_shapes() -> None:
    # (num_experts_per_tok, num_experts, hidden_size, intermediate_width): number of MoE blocks
    assert get_moe_shapes(get_model_config(load_yaml(_CONFIG))) == {(8, 128, 2048, 768): 45}
    # the GLU halves the up projection's 32 outputs
    assert get_moe_shapes(get_model_config(_toy_moe_config())) == {(2, 8, 16, 16): 1}

    dense_config = get_toy_transformer_config(vocab_size=64)
    assert get_moe_shapes(get_model_config({"model_args": {"pretrained_config": dense_config}})) == {}


def test_main_prints_sparsity_and_granularity(capsys: pytest.CaptureFixture) -> None:
    main(["--config", _CONFIG])

    (moe_line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("│ 45 ")]
    assert moe_line.replace("│", "").split() == ["45", "8/128", "2048/768"]


def test_main_without_moe_prints_no_moe_table(tmp_path, capsys: pytest.CaptureFixture) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump({"model_args": {"pretrained_config": get_toy_transformer_config(64)}}))

    main(["--config", str(config_path)])
    assert "sparsity" not in capsys.readouterr().out


def test_only_transformers_are_supported() -> None:
    config = _toy_moe_config()
    config["model_args"]["pretrained_config"]["model_type"] = "mamba"
    with pytest.raises(AssertionError, match="only model_type = transformer"):
        get_model_config(config)


def test_main_prints_the_table(tmp_path, capsys: pytest.CaptureFixture) -> None:
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(_toy_moe_config()))

    main(["--config", str(config_path)])

    output = capsys.readouterr().out
    (total_line,) = [line for line in output.splitlines() if line.startswith("│ total")]

    model_config = get_model_config(_toy_moe_config())
    assert total_line.split() == [
        "│",
        "total",
        "│",
        f"{model_config.get_num_parameters(active=False):,}",
        "│",
        f"{model_config.get_num_parameters(active=True):,}",
        "│",
    ]
    assert "the LM head is tied to the embedding" in output


def _toy_training_config(optimizer_args: list[dict]) -> dict:
    config = _toy_moe_config()
    config["dataset"] = {"train_data_path": ["data"], "sequence_length": 8}
    config["training_parameters"] = {
        "num_training_steps": 100,
        "global_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "eval_during_training": False,
    }
    config["optimizer_args"] = optimizer_args
    return config


def test_training_stats_with_adam() -> None:
    config = _toy_training_config([{"name": "adam", "patterns": ["*"], "config": {"type": "Adam", "lr": 1e-3}}])
    model_config = get_model_config(config)

    assert get_training_stats(config, model_config) == {
        "num_training_steps": 100,
        "tokens_per_step": 4 * 8,
        # the backward counted as twice the forward
        "model_flops_per_step": round(3 * model_config.get_num_flops(8, backward=False) * 4),
        # Adam has no FLOPs
        "optimizer_flops_per_step": 0,
    }


def test_training_stats_count_the_flops_of_muon() -> None:
    muon = {"type": "Muon", "lr": 0.02, "coefficient_type": "quintic"}
    config = _toy_training_config(
        [
            # the experts and the other matrices of the blocks, Adam for the rest
            {
                "name": "experts",
                "module_matches": [{"class_name": "Experts", "parameter_names": ["weight"]}],
                "config": {**muon, "batched_tensors": True},
            },
            {"name": "muon", "patterns": ["blocks.*_projection.weight", "blocks.*.router.weight"], "config": muon},
            {"name": "adam", "patterns": ["*"], "config": {"type": "Adam", "lr": 1e-3}},
        ]
    )
    model_config = get_model_config(config)

    with torch.device("meta"):
        model = model_config()

    params = dict(model.named_parameters())
    experts = [param.shape for param in params.values() if param.ndim == 3]
    matrices = [param.shape for name, param in params.items() if name.startswith("blocks.") and param.ndim == 2]
    expected = Muon.Config(**muon, batched_tensors=True).get_num_flops(experts) + Muon.Config(**muon).get_num_flops(
        matrices
    )

    stats = get_training_stats(config, model_config)
    assert stats["optimizer_flops_per_step"] == expected > 0


def test_training_stats_need_the_training_parameters() -> None:
    config = _toy_moe_config()
    assert get_training_stats(config, get_model_config(config)) is None


def test_training_stats_without_a_global_batch_size() -> None:
    config = _toy_training_config([{"name": "adam", "patterns": ["*"], "config": {"type": "Adam", "lr": 1e-3}}])
    config["training_parameters"] = {
        "num_training_steps": 100,
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 3,
        "eval_during_training": False,
    }

    with pytest.raises(AssertionError, match="pass --data-parallel-size"):
        get_training_stats(config, get_model_config(config))

    # 2 * 3 * 4 sequences of 8 tokens
    assert (
        get_training_stats(config, get_model_config(config), data_parallel_size=4)["tokens_per_step"] == 2 * 3 * 4 * 8
    )


def test_main_prints_the_training_stats(capsys: pytest.CaptureFixture) -> None:
    main(["--config", _CONFIG])

    output = capsys.readouterr().out
    (steps_line,) = [line for line in output.splitlines() if line.startswith("│ training steps")]
    (tokens_line,) = [line for line in output.splitlines() if line.startswith("│ tokens")]
    # 15,000 steps of 384 sequences of 4,096 tokens
    assert steps_line.replace("│", "").split() == ["training", "steps", "15,000"]
    assert tokens_line.replace("│", "").split() == ["tokens", f"{384 * 4096:,}", f"{384 * 4096 * 15000:,}"]
    assert "│ model FLOPs" in output and "│ optimizer FLOPs" in output
