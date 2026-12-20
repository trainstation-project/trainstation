import os

import pytest
import torch
import yaml

from tests.helpers import get_toy_transformer_config
from tools.num_parameters import get_model_config, get_moe_shapes, get_num_parameters_per_component, main
from trainstation.utils import load_yaml


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CONFIG = os.path.join(_REPO_ROOT, "configs", "scaling", "hyperparams", "115m-552m.yml")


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
            },
        },
    ]
    return {"model_args": {"pretrained_config": config}}


def test_num_parameters_of_the_115m_552m_config_matches_the_model() -> None:
    model_config = get_model_config(load_yaml(_CONFIG))

    with torch.device("meta"):
        model = model_config()

    total = get_num_parameters_per_component(model_config, active=False)
    assert sum(total.values()) == sum(param.numel() for param in model.parameters()) == 552_046_848
    # the name of the config is its active and total parameters
    assert sum(get_num_parameters_per_component(model_config, active=True).values()) == 115_577_088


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
    assert get_moe_shapes(get_model_config(load_yaml(_CONFIG))) == {(8, 128, 256, 128): 37}
    # the GLU halves the up projection's 32 outputs
    assert get_moe_shapes(get_model_config(_toy_moe_config())) == {(2, 8, 16, 16): 1}

    dense_config = get_toy_transformer_config(vocab_size=64)
    assert get_moe_shapes(get_model_config({"model_args": {"pretrained_config": dense_config}})) == {}


def test_main_prints_sparsity_and_granularity(capsys: pytest.CaptureFixture) -> None:
    main(["--config", _CONFIG])

    (moe_line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("│ 37 ")]
    assert moe_line.replace("│", "").split() == ["37", "8/128", "256/128"]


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
