"""
number of parameters of the model of a training config, counted from the config without building the model:
    python -m tools.num_parameters --config configs/scaling/hyperparams/115m-552m.yml

the active parameters are the ones a token goes through (a MoE's token goes through only some of its experts)
"""

from argparse import ArgumentParser

from trainstation.modeling_utils import Transformer
from trainstation.utils import load_yaml


def get_model_config(config: dict) -> Transformer.Config:
    """the model config of a training config (its `model_args.pretrained_config`)"""

    pretrained_config = dict(config["model_args"]["pretrained_config"])
    model_type = pretrained_config.pop("model_type", None)
    assert model_type == "transformer", f"only model_type = transformer is supported at the moment, got ({model_type})"

    return Transformer.Config(**pretrained_config)


def get_num_parameters_per_component(model_config: Transformer.Config, active: bool) -> dict[str, int]:
    """the parameters of the embeddings, the LM head, the norms, the sequence mixers and the MLP blocks"""

    components = {
        "embedding": [model_config.embedding],
        "position_embedding": [model_config.position_embedding],
        "lm_head": [model_config.lm_head],
        "norms": [model_config.norm],
    }
    components["sequence_mixers"] = [block.sequence_mixer for block in model_config.blocks]
    components["mlp_blocks"] = [block.mlp_block for block in model_config.blocks]
    for block in model_config.blocks:
        components["norms"] += [block.sequence_mixer_norm, block.mlp_block_norm]

    num_parameters = {
        name: sum(config.get_num_parameters(active=active) for config in configs if config is not None)
        for name, configs in components.items()
    }

    # a component missing from the breakdown (a new field of the configs) would show up here
    assert sum(num_parameters.values()) == model_config.get_num_parameters(active=active)

    return num_parameters


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description="number of parameters of the model of a training config")
    parser.add_argument("--config", required=True, help="training config")
    args = parser.parse_args(argv)

    model_config = get_model_config(load_yaml(args.config))

    total = get_num_parameters_per_component(model_config, active=False)
    active = get_num_parameters_per_component(model_config, active=True)

    print(f"{'':<20} {'parameters':>15} {'active':>15}")
    for name in total:
        print(f"{name:<20} {total[name]:>15,} {active[name]:>15,}")
    print(f"{'total':<20} {sum(total.values()):>15,} {sum(active.values()):>15,}")

    if model_config.lm_head is None:
        print("the LM head is tied to the embedding")


if __name__ == "__main__":
    main()
