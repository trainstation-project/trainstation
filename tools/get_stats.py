"""
statistics of a training config, counted from the config (the model is only built on the meta device for the shapes
of its parameters):
    python -m tools.get_stats --config configs/scaling/hyperparams/30b-3b.yml

the parameters of the model, the active parameters are the ones a token goes through (a MoE's token goes through only
some of its experts), for the MoE blocks it also prints
    sparsity     num_experts_per_tok / num_experts
    granularity  hidden_size / intermediate_width (of an expert)

with the training parameters, the dataset and the optimizers in the config, it also prints the training steps and the
tokens, model FLOPs (the backward counted as twice the forward, like the MFU) and optimizer FLOPs (Muon's Newton-Schulz
iterations) of a step and of the whole training
"""

from argparse import ArgumentParser

import torch

from trainstation.arguments import OptimizerArgs, TrainingParameters
from trainstation.containers import ModelContainer
from trainstation.modeling_utils import MoE, Transformer
from trainstation.optimization.optimizer import get_num_optimizer_flops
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


def get_moe_shapes(model_config: Transformer.Config) -> dict[tuple[int, int, int, int], int]:
    """the shapes of the MoE blocks, (num_experts_per_tok, num_experts, hidden_size, intermediate_width), and the
    number of blocks with each shape, in the order of the blocks"""

    shapes = {}
    for block in model_config.blocks:
        moe = block.mlp_block
        if not isinstance(moe, MoE.Config):
            continue

        # the experts' down projection takes the intermediate (after a GLU halves the up projection's output)
        shape = (
            moe.num_experts_per_tok,
            moe.router.out_features,
            moe.router.in_features,
            moe.down_projection.in_features,
        )
        shapes[shape] = shapes.get(shape, 0) + 1

    return shapes


def get_optimizer_args_list(config: dict) -> list[OptimizerArgs]:
    """the optimizers of a training config (its `optimizer_args`, a list, a single optimizer or a path to a YAML file
    with the list, like TrainingArgs)"""

    optimizer_args = config["optimizer_args"]
    if isinstance(optimizer_args, str):
        optimizer_args = load_yaml(optimizer_args)
    if isinstance(optimizer_args, dict):
        optimizer_args = [optimizer_args]

    return [OptimizerArgs(**args) for args in optimizer_args]


def get_training_stats(
    config: dict, model_config: Transformer.Config, data_parallel_size: int | None = None
) -> dict[str, int] | None:
    """the training steps, and the tokens, model FLOPs and optimizer FLOPs of a step, None without the training
    parameters, the dataset or the optimizers in the config

    Args:
        config (dict): training config
        model_config (Transformer.Config): config of the model
        data_parallel_size (int | None): data parallel size, for the global batch size when the config doesn't have it

    Returns:
        dict[str, int] | None: num_training_steps, tokens_per_step, model_flops_per_step and optimizer_flops_per_step
    """

    if any(key not in config for key in ["training_parameters", "dataset", "optimizer_args"]):
        return None

    training_parameters = TrainingParameters(**config["training_parameters"])
    if training_parameters.global_batch_size is None:
        assert data_parallel_size is not None, "the config has no global_batch_size, pass --data-parallel-size"
        training_parameters.reset_training_parameters(data_parallel_size)

    global_batch_size = training_parameters.global_batch_size
    sequence_length = config["dataset"]["sequence_length"]

    # the shapes of the parameters the optimizers claim, without allocating them
    with torch.device("meta"):
        model = model_config()

    return {
        "num_training_steps": training_parameters.num_training_steps,
        "tokens_per_step": global_batch_size * sequence_length,
        # like the model FLOPs of `get_num_flops_per_step`
        "model_flops_per_step": round(
            3 * model_config.get_num_flops(sequence_length, backward=False) * global_batch_size
        ),
        "optimizer_flops_per_step": get_num_optimizer_flops(get_optimizer_args_list(config), ModelContainer([model])),
    }


def _get_table(header: list[str], rows: list[list[str]], footer: list[str] | None = None) -> str:
    """a text table with a border, the first column is left aligned and the numbers are right aligned"""

    all_rows = [header, *rows] + ([] if footer is None else [footer])
    widths = [max(len(row[column]) for row in all_rows) for column in range(len(header))]

    def line(left: str, middle: str, right: str) -> str:
        return left + middle.join("─" * (width + 2) for width in widths) + right

    def row(cells: list[str]) -> str:
        cells = [cells[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(cells[1:], widths[1:])]
        return "│ " + " │ ".join(cells) + " │"

    lines = [line("┌", "┬", "┐"), row(header), line("├", "┼", "┤")]
    lines += [row(cells) for cells in rows]
    if footer is not None:
        lines += [line("├", "┼", "┤"), row(footer)]
    lines.append(line("└", "┴", "┘"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description="statistics of a training config")
    parser.add_argument("--config", required=True, help="training config")
    parser.add_argument(
        "--data-parallel-size", type=int, help="data parallel size, for a config without a global_batch_size"
    )
    args = parser.parse_args(argv)

    config = load_yaml(args.config)
    model_config = get_model_config(config)

    total = get_num_parameters_per_component(model_config, active=False)
    active = get_num_parameters_per_component(model_config, active=True)

    rows = [[name, f"{total[name]:,}", f"{active[name]:,}"] for name in total]
    print(
        _get_table(
            ["component", "parameters", "active"],
            rows,
            ["total", f"{sum(total.values()):,}", f"{sum(active.values()):,}"],
        )
    )

    if model_config.lm_head is None:
        print("the LM head is tied to the embedding")

    moe_shapes = get_moe_shapes(model_config)
    if moe_shapes:
        rows = [
            [f"{num_blocks}", f"{top_k}/{num_experts}", f"{hidden_size}/{intermediate_width}"]
            for (top_k, num_experts, hidden_size, intermediate_width), num_blocks in moe_shapes.items()
        ]
        print(_get_table(["MoE blocks", "sparsity", "granularity"], rows))

    training_stats = get_training_stats(config, model_config, args.data_parallel_size)
    if training_stats is not None:
        num_steps = training_stats["num_training_steps"]
        rows = [
            ["training steps", "", f"{num_steps:,}"],
            ["tokens", f"{training_stats['tokens_per_step']:,}", f"{training_stats['tokens_per_step'] * num_steps:,}"],
        ]
        for name in ["model", "optimizer"]:
            flops = training_stats[f"{name}_flops_per_step"]
            rows.append([f"{name} FLOPs", f"{flops:.3e}", f"{flops * num_steps:.3e}"])

        print(_get_table(["training", "per step", "total"], rows))


if __name__ == "__main__":
    main()
