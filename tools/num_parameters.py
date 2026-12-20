"""
number of parameters of the model of a training config, counted from the config without building the model:
    python -m tools.num_parameters --config configs/scaling/hyperparams/115m-552m.yml

the active parameters are the ones a token goes through (a MoE's token goes through only some of its experts), for
the MoE blocks it also prints
    sparsity     num_experts_per_tok / num_experts
    granularity  hidden_size / intermediate_width (of an expert)
"""

from argparse import ArgumentParser

from trainstation.modeling_utils import MoE, Transformer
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
    parser = ArgumentParser(description="number of parameters of the model of a training config")
    parser.add_argument("--config", required=True, help="training config")
    args = parser.parse_args(argv)

    model_config = get_model_config(load_yaml(args.config))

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


if __name__ == "__main__":
    main()
