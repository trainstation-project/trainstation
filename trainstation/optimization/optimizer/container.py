from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView
from typing import TYPE_CHECKING

from torch.distributed.checkpoint.stateful import Stateful

from trainstation.containers import ModelContainer
from trainstation.optimization.optimizer.base import Optimizer
from trainstation.optimization.params_group import get_param_groups_list
from trainstation.optimization.state_dict import (
    get_flat_optimizer_state_dict,
    init_optimizer_state,
    load_flat_optimizer_state_dict,
)


if TYPE_CHECKING:
    from trainstation.arguments import OptimizerArgs


class OptimizerContainer(Stateful):
    """the optimizers of the models keyed by name (in insertion order), steps, zeroes the gradients of and saves every
    optimizer"""

    def __init__(self, optimizers: dict[str, Optimizer]) -> OptimizerContainer:
        self.optimizers = optimizers

    def __iter__(self) -> Iterator[Optimizer]:
        yield from self.optimizers.values()

    def __getitem__(self, name: str) -> Optimizer:
        return self.optimizers[name]

    def __len__(self) -> int:
        return len(self.optimizers)

    def keys(self) -> KeysView[str]:
        return self.optimizers.keys()

    def items(self) -> ItemsView[str, Optimizer]:
        return self.optimizers.items()

    def step(self) -> None:
        for optimizer in self:
            optimizer.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self:
            optimizer.zero_grad(set_to_none=set_to_none)

    def reset_parameters(self) -> None:
        for optimizer in self:
            optimizer.reset_parameters()

    def state_dict(self) -> dict:
        """the flat state dicts of the optimizers merged, keyed by the parameter names (every parameter is in a single
        optimizer)"""

        state_dict = {}
        for optimizer in self:
            init_optimizer_state(optimizer)
            state_dict.update(get_flat_optimizer_state_dict(optimizer))

        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        for optimizer in self:
            init_optimizer_state(optimizer)
            load_flat_optimizer_state_dict(optimizer, state_dict)

    def __str__(self) -> str:
        lines = []
        for name, optimizer in self.items():
            param_names = [param_name for group in optimizer.param_groups for param_name in group["param_names"]]
            lines.append(f"{name} ({type(optimizer).__name__}, {len(param_names)} params):")
            lines.extend(f"    {param_name}" for param_name in param_names)

        return "\n".join(lines)

    __repr__ = __str__


def get_optimizer_container(
    optimizer_args_list: list[OptimizerArgs], model_container: ModelContainer
) -> OptimizerContainer:
    """setup list of optimizers for the model

    Args:
        optimizer_args_list (list[OptimizerArgs]): optimizers to use, they claim parameters (in list order) through
            their param_groups
        model_container (ModelContainer): model container

    Returns:
        OptimizerContainer: optimizer container with the optimizers of every model (in model order, keyed by
            "{model index}.{optimizer index}"), optimizers that didn't claim any parameter of a model are skipped for
            that model
    """

    # the `type` key picks the optimizer (like the normalizations of the model)
    configs = [Optimizer.Config.model_validate(optimizer_args.config) for optimizer_args in optimizer_args_list]

    optimizers = {}
    for model_index, params_groups_list in enumerate(get_param_groups_list(model_container, optimizer_args_list)):
        for optimizer_index, (config, params_groups) in enumerate(zip(configs, params_groups_list)):
            if len(params_groups) == 0:
                continue

            optimizers[f"{model_index}.{optimizer_index}"] = config(
                params=params_groups.to_torch_compatible_params_groups()
            )

    return OptimizerContainer(optimizers)
