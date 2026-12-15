from __future__ import annotations

from typing import TYPE_CHECKING

from trainstation.containers import ModelContainer, _SteppableContainer
from trainstation.optimization.optimizer.adam_hyperball import AdamHyperball, adam_hyperball
from trainstation.optimization.optimizer.adamw import AdamW, adamw
from trainstation.optimization.optimizer.base import Optimizer
from trainstation.optimization.optimizer.muon import Muon
from trainstation.optimization.optimizer.sgd import SGD, sgd
from trainstation.optimization.params_group import get_param_groups_list
from trainstation.optimization.state_dict import (
    get_flat_optimizer_state_dict,
    init_optimizer_state,
    load_flat_optimizer_state_dict,
)


# only annotations, the arguments import the optimization (for LRDecaySchedule)
if TYPE_CHECKING:
    from trainstation.arguments import OptimizerArgs


class OptimizerContainer(_SteppableContainer):
    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self:
            optimizer.zero_grad(set_to_none=set_to_none)

    def reset_parameters(self) -> None:
        for optimizer in self:
            optimizer.reset_parameters()

    def state_dict(self) -> dict:
        state_dict = {}
        for optimizer in self:
            init_optimizer_state(optimizer)
            state_dict.update(get_flat_optimizer_state_dict(optimizer))

        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        for optimizer in self:
            init_optimizer_state(optimizer)
            load_flat_optimizer_state_dict(optimizer, state_dict)


def get_optimizer_container(
    optimizer_args_list: list[OptimizerArgs], model_container: ModelContainer
) -> OptimizerContainer:
    """setup list of optimizers for the model

    Args:
        optimizer_args_list (list[OptimizerArgs]): optimizers to use, they claim parameters (in list order) through
            their param_groups
        model_container (ModelContainer): model container

    Returns:
        OptimizerContainer: optimizer container with the optimizers of every model (in model order), optimizers that
            didn't claim any parameter of a model are skipped for that model
    """

    # the `type` key picks the optimizer (like the normalizations of the model)
    configs = [Optimizer.Config.model_validate(optimizer_args.config) for optimizer_args in optimizer_args_list]

    optimizer_list = []
    for params_groups_list in get_param_groups_list(model_container, optimizer_args_list):
        for config, params_groups in zip(configs, params_groups_list):
            if len(params_groups) == 0:
                continue

            optimizer_list.append(config(params=params_groups.to_torch_compatible_params_groups()))

    return OptimizerContainer(optimizer_list)
