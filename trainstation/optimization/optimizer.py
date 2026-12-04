from __future__ import annotations

from torch.optim.adadelta import Adadelta as TorchAdadelta
from torch.optim.adagrad import Adagrad as TorchAdagrad
from torch.optim.adam import Adam as TorchAdam
from torch.optim.adamax import Adamax as TorchAdamax
from torch.optim.adamw import AdamW as TorchAdamW
from torch.optim.asgd import ASGD as TorchASGD
from torch.optim.lbfgs import LBFGS as TorchLBFGS
from torch.optim.nadam import NAdam as TorchNAdam
from torch.optim.radam import RAdam as TorchRAdam
from torch.optim.rmsprop import RMSprop as TorchRMSprop
from torch.optim.rprop import Rprop as TorchRprop
from torch.optim.sgd import SGD as TorchSGD

from trainstation.arguments import OptimizerArgs
from trainstation.containers import ModelContainer, _SteppableContainer
from trainstation.optimization.params_group import get_param_groups_list
from trainstation.optimization.state_dict import (
    get_flat_optimizer_state_dict,
    init_optimizer_state,
    load_flat_optimizer_state_dict,
)


# https://pytorch.org/docs/stable/optim.html
_OPTIMIZER_CLASSES = {
    "TorchAdadelta": TorchAdadelta,
    "TorchAdagrad": TorchAdagrad,
    "TorchAdam": TorchAdam,
    "TorchAdamax": TorchAdamax,
    "TorchAdamW": TorchAdamW,
    "TorchASGD": TorchASGD,
    "TorchLBFGS": TorchLBFGS,
    "TorchNAdam": TorchNAdam,
    "TorchRAdam": TorchRAdam,
    "TorchRMSprop": TorchRMSprop,
    "TorchRprop": TorchRprop,
    "TorchSGD": TorchSGD,
}


class OptimizerContainer(_SteppableContainer):
    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self:
            optimizer.zero_grad(set_to_none=set_to_none)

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

    for optimizer_args in optimizer_args_list:
        if optimizer_args.class_name not in _OPTIMIZER_CLASSES:
            raise ValueError(f"invalid class_name ({optimizer_args.class_name}) for optimizer")

    optimizer_list = []
    for params_groups_list in get_param_groups_list(model_container, optimizer_args_list):
        for optimizer_args, params_groups in zip(optimizer_args_list, params_groups_list):
            if len(params_groups) == 0:
                continue

            optimizer_list.append(
                _OPTIMIZER_CLASSES[optimizer_args.class_name](
                    params_groups.to_torch_compatible_params_groups(), **optimizer_args.class_args
                )
            )

    return OptimizerContainer(optimizer_list)
