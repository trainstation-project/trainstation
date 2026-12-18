import torch.nn as nn

from trainstation.config_utils import Buildable


class BaseModule(nn.Module, Buildable):
    """base of every module of trainstation, a module configured by a nested `Config(BuildableArgs)` is built by
    calling its config (`Component.Config(...)()`), a module subclassing a torch module lists the torch module
    first (`class GELU(nn.GELU, BaseModule)`)"""

    def get_num_parameters(self, active: bool) -> int:
        """number of parameters, or with `active` the parameters a token goes through: every parameter, unless a
        module counts its own (a MoE's token goes through only some of the experts)"""

        if not active:
            return sum(parameter.numel() for parameter in self.parameters())

        return _get_num_active_parameters(self)


def _get_num_active_parameters(module: nn.Module) -> int:
    num_parameters = sum(parameter.numel() for parameter in module.parameters(recurse=False))

    for child in module.children():
        if isinstance(child, BaseModule):
            num_parameters += child.get_num_parameters(active=True)
        else:
            # a torch module (like nn.ModuleList) has every parameter of its own, and of its children by their count
            num_parameters += _get_num_active_parameters(child)

    return num_parameters
