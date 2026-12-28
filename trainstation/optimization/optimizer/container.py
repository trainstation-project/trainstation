from __future__ import annotations

import fnmatch
import logging
from collections.abc import ItemsView, Iterator, KeysView
from typing import TYPE_CHECKING

import torch.nn as nn
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.fsdp import FSDPModule

from trainstation.containers import ModelContainer
from trainstation.logging_utils import log_rank_0
from trainstation.optimization.optimizer.base import Optimizer
from trainstation.optimization.optimizer.muon import Muon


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
            state_dict.update(optimizer.state_dict())

        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        for optimizer in self:
            optimizer.load_state_dict(state_dict)

    def __str__(self) -> str:
        return "\n".join(f"{name}: {optimizer}" for name, optimizer in self.items())

    __repr__ = __str__


# segments added to the parameter names by wrappers (torch compile and activation checkpointing), they aren't in the
# model's state dict
_WRAPPER_NAME_SEGMENTS = {"_orig_mod", "_checkpoint_wrapped_module"}


def _get_canonical_parameter_name(name: str) -> str:
    return ".".join(segment for segment in name.split(".") if segment not in _WRAPPER_NAME_SEGMENTS)


def _get_module_class_name(module: nn.Module) -> str:
    """the name of the class of the module, FSDP's fully_shard replaces the class of a module it shards with a
    subclass of FSDPModule and of the class (FSDPRMSNorm for RMSNorm), its own class is the first one of the MRO that
    isn't an FSDPModule"""

    return next(cls for cls in type(module).__mro__ if not issubclass(cls, FSDPModule)).__name__


def _claim_parameters(
    model: nn.Module, remaining_params: dict, optimizer_args: OptimizerArgs
) -> tuple[dict[str, nn.Parameter], dict[str, nn.Module]]:
    """claims (pops) from remaining_params the parameters of the modules matched by the module_matches of the
    optimizer (the exact class name, of the module before it's sharded by FSDP), then the ones whose name matches one of
    its patterns (fnmatch), returns the claimed parameters and the matched module of every parameter claimed by
    module_matches"""

    matched_params = {}
    matched_modules = {}

    for module_name, module in model.named_modules():
        for match in optimizer_args.module_matches:
            if _get_module_class_name(module) != match.class_name:
                continue

            for local_name, _ in module.named_parameters(recurse=True):
                full_name = f"{module_name}.{local_name}" if module_name else local_name

                if local_name in match.parameter_names and full_name in remaining_params:
                    matched_params[full_name] = remaining_params.pop(full_name)
                    matched_modules[full_name] = module

    # fall back to matching whatever module_matches didn't claim against patterns
    for name in list(remaining_params.keys()):
        if any(fnmatch.fnmatch(name, pattern) for pattern in optimizer_args.patterns):
            matched_params[name] = remaining_params.pop(name)

    return matched_params, matched_modules


def _get_config(
    optimizer_args: OptimizerArgs, matched_params: dict[str, nn.Parameter], matched_modules: dict[str, nn.Module]
) -> Optimizer.Config:
    """the config of the optimizer, with split_heads (Muon) the head_dim is the one of the modules matched by
    module_matches (like the head_dim of the attention for its query, key and value projection)"""

    config = optimizer_args.config
    if not isinstance(config, Muon.Config) or not config.split_heads or len(matched_params) == 0:
        return config

    unmatched = sorted(set(matched_params) - set(matched_modules))
    assert not unmatched, (
        f"split_heads of {optimizer_args.name} takes the head_dim of the modules matched by module_matches, "
        f"{unmatched} are matched by patterns"
    )

    head_dims = {getattr(module, "head_dim", None) for module in matched_modules.values()}
    assert None not in head_dims, f"split_heads of {optimizer_args.name} needs modules with a head_dim"
    assert len(head_dims) == 1, f"the modules of {optimizer_args.name} have different head_dims ({sorted(head_dims)})"

    (head_dim,) = head_dims
    return config.with_head_dim(head_dim)


def _get_matched_parameters(
    optimizer_args_list: list[OptimizerArgs], model_container: ModelContainer
) -> tuple[list[dict[str, nn.Parameter]], list[Optimizer.Config]]:
    """the parameters every optimizer claims (keyed by their canonical names) and its config (`_get_config`), the
    trainable parameters (requires_grad) of every model are claimed in list order"""

    names = [optimizer_args.name for optimizer_args in optimizer_args_list]
    assert len(set(names)) == len(names), f"the names of the optimizers should be unique ({names})"

    matched_params_list = [{} for _ in optimizer_args_list]
    matched_modules_list = [{} for _ in optimizer_args_list]
    seen_param_names = set()

    for model in model_container:
        remaining_params = {name: param for name, param in model.named_parameters() if param.requires_grad}

        for optimizer_args, matched_params, matched_modules in zip(
            optimizer_args_list, matched_params_list, matched_modules_list
        ):
            params, modules = _claim_parameters(model, remaining_params, optimizer_args)
            for name, param in params.items():
                # the optimizer's state dict is keyed by the parameter names (like the model's state dict)
                canonical_name = _get_canonical_parameter_name(name)
                assert (
                    canonical_name not in seen_param_names
                ), f"the parameter names should be unique across the models ({canonical_name})"

                seen_param_names.add(canonical_name)
                matched_params[canonical_name] = param
                if name in modules:
                    matched_modules[canonical_name] = modules[name]

        if remaining_params:
            raise ValueError(
                "the following parameter(s) didn't match any optimizer (add a catch-all optimizer with "
                f"patterns: ['*'], if this is intended): {sorted(remaining_params.keys())}"
            )

    configs = [
        _get_config(optimizer_args, matched_params, matched_modules)
        for optimizer_args, matched_params, matched_modules in zip(
            optimizer_args_list, matched_params_list, matched_modules_list
        )
    ]

    return matched_params_list, configs


def get_num_optimizer_flops(optimizer_args_list: list[OptimizerArgs], model_container: ModelContainer) -> int:
    """FLOPs of a step of the optimizers over every rank from the shapes of the parameters they claim, without building
    the optimizers (the models can be on the meta device)

    Args:
        optimizer_args_list (list[OptimizerArgs]): the optimizers, every one with the parameters it claims and its config
        model_container (ModelContainer): model container

    Returns:
        int: FLOPs of a step of the optimizers
    """

    matched_params_list, configs = _get_matched_parameters(optimizer_args_list, model_container)

    return sum(
        config.get_num_flops([param.shape for param in matched_params.values()])
        for config, matched_params in zip(configs, matched_params_list)
    )


def get_optimizer_container(
    optimizer_args_list: list[OptimizerArgs], model_container: ModelContainer
) -> OptimizerContainer:
    """one optimizer per OptimizerArgs, keyed by its name: the optimizers claim the trainable parameters
    (requires_grad) of every model in list order, an optimizer trains its parameters of every model (the parameter
    names are unique across the models), optimizers that claim no parameter are skipped

    Args:
        optimizer_args_list (list[OptimizerArgs]): the optimizers, every one with the parameters it claims and its config
        model_container (ModelContainer): model container

    Returns:
        OptimizerContainer: the optimizers keyed by their names (in list order)
    """

    matched_params_list, configs = _get_matched_parameters(optimizer_args_list, model_container)

    optimizers = {}
    for optimizer_args, matched_params, config in zip(optimizer_args_list, matched_params_list, configs):
        if len(matched_params) == 0:
            continue

        param_names = sorted(matched_params)
        optimizers[optimizer_args.name] = config(
            params=[matched_params[name] for name in param_names], param_names=param_names
        )

    optimizer_container = OptimizerContainer(optimizers)
    log_rank_0(logging.INFO, f"optimizers:\n{optimizer_container}")

    return optimizer_container
