from __future__ import annotations

import fnmatch
import logging
from typing import TYPE_CHECKING

import torch.nn as nn

from trainstation.config_utils import BaseArgs
from trainstation.containers import ModelContainer, _Container
from trainstation.logging_utils import log_rank_0


if TYPE_CHECKING:
    from trainstation.arguments import ModuleParameterMatch, OptimizerArgs, ParamsGroup


_LR_MULTIPLIER_M_WIDTH_DIVIDE = "1 / m_width"
# segments added to the parameter names by wrappers (torch compile and activation checkpointing), they aren't in the
# model's state dict
_WRAPPER_NAME_SEGMENTS = {"_orig_mod", "_checkpoint_wrapped_module"}


def _get_canonical_parameter_name(name: str) -> str:
    return ".".join(segment for segment in name.split(".") if segment not in _WRAPPER_NAME_SEGMENTS)


class _ParamsGroup(BaseArgs):
    name: str
    parameter_name_map: dict
    params_group_kwargs: dict = {}

    def to_param_group(self) -> dict:
        result = {}
        result.update(self.params_group_kwargs)

        # do in a sorted order
        param_names = self.get_param_names()

        result["params"] = []
        for param_name in param_names:
            result["params"].append(self.parameter_name_map[param_name])

        # the optimizer's state dict is keyed by the parameter names (like the model's state dict)
        result["param_names"] = [_get_canonical_parameter_name(param_name) for param_name in param_names]

        return result

    def get_param_names(self) -> list[str]:
        param_names = list(self.parameter_name_map.keys())
        param_names.sort()
        return param_names

    def __len__(self) -> int:
        return len(self.parameter_name_map)

    def __str__(self) -> str:
        lines = [f"{self.name} ({len(self)} params):"]
        lines.extend(f"    {param_name}" for param_name in self.get_param_names())
        return "\n".join(lines)

    __repr__ = __str__


class ParamsGroupsContainer(_Container):
    def __init__(self, params_groups: list[_ParamsGroup]) -> ParamsGroupsContainer:
        super().__init__([group for group in params_groups if len(group) > 0])

    def to_torch_compatible_params_groups(self) -> list[dict]:
        return [group.to_param_group() for group in self]

    def get_param_names(self) -> dict[str, list[str]]:
        return {group.name: group.get_param_names() for group in self}

    def __str__(self) -> str:
        return "\n".join(str(group) for group in self)

    __repr__ = __str__


def _match_by_module_class(
    model: nn.Module, remaining_params: dict, module_matches: list[ModuleParameterMatch]
) -> dict:
    matched_params = {}

    for module_name, module in model.named_modules():
        for match in module_matches:
            if type(module).__name__ != match.class_name:
                continue

            for local_name, _ in module.named_parameters(recurse=True):
                if local_name not in match.parameter_names:
                    continue

                full_name = f"{module_name}.{local_name}" if module_name else local_name

                if full_name in remaining_params:
                    matched_params[full_name] = remaining_params.pop(full_name)

    return matched_params


def claim_parameters(
    model: nn.Module, remaining_params: dict, module_matches: list[ModuleParameterMatch], patterns: list[str]
) -> dict:
    """claims (pops) from remaining_params the parameters of the modules matched by module_matches, then the ones
    whose name matches one of patterns (fnmatch)"""

    matched_params = _match_by_module_class(model, remaining_params, module_matches) if module_matches else {}

    # fall back to matching whatever module_matches didn't claim against patterns
    for name in list(remaining_params.keys()):
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            matched_params[name] = remaining_params.pop(name)

    return matched_params


def _infer_head_dim(model: nn.Module, module_matches: list[ModuleParameterMatch]) -> int | None:
    """the head_dim of the matched modules with heads (like the attention), None if no matched module has heads"""

    class_names = {match.class_name for match in module_matches}
    head_dims = {
        module.head_dim
        for module in model.modules()
        if type(module).__name__ in class_names and hasattr(module, "head_dim")
    }

    if not head_dims:
        return None

    assert len(head_dims) == 1, f"expected a single head_dim across the matched modules, got {sorted(head_dims)}"
    return head_dims.pop()


def _get_head_split_param_names(model: nn.Module) -> set[str]:
    """names of the weights that are split in heads: the query, key and value (and gate) projection of every
    attention, the output projection is per head along its columns so it stays whole"""

    return {
        f"{name}.input_projection.weight" if name else "input_projection.weight"
        for name, module in model.named_modules()
        if hasattr(module, "head_dim") and hasattr(module, "input_projection")
    }


def _get_param_groups_with_names(
    model: nn.Module, remaining_params: dict, optimizer_config: dict, param_groups: list[ParamsGroup]
) -> ParamsGroupsContainer:
    """claims (pops) the parameters matched by param_groups from remaining_params"""

    matched_params_per_group = [
        claim_parameters(model, remaining_params, group.module_matches, group.patterns) for group in param_groups
    ]

    params_groups = []
    for group, matched_params in zip(param_groups, matched_params_per_group):
        params_group_kwargs = dict(group.params_group_kwargs)
        lr_multiplier_method = params_group_kwargs.pop("lr_multiplier_method", None)

        if lr_multiplier_method is not None:
            assert lr_multiplier_method == _LR_MULTIPLIER_M_WIDTH_DIVIDE
            assert "lr" not in params_group_kwargs

            params_group_kwargs["lr"] = optimizer_config["lr"] / model.config.m_width

        # the optimizer (like MuonW) splits the weights of the group in the heads of the matched attention, its
        # head_dim is inferred from the attention
        if params_group_kwargs.pop("split_heads", False):
            assert "head_dim" not in params_group_kwargs, "the head_dim of split_heads is inferred from the attention"

            head_dim = _infer_head_dim(model, group.module_matches)
            assert head_dim is not None, (
                f"params group ({group.name}) splits heads, its module_matches should match the attention "
                "(class_name: SoftmaxAttention)"
            )

            # every weight of the group is split in blocks of head_dim rows, only the query, key and value (and
            # gate) projections have their heads along the rows
            others = sorted(set(matched_params) - _get_head_split_param_names(model))
            assert not others, (
                f"params group ({group.name}) splits heads, only the query, key and value projections of the "
                f"attention can be split, move these to another params group: {others}"
            )

            params_group_kwargs["head_dim"] = head_dim

        params_groups.append(
            _ParamsGroup(name=group.name, parameter_name_map=matched_params, params_group_kwargs=params_group_kwargs)
        )

    return ParamsGroupsContainer(params_groups)


def get_param_groups_with_names(
    model: nn.Module, optimizer_args_list: list[OptimizerArgs]
) -> list[ParamsGroupsContainer]:
    """returns one ParamsGroupsContainer per optimizer, optimizers claim parameters in list order, only the trainable
    parameters (requires_grad) are given to the optimizers"""

    remaining_params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    result = []

    for optimizer_args in optimizer_args_list:
        params_groups = _get_param_groups_with_names(
            model, remaining_params, optimizer_args.config, optimizer_args.param_groups
        )
        log_rank_0(logging.INFO, f"params groups for {optimizer_args.config.get('type')}:\n{params_groups}")
        result.append(params_groups)

    if remaining_params:
        raise ValueError(
            "the following parameter(s) didn't match any params group's patterns (add a catch-all group, "
            f"e.g. ParamsGroup(name='normal', patterns=['*']), if this is intended): "
            f"{sorted(remaining_params.keys())}"
        )

    return result


def get_param_groups_list(
    model_container: ModelContainer, optimizer_args_list: list[OptimizerArgs]
) -> list[list[ParamsGroupsContainer]]:
    """returns, for every model, one ParamsGroupsContainer per optimizer"""

    return [get_param_groups_with_names(model, optimizer_args_list) for model in model_container]
