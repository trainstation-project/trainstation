"""flat optimizer state dicts keyed by the parameter names (torchtitan's), so the optimizer state can be saved and
resharded with DCP without the model"""

from typing import Any

import torch
from torch.optim import Optimizer


def init_optimizer_state(optimizer: Optimizer) -> None:
    """creates the (lazily created) state of the optimizer with a zero gradient and zero lr step, DCP needs the state
    tensors to exist to save them and to load into them, the parameters, the gradients and the existing state don't
    change (Adam's step counter and moments are reset after the step)

    Args:
        optimizer (Optimizer): optimizer
    """

    params = [param for param_group in optimizer.param_groups for param in param_group["params"]]
    params_to_initialize = [param for param in params if param.requires_grad and not optimizer.state.get(param)]
    if len(params_to_initialize) == 0:
        return

    gradients = [param.grad for param in params]
    for param in params:
        param.grad = None
    for param in params_to_initialize:
        param.grad = torch.zeros_like(param)

    # some optimizers update the parameters without gradients (like weight decay), a zero lr keeps them unchanged
    lrs = []
    for param_group in optimizer.param_groups:
        if "lr" in param_group:
            lrs.append(param_group["lr"])
            param_group["lr"] = torch.tensor(0.0) if isinstance(param_group["lr"], torch.Tensor) else 0.0

    optimizer.step(closure=None)

    # Adam's step counter advances even with a zero lr, the first real update should still be step 1
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        for param in params_to_initialize:
            state = optimizer.state[param]
            state["step"].zero_()
            state["exp_avg"].zero_()
            state["exp_avg_sq"].zero_()
            if "max_exp_avg_sq" in state:
                state["max_exp_avg_sq"].zero_()

    for param_group in optimizer.param_groups:
        if "lr" in param_group:
            param_group["lr"] = lrs.pop(0)

    for param, gradient in zip(params, gradients):
        param.grad = gradient


def get_flat_optimizer_state_dict(optimizer: Optimizer) -> dict[str, Any]:
    """flat state dict of the optimizer with the keys `state.{name}.{state_name}` and `param_groups.{name}.{key}`
    (the layout of torch's `get_optimizer_state_dict` with `flatten_optimizer_state_dict=True`), the param groups
    need the `param_names` of their parameters and the state must exist (`init_optimizer_state`)

    Args:
        optimizer (Optimizer): optimizer

    Returns:
        dict[str, Any]: flat state dict
    """

    state_dict = optimizer.state_dict()

    param_names = {}
    for param_group in state_dict["param_groups"]:
        assert "param_names" in param_group, "the param groups need the names of their parameters (param_names)"
        param_names.update(zip(param_group["params"], param_group["param_names"]))

    flat_state_dict = {}
    for param_id, state in state_dict["state"].items():
        _flatten(state, f"state.{param_names[param_id]}", flat_state_dict)

    for param_group in state_dict["param_groups"]:
        for name in param_group["param_names"]:
            for key, value in param_group.items():
                if key not in ["params", "param_names"]:
                    flat_state_dict[f"param_groups.{name}.{key}"] = value

    return flat_state_dict


def load_flat_optimizer_state_dict(optimizer: Optimizer, flat_state_dict: dict[str, Any]) -> None:
    """loads a flat state dict (`get_flat_optimizer_state_dict`) into the optimizer, the keys of parameters the
    optimizer doesn't own are ignored (so the merged state dict of several optimizers can be passed to each), the
    state must exist (`init_optimizer_state`)

    Args:
        optimizer (Optimizer): optimizer
        flat_state_dict (dict[str, Any]): flat state dict
    """

    state = {}
    param_groups = []
    param_id = 0

    for param_group in optimizer.param_groups:
        names = param_group["param_names"]
        param_ids = []

        for name, param in zip(names, param_group["params"]):
            param_ids.append(param_id)

            if param in optimizer.state:
                param_state = {}
                for state_name in optimizer.state[param]:
                    key = f"state.{name}.{state_name}"
                    if key in flat_state_dict:
                        param_state[state_name] = flat_state_dict[key]
                    else:
                        # nested state
                        nested_state = _unflatten(flat_state_dict, key)
                        if nested_state:
                            param_state[state_name] = nested_state

                if param_state:
                    state[param_id] = param_state

            param_id += 1

        new_param_group = {"params": param_ids}
        for key in param_group:
            if key in ["params", "param_names"] or len(names) == 0:
                continue

            flat_key = f"param_groups.{names[0]}.{key}"
            if flat_key not in flat_state_dict:
                raise KeyError(f"param group key ({key}) of parameter ({names[0]}) isn't in the state dict")

            new_param_group[key] = flat_state_dict[flat_key]

        param_groups.append(new_param_group)

    optimizer.load_state_dict({"state": state, "param_groups": param_groups})


def _flatten(state: dict[str, Any], prefix: str, flat_state_dict: dict[str, Any]) -> None:
    for key, value in state.items():
        flat_key = f"{prefix}.{key}"
        if isinstance(value, dict):
            _flatten(value, flat_key, flat_state_dict)
        else:
            flat_state_dict[flat_key] = value


def _unflatten(flat_state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    result = {}
    prefix = f"{prefix}."

    for key, value in flat_state_dict.items():
        if not key.startswith(prefix):
            continue

        current = result
        parts = key[len(prefix) :].split(".")
        for part in parts[:-1]:
            current = current.setdefault(part, {})

        current[parts[-1]] = value

    return result
