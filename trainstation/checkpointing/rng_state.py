import os
import random

import numpy as np
import torch

from trainstation.accelerator import Accelerator
from trainstation.parallel import ProcessGroupManager


def _save_rng_state(path: str) -> None:
    """saves the RNG states of the current rank (python, numpy, torch and the accelerator)

    Args:
        path (str): checkpoint path
    """

    rng_state = {
        "random_rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        # the CPU's RNG is the torch RNG
        "accelerator_rng_state": (
            None if Accelerator.get_accelerator() == Accelerator.cpu else Accelerator.get_rng_state()
        ),
    }

    rng_state_path = _get_rng_state_path(path)
    os.makedirs(os.path.dirname(rng_state_path), exist_ok=True)
    torch.save(rng_state, rng_state_path)


def _load_rng_state(path: str) -> None:
    """loads the RNG states of the current rank saved by `_save_rng_state`

    Args:
        path (str): checkpoint path
    """

    rng_state = torch.load(_get_rng_state_path(path), weights_only=False)

    random.setstate(rng_state["random_rng_state"])
    np.random.set_state(rng_state["np_rng_state"])
    torch.set_rng_state(rng_state["torch_rng_state"])

    if rng_state["accelerator_rng_state"] is not None:
        Accelerator.set_rng_state(rng_state["accelerator_rng_state"])


def _get_rng_state_path(path: str) -> str:
    return os.path.join(path, "rng_state", f"rng_state-{ProcessGroupManager.get_global_rank()}.pt")
