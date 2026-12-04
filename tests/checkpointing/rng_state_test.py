import random

import numpy as np
import torch

from trainstation.checkpointing.rng_state import _load_rng_state, _save_rng_state


def _draw_random_numbers() -> tuple:
    return random.random(), np.random.rand(), torch.rand(()).item()


def test_rng_state_round_trip(tmp_path) -> None:
    _save_rng_state(str(tmp_path))
    expected = _draw_random_numbers()

    # the RNGs moved on, loading rewinds them to the saved state
    _draw_random_numbers()
    _load_rng_state(str(tmp_path))

    assert _draw_random_numbers() == expected
