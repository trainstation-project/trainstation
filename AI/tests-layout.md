---
name: tests-layout
description: Use whenever adding, moving or changing tests. Tests mirror the trainstation/ package layout, one file per module, with torchrun tests in their own folder and shared helpers in tests/helpers.py.
---

# Tests: laid out like trainstation/

## Layout

1. **Mirror `trainstation/`.** A test lives at the path of the module it tests, with a `_test.py` suffix:
   `trainstation/optimization/optimizer/sgd.py` → `tests/optimization/optimizer/sgd_test.py`,
   `trainstation/train_utils.py` → `tests/train_utils_test.py`. Tests of a package's public API (its
   `__init__.py`) go next to the package folder: `trainstation/checkpointing/` → `tests/checkpointing_test.py`.
2. **Every `tests/` folder has an `__init__.py`.** Test files are imported as packages (`tests.train_test`),
   so the same file name can appear in several folders (`tests/checkpointing/lr_scheduler_test.py` and
   `tests/optimization/lr_scheduler_test.py`).
3. **Put a test where the code under test lives,** not where it was convenient to write it. A loss test goes
   in `tests/modeling_utils/loss_test.py` even when it was written for training; an end-to-end run of
   `trainstation.train` goes in `tests/train_test.py`. If no file fits, start one at the mirrored path.
4. **Tests that launch torchrun get a folder** named after the module, holding `test.py` (the pytest
   side) and `worker.py` (run on every rank): `tests/parallel/`, `tests/distributed/`,
   `tests/modeling_utils/softplus_decay_gate/`. All of that module's tests go in the folder's `test.py`.
   The test launches `python -m torch.distributed.run ... -m tests.<folder path>.worker` from the repo
   root (`cwd=REPO_ROOT`) with `CUDA_VISIBLE_DEVICES=""` so every rank runs the CPU (gloo) path.
5. **Shared helpers live in `tests/helpers.py`** (`get_toy_transformer_config`, `get_toy_transformer`,
   `skip_test_if_device_unavailable`, `assert_equal_tensors`). Import them; don't redefine one. Helpers
   of the end-to-end training runs (`_training_config`, `_run_pretraining`, `_get_losses`) are imported
   from `tests.train_test`.
6. **`tests/` mirrors only `trainstation/`.** The exceptions are `tests/configs_test.py`, which checks the
   YAML files in `configs/`, and `tests/tools/`, which mirrors the scripts in `tools/`
   (`tools/wandb_sweep/` → `tests/tools/wandb_sweep_test.py`).

## Moving tests

7. **Move files with `git mv`** so the history follows them, and update the module paths of torchrun workers
   (`tests.<path>.worker`) and any `REPO_ROOT` computed from `__file__` (one `dirname` per folder level).
8. **Keep autouse fixtures and module-level setup** (`@pytest.fixture(autouse=True)`, `pytestmark`) with
   every test that relied on them; nothing references them by name, so they are easy to drop.
9. **Check that no test was lost.** Collect the test IDs before and after the move and compare the names
   (`pytest --collect-only -q tests | grep :: | sed 's/.*:://' | sort`); the sets must be identical.

## Checklist

- [ ] The test file sits at the `tests/` path mirroring the `trainstation/` module it tests.
- [ ] No other test already checks this; if one did, it was extended instead.
- [ ] torchrun tests are in the module's folder as `test.py` + `worker.py`.
- [ ] Helpers come from `tests/helpers.py` (or `tests.train_test` for training runs), not redefined.
- [ ] New `tests/` folders have an `__init__.py`.
- [ ] `python -m pytest tests` passes, and a move kept the same collected test IDs.
