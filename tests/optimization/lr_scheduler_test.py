import math

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from trainstation.arguments import OptimizerArgs
from trainstation.containers import ModelContainer
from trainstation.optimization import (
    ConstantScheduler,
    CosineScheduler,
    ExponentialScheduler,
    LinearScheduler,
    LRScheduler,
    PowerScheduler,
    get_learning_rate,
    get_optimizer_container,
    get_scheduler_container,
)


_LR = 1e-3
_DECAY_FACTOR = 0.1
_WARMUP = 4
_CONSTANT = 2
_TRAINING_STEPS = 16


def _optimizer(lrs: tuple[float, ...] = (_LR,)) -> torch.optim.Optimizer:
    return torch.optim.SGD([{"params": [nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs])


def _scheduler(scheduler_class: type, optimizer: torch.optim.Optimizer | None = None, **kwargs):
    args = {
        "num_warmup_steps": _WARMUP,
        "num_constant_steps": _CONSTANT,
        "num_decay_steps": 0 if scheduler_class is ConstantScheduler else None,
        "lr_decay_factor": _DECAY_FACTOR,
    }
    args.update(kwargs)

    config = scheduler_class.Config(**args).with_inferred(num_training_steps=_TRAINING_STEPS)
    return config(optimizer=_optimizer() if optimizer is None else optimizer)


def _factor(scheduler, step: int) -> float:
    return scheduler.lr_lambdas[0](step)


_WARMUP_SCHEDULERS = [ConstantScheduler, LinearScheduler, CosineScheduler, ExponentialScheduler]
_DECAYING_SCHEDULERS = [LinearScheduler, CosineScheduler, ExponentialScheduler]


@pytest.mark.parametrize("scheduler_class", _WARMUP_SCHEDULERS)
def test_linear_warmup(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class)

    for step in range(_WARMUP + 1):
        assert _factor(scheduler, step) == pytest.approx(step / _WARMUP)


@pytest.mark.parametrize("scheduler_class", _WARMUP_SCHEDULERS)
def test_no_warmup_starts_at_full_lr(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class, num_warmup_steps=0)

    assert _factor(scheduler, 0) == pytest.approx(1)


@pytest.mark.parametrize("scheduler_class", _WARMUP_SCHEDULERS)
def test_constant_phase_after_warmup(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class)

    for step in range(_WARMUP, _WARMUP + _CONSTANT + 1):
        assert _factor(scheduler, step) == pytest.approx(1)


@pytest.mark.parametrize("scheduler_class", _DECAYING_SCHEDULERS)
def test_decay_reaches_decay_factor_at_end_of_training(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class)
    factors = [_factor(scheduler, step) for step in range(_WARMUP + _CONSTANT, _TRAINING_STEPS + 1)]

    assert factors[0] == pytest.approx(1)
    assert factors[-1] == pytest.approx(_DECAY_FACTOR)
    assert all(a > b for a, b in zip(factors, factors[1:])), "lr should strictly decrease during decay"


def test_linear_decay_values() -> None:
    scheduler = _scheduler(LinearScheduler)
    decay_steps = _TRAINING_STEPS - _WARMUP - _CONSTANT

    for x in range(decay_steps + 1):
        expected = 1 - (1 - _DECAY_FACTOR) * x / decay_steps
        assert _factor(scheduler, _WARMUP + _CONSTANT + x) == pytest.approx(expected)


def test_cosine_decay_values() -> None:
    scheduler = _scheduler(CosineScheduler)
    decay_steps = _TRAINING_STEPS - _WARMUP - _CONSTANT

    for x in range(decay_steps + 1):
        expected = _DECAY_FACTOR + (1 - _DECAY_FACTOR) * (1 + math.cos(math.pi * x / decay_steps)) / 2
        assert _factor(scheduler, _WARMUP + _CONSTANT + x) == pytest.approx(expected)


@pytest.mark.parametrize("scheduler_class", [LinearScheduler, CosineScheduler])
def test_explicit_decay_steps_then_hold_at_decay_factor(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class, num_decay_steps=4)
    decay_end = _WARMUP + _CONSTANT + 4

    assert _factor(scheduler, decay_end) == pytest.approx(_DECAY_FACTOR)

    for step in range(decay_end + 1, _TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == pytest.approx(_DECAY_FACTOR)


def test_exponential_keeps_decaying_after_decay_steps() -> None:
    # exponential uses the full decay curve, it doesn't hold at lr_decay_factor like linear and cosine
    scheduler = _scheduler(ExponentialScheduler, num_decay_steps=4)
    decay_end = _WARMUP + _CONSTANT + 4

    assert _factor(scheduler, decay_end) == pytest.approx(_DECAY_FACTOR)
    assert _factor(scheduler, decay_end + 1) < _DECAY_FACTOR


def test_constant_scheduler_holds_after_warmup() -> None:
    scheduler = _scheduler(ConstantScheduler)

    for step in range(_WARMUP, 10 * _TRAINING_STEPS):
        assert _factor(scheduler, step) == 1


def test_constant_scheduler_rejects_decay_steps() -> None:
    with pytest.raises((AssertionError, ValidationError), match="num_decay_steps should be 0 for constant schedule"):
        _scheduler(ConstantScheduler, num_decay_steps=4)


_POWER_ARGS = {"num_constant_steps": 0, "a": 1e-3, "b": -0.5}


def _power_factor(step: int, a: float = 1e-3, b: float = -0.5) -> float:
    return min(1, a / _LR * step**b)


def test_power_scheduler_warms_up_to_the_power_curve() -> None:
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS)
    peak = _power_factor(_WARMUP)

    for step in range(_WARMUP + 1):
        assert _factor(scheduler, step) == pytest.approx(peak * step / _WARMUP)


def test_power_scheduler_follows_power_law_after_warmup() -> None:
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS)

    for step in range(_WARMUP, _TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == pytest.approx(_power_factor(step))


def test_power_scheduler_is_capped_at_optimizer_lr() -> None:
    scheduler = _scheduler(PowerScheduler, **{**_POWER_ARGS, "a": 1.0})

    for step in range(_WARMUP, _TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == 1


def test_power_scheduler_decays_linearly_at_the_end() -> None:
    num_decay_steps = 4
    decay_start = _TRAINING_STEPS - num_decay_steps
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS, num_decay_steps=num_decay_steps)

    # the power law until the decay, then a line from it to the decay factor at the end of the training
    for step in range(_WARMUP, decay_start + 1):
        assert _factor(scheduler, step) == pytest.approx(_power_factor(step))

    start = _power_factor(decay_start)
    for x in range(num_decay_steps + 1):
        expected = start + (_DECAY_FACTOR - start) * x / num_decay_steps
        assert _factor(scheduler, decay_start + x) == pytest.approx(expected)

    assert _factor(scheduler, _TRAINING_STEPS + 3) == pytest.approx(_DECAY_FACTOR)


def test_power_scheduler_without_decay_steps_doesnt_decay() -> None:
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS)

    assert _factor(scheduler, _TRAINING_STEPS) == pytest.approx(_power_factor(_TRAINING_STEPS))


@pytest.mark.parametrize("num_decay_steps", [0, _TRAINING_STEPS + 1])
def test_power_scheduler_rejects_bad_decay_steps(num_decay_steps: int) -> None:
    with pytest.raises(AssertionError, match="invalid num_decay_steps"):
        _scheduler(PowerScheduler, **_POWER_ARGS, num_decay_steps=num_decay_steps)


def test_power_scheduler_rejects_constant_steps() -> None:
    with pytest.raises((AssertionError, ValidationError), match="num_constant_steps should be 0 for power law"):
        _scheduler(PowerScheduler, **{**_POWER_ARGS, "num_constant_steps": 2})


@pytest.mark.parametrize("scheduler_class", _WARMUP_SCHEDULERS)
def test_optimizer_lr_follows_schedule_for_every_param_group(scheduler_class: type) -> None:
    optimizer = _optimizer(lrs=(_LR, 2 * _LR))
    scheduler = _scheduler(scheduler_class, optimizer=optimizer)

    for step in range(_TRAINING_STEPS + 1):
        factor = _factor(scheduler, step)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([_LR * factor, 2 * _LR * factor])

        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("scheduler_class", _WARMUP_SCHEDULERS)
def test_resume_from_state_dict(scheduler_class: type) -> None:
    optimizer = _optimizer()
    scheduler = _scheduler(scheduler_class, optimizer=optimizer)

    for _ in range(7):
        optimizer.step()
        scheduler.step()

    resumed_optimizer = _optimizer()
    resumed_scheduler = _scheduler(scheduler_class, optimizer=resumed_optimizer)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed_scheduler.load_state_dict(scheduler.state_dict())

    for _ in range(5):
        assert resumed_scheduler.get_last_lr() == pytest.approx(scheduler.get_last_lr())

        for opt, sched in [(optimizer, scheduler), (resumed_optimizer, resumed_scheduler)]:
            opt.step()
            sched.step()


def _optimizers():
    # an optimizer for the weight and one for the bias
    optimizer_args_list = [
        OptimizerArgs(name=name, patterns=[name], config={"type": "AdamW", "lr": 1.0}) for name in ["weight", "bias"]
    ]
    return get_optimizer_container(optimizer_args_list, ModelContainer([torch.nn.Linear(2, 2)]))


def test_get_scheduler_container_creates_one_scheduler_per_optimizer() -> None:
    optimizers = _optimizers()
    schedulers = get_scheduler_container(
        optimizer_container=optimizers, config=CosineScheduler.Config(num_warmup_steps=2), num_training_steps=10
    )

    assert len(schedulers) == len(optimizers)
    assert all(type(scheduler) is CosineScheduler for scheduler in schedulers)
    assert [scheduler.optimizer for scheduler in schedulers] == list(optimizers)

    assert get_learning_rate(schedulers) == 0
    optimizers.step()
    schedulers.step()
    assert get_learning_rate(schedulers) == pytest.approx(0.5)


def test_get_scheduler_container_decays_until_the_end_of_the_training() -> None:
    schedulers = get_scheduler_container(
        optimizer_container=_optimizers(), config=CosineScheduler.Config(), num_training_steps=10
    )

    assert [scheduler.lr_decay_boundary for scheduler in schedulers] == [10, 10]


@pytest.mark.parametrize(
    "data, config_class",
    [
        ({"type": "ConstantScheduler"}, ConstantScheduler.Config),
        ({"type": "LinearScheduler", "lr_decay_factor": 0}, LinearScheduler.Config),
        ({"type": "CosineScheduler", "num_decay_steps": 100}, CosineScheduler.Config),
        ({"type": "ExponentialScheduler"}, ExponentialScheduler.Config),
        ({"type": "PowerScheduler", "num_constant_steps": 0, "a": 1e-3, "b": -0.5}, PowerScheduler.Config),
    ],
)
def test_the_type_picks_the_scheduler(data: dict, config_class: type) -> None:
    config = LRScheduler.Config.model_validate(data)

    assert type(config) is config_class
    assert config.to_dict()["type"] == data["type"]


def test_an_unknown_scheduler_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unexpected type"):
        LRScheduler.Config.model_validate({"type": "StepScheduler"})

    with pytest.raises(ValidationError, match="`type` is needed"):
        LRScheduler.Config.model_validate({"num_warmup_steps": 2})


def test_power_scheduler_needs_its_coefficients() -> None:
    with pytest.raises(ValidationError, match="a\\n"):
        PowerScheduler.Config(b=-0.5, num_constant_steps=0)


def test_the_config_isnt_saved_with_the_step() -> None:
    scheduler = _scheduler(CosineScheduler)

    assert "config" not in scheduler.state_dict()
    assert scheduler.state_dict()["last_epoch"] == 0
