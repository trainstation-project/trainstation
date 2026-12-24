import math

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from trainstation.arguments import OptimizerArgs
from trainstation.containers import ModelContainer
from trainstation.optimization import (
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
_CONSTANT = 2
_TRAINING_STEPS = 16


def _optimizer(lrs: tuple[float, ...] = (_LR,)) -> torch.optim.Optimizer:
    return torch.optim.SGD([{"params": [nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs])


def _scheduler(scheduler_class: type, optimizer: torch.optim.Optimizer | None = None, **kwargs):
    """a scheduler built from its config, with the settings it has"""

    fields = scheduler_class.Config.model_fields
    args = {}
    if "num_constant_steps" in fields:
        args.update(num_constant_steps=_CONSTANT, lr_decay_factor=_DECAY_FACTOR)
    if "x1" in fields:
        # the same schedule as the decaying schedulers: 1 after the constant steps to the decay factor at the end
        args.update(x1=_CONSTANT, y1=1, x2=_TRAINING_STEPS, y2=_DECAY_FACTOR)
    args.update(kwargs)

    config = scheduler_class.Config(**args).with_inferred(num_training_steps=_TRAINING_STEPS)
    return config(optimizer=_optimizer() if optimizer is None else optimizer)


def _factor(scheduler, step: int) -> float:
    return scheduler.lr_lambdas[0](step)


_SCHEDULERS = [LinearScheduler, CosineScheduler, ExponentialScheduler]
_HOLDING_SCHEDULERS = [CosineScheduler, ExponentialScheduler]


@pytest.mark.parametrize("scheduler_class", _HOLDING_SCHEDULERS)
def test_constant_phase_after_the_warmup(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class)

    for step in range(_CONSTANT + 1):
        assert _factor(scheduler, step) == pytest.approx(1)


@pytest.mark.parametrize("scheduler_class", _SCHEDULERS)
def test_decay_reaches_decay_factor_at_end_of_training(scheduler_class: type) -> None:
    scheduler = _scheduler(scheduler_class)
    factors = [_factor(scheduler, step) for step in range(_CONSTANT, _TRAINING_STEPS + 1)]

    assert factors[0] == pytest.approx(1)
    assert factors[-1] == pytest.approx(_DECAY_FACTOR)
    assert all(a > b for a, b in zip(factors, factors[1:])), "lr should strictly decrease during decay"


def test_linear_decay_values() -> None:
    scheduler = _scheduler(LinearScheduler)
    decay_steps = _TRAINING_STEPS - _CONSTANT

    for x in range(decay_steps + 1):
        expected = 1 - (1 - _DECAY_FACTOR) * x / decay_steps
        assert _factor(scheduler, _CONSTANT + x) == pytest.approx(expected)


def test_cosine_decay_values() -> None:
    scheduler = _scheduler(CosineScheduler)
    decay_steps = _TRAINING_STEPS - _CONSTANT

    for x in range(decay_steps + 1):
        expected = _DECAY_FACTOR + (1 - _DECAY_FACTOR) * (1 + math.cos(math.pi * x / decay_steps)) / 2
        assert _factor(scheduler, _CONSTANT + x) == pytest.approx(expected)


def test_explicit_decay_steps_then_hold_at_decay_factor() -> None:
    scheduler = _scheduler(CosineScheduler, num_decay_steps=4)
    decay_end = _CONSTANT + 4

    assert _factor(scheduler, decay_end) == pytest.approx(_DECAY_FACTOR)

    for step in range(decay_end + 1, _TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == pytest.approx(_DECAY_FACTOR)


def test_exponential_keeps_decaying_after_decay_steps() -> None:
    # exponential uses the full decay curve, it doesn't hold at lr_decay_factor like linear and cosine
    scheduler = _scheduler(ExponentialScheduler, num_decay_steps=4)
    decay_end = _CONSTANT + 4

    assert _factor(scheduler, decay_end) == pytest.approx(_DECAY_FACTOR)
    assert _factor(scheduler, decay_end + 1) < _DECAY_FACTOR


_POWER_ARGS = {"a": 1e-3, "b": -0.5}


def _power_factor(step: int, a: float = 1e-3, b: float = -0.5) -> float:
    return min(1, a / _LR * step**b)


def test_power_scheduler_follows_the_power_law() -> None:
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS)

    # capped at the learning rate at step 0, where a negative power is infinite
    assert _factor(scheduler, 0) == 1
    for step in range(1, _TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == pytest.approx(_power_factor(step))


def test_power_scheduler_is_capped_at_optimizer_lr() -> None:
    scheduler = _scheduler(PowerScheduler, **{**_POWER_ARGS, "a": 1.0})

    for step in range(_TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == 1


def test_power_scheduler_decays_linearly_at_the_end() -> None:
    num_decay_steps = 4
    decay_start = _TRAINING_STEPS - num_decay_steps
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS, num_decay_steps=num_decay_steps, lr_decay_factor=0.1)

    # the power law until the decay, then a line from it to the decay factor at the end of the training
    for step in range(1, decay_start + 1):
        assert _factor(scheduler, step) == pytest.approx(_power_factor(step))

    start = _power_factor(decay_start)
    for x in range(num_decay_steps + 1):
        expected = start + (0.1 - start) * x / num_decay_steps
        assert _factor(scheduler, decay_start + x) == pytest.approx(expected)

    assert _factor(scheduler, _TRAINING_STEPS + 3) == pytest.approx(0.1)


def test_power_scheduler_without_decay_steps_doesnt_decay() -> None:
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS)

    assert _factor(scheduler, _TRAINING_STEPS) == pytest.approx(_power_factor(_TRAINING_STEPS))


@pytest.mark.parametrize("num_decay_steps", [0, _TRAINING_STEPS + 1])
def test_power_scheduler_rejects_bad_decay_steps(num_decay_steps: int) -> None:
    with pytest.raises((AssertionError, ValidationError), match="invalid num_decay_steps"):
        _scheduler(PowerScheduler, **_POWER_ARGS, num_decay_steps=num_decay_steps)


def test_power_scheduler_needs_its_coefficients() -> None:
    with pytest.raises(ValidationError, match="a\\n"):
        PowerScheduler.Config(b=-0.5)

    with pytest.raises(ValidationError, match="num_constant_steps"):
        PowerScheduler.Config(**_POWER_ARGS, num_constant_steps=2)


@pytest.mark.parametrize("scheduler_class", _SCHEDULERS)
def test_optimizer_lr_follows_schedule_for_every_param_group(scheduler_class: type) -> None:
    optimizer = _optimizer(lrs=(_LR, 2 * _LR))
    scheduler = _scheduler(scheduler_class, optimizer=optimizer)

    for step in range(_TRAINING_STEPS + 1):
        factor = _factor(scheduler, step)
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([_LR * factor, 2 * _LR * factor])

        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("scheduler_class", _SCHEDULERS)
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


def _optimizers(num_models: int = 2):
    optimizer_args = OptimizerArgs(
        config={"type": "AdamW", "lr": 1.0}, param_groups=[{"name": "normal", "patterns": ["*"]}]
    )
    return get_optimizer_container(
        [optimizer_args], ModelContainer([torch.nn.Linear(2, 2) for _ in range(num_models)])
    )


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


def test_linear_scheduler_is_the_line_through_its_points() -> None:
    # an increasing line, before x1 and after x2 too
    scheduler = _scheduler(LinearScheduler, x1=4, y1=0.5, x2=8, y2=1.5)

    assert [_factor(scheduler, step) for step in range(11)] == pytest.approx(
        [-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]
    )


def test_linear_scheduler_warms_up_through_its_points() -> None:
    # a warmup is a line from 0
    scheduler = _scheduler(LinearScheduler, x1=0, y1=0, x2=4, y2=1)

    assert [_factor(scheduler, step) for step in range(5)] == pytest.approx([0, 0.25, 0.5, 0.75, 1])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"x1": 8, "x2": 4}, "x1 \\(8.0\\) has to be before x2"),
        ({"y2": -0.1}, "can't be negative"),
    ],
)
def test_linear_scheduler_rejects_bad_points(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        LinearScheduler.Config(**{"x1": 4, "y1": 1, "x2": 8, "y2": 0, **kwargs})


def test_linear_scheduler_takes_steps_between_points() -> None:
    scheduler = _scheduler(LinearScheduler, x1=0.5, y1=1, x2=2.5, y2=0)

    assert [_factor(scheduler, step) for step in range(3)] == pytest.approx([1.25, 0.75, 0.25])


def test_linear_scheduler_needs_its_points() -> None:
    with pytest.raises(ValidationError, match="x2"):
        LinearScheduler.Config(x1=4, y1=1, y2=0)


@pytest.mark.parametrize(
    "data, config_class",
    [
        (
            {"type": "LinearScheduler", "x1": 0, "y1": 1, "x2": 10, "y2": 0},
            LinearScheduler.Config,
        ),
        ({"type": "CosineScheduler", "num_decay_steps": 100}, CosineScheduler.Config),
        ({"type": "ExponentialScheduler"}, ExponentialScheduler.Config),
        ({"type": "PowerScheduler", **_POWER_ARGS}, PowerScheduler.Config),
    ],
)
def test_the_type_picks_the_scheduler(data: dict, config_class: type) -> None:
    config = LRScheduler.Config.model_validate(data)

    assert type(config) is config_class
    assert config.model_dump()["type"] == data["type"]


def test_an_unknown_scheduler_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unexpected type"):
        LRScheduler.Config.model_validate({"type": "StepScheduler"})

    with pytest.raises(ValidationError, match="`type` is needed"):
        LRScheduler.Config.model_validate({"num_warmup_steps": 2})


def test_the_config_isnt_saved_with_the_step() -> None:
    scheduler = _scheduler(CosineScheduler)

    assert "config" not in scheduler.state_dict()
    assert scheduler.state_dict()["last_epoch"] == 0


@pytest.mark.parametrize("scheduler_class", _SCHEDULERS)
def test_warmup_is_linear_to_the_schedule(scheduler_class: type) -> None:
    num_warmup_steps = 4
    # the schedule after the warmup is the same as without the warmup (its constant steps start after it)
    without_warmup = _scheduler(scheduler_class)
    scheduler = _scheduler(
        scheduler_class,
        num_warmup_steps=num_warmup_steps,
        **({"num_constant_steps": 0} if scheduler_class is not LinearScheduler else {}),
    )

    end = _factor(scheduler, num_warmup_steps)
    for step in range(num_warmup_steps + 1):
        assert _factor(scheduler, step) == pytest.approx(end * step / num_warmup_steps)

    if scheduler_class is LinearScheduler:
        # the line doesn't depend on the warmup
        for step in range(num_warmup_steps, _TRAINING_STEPS + 1):
            assert _factor(scheduler, step) == pytest.approx(_factor(without_warmup, step))
    else:
        assert end == pytest.approx(1)


def test_constant_and_decay_steps_start_after_the_warmup() -> None:
    scheduler = _scheduler(CosineScheduler, num_warmup_steps=4, num_constant_steps=2, num_decay_steps=4)

    assert [_factor(scheduler, step) for step in range(4)] == pytest.approx([0, 0.25, 0.5, 0.75])
    assert [_factor(scheduler, step) for step in range(4, 7)] == pytest.approx([1, 1, 1])
    assert _factor(scheduler, 8) == pytest.approx((1 + _DECAY_FACTOR) / 2)
    assert _factor(scheduler, 10) == pytest.approx(_DECAY_FACTOR)


def test_power_scheduler_warms_up_to_the_power_law() -> None:
    scheduler = _scheduler(PowerScheduler, **_POWER_ARGS, num_warmup_steps=4)

    for step in range(5):
        assert _factor(scheduler, step) == pytest.approx(_power_factor(4) * step / 4)

    for step in range(4, _TRAINING_STEPS + 1):
        assert _factor(scheduler, step) == pytest.approx(_power_factor(step))


def test_warmup_steps_cant_be_negative() -> None:
    with pytest.raises(ValidationError, match="invalid num_warmup_steps"):
        CosineScheduler.Config(num_warmup_steps=-1)
