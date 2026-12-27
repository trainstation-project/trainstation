from __future__ import annotations

import math
from typing import Any

from pydantic import PrivateAttr

from trainstation.config_utils import Buildable, BuildableArgs
from trainstation.containers import _Container, _SteppableContainer
from trainstation.optimization.optimizer.base import Optimizer


def _linear(m: float, c: float, x: float) -> float:
    return m * x + c


def _power(a: float, b: float, x: float) -> float:
    return a * (x**b)


def _cosine(a: float, b: float, t: float, x: float) -> float:
    return a * (1 + math.cos(math.pi * x / t)) / 2 + b


def _exponential(a: float, b: float, t: float, x: float) -> float:
    return a * math.exp(-x / t) + b


class LRScheduler:
    """the lr scheduler of an optimizer: a linear warmup, constant steps, then the decay of the schedule, every step
    sets the lr of the optimizer to base_lr * the factor of the schedule at the step (`_lr_lambda`)"""

    class Config(BuildableArgs):
        # warmup steps
        num_warmup_steps: int = 200
        # constant steps after warmup and before decay
        num_constant_steps: int = 0
        # decays steps after constant steps, if None then all remaining steps are for decay
        num_decay_steps: int | None = None
        # decay factor * max_lr = min_lr (ratio of min_lr and max_lr)
        lr_decay_factor: float = 0.1
        # inferred from the training parameters (`with_inferred`)
        _num_training_steps: int | None = PrivateAttr(None)

    def __init__(
        self, config: Config, optimizer: Optimizer, last_epoch: int = -1, base_lr: float | None = None
    ) -> LRScheduler:
        """
        Args:
            config (Config): the schedule
            optimizer (Optimizer): the optimizer whose lr is set
            last_epoch (int, optional): the last step (-1 to start the schedule). Defaults to -1.
            base_lr (float | None, optional): the lr the factors of the schedule scale, None is the lr of the config of
                the optimizer. Defaults to None.
        """

        self.config = config
        self.optimizer = optimizer
        self.base_lr = optimizer.config.lr if base_lr is None else base_lr
        self.last_epoch = last_epoch

        self.lr_warmup_boundary = config.num_warmup_steps
        self.lr_constant_boundary = self.lr_warmup_boundary + config.num_constant_steps

        self.lr_decay_boundary = config._num_training_steps
        if config.num_decay_steps is not None:
            self.lr_decay_boundary = self.lr_constant_boundary + config.num_decay_steps

        self.lr_decay_factor = config.lr_decay_factor

        self.step()

    def _lr_lambda(self, num_steps: int) -> float:
        raise NotImplementedError()

    def step(self) -> None:
        self.last_epoch += 1
        self.optimizer.lr = self.base_lr * self._lr_lambda(self.last_epoch)

    def get_last_lr(self) -> float:
        return self.optimizer.lr

    def state_dict(self) -> dict:
        # the scheduler is built from the config, only its step and the lr it scales are saved
        return {"last_epoch": self.last_epoch, "base_lr": self.base_lr}

    def load_state_dict(self, state_dict: dict) -> None:
        self.last_epoch = state_dict["last_epoch"]
        self.base_lr = state_dict["base_lr"]
        self.optimizer.lr = self.base_lr * self._lr_lambda(self.last_epoch)


class ConstantScheduler(LRScheduler, Buildable):
    class Config(LRScheduler.Config):
        num_decay_steps: int | None = 0

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert self.num_decay_steps == 0, "num_decay_steps should be 0 for constant schedule"

    def _lr_lambda(self, num_steps: int) -> float:
        if self.lr_warmup_boundary > 0 and num_steps <= self.lr_warmup_boundary:
            return _linear(m=1 / self.lr_warmup_boundary, c=0, x=num_steps)

        return 1


class LinearScheduler(LRScheduler, Buildable):
    class Config(LRScheduler.Config):
        pass

    def _lr_lambda(self, num_steps: int) -> float:
        if self.lr_warmup_boundary > 0 and num_steps <= self.lr_warmup_boundary:
            factor = _linear(m=1 / self.lr_warmup_boundary, c=0, x=num_steps)
        elif num_steps <= self.lr_constant_boundary:
            factor = 1
        elif num_steps <= self.lr_decay_boundary:
            factor = _linear(
                m=(self.lr_decay_factor - 1) / (self.lr_decay_boundary - self.lr_constant_boundary),
                c=1,
                x=num_steps - self.lr_constant_boundary,
            )
        else:
            factor = self.lr_decay_factor

        return factor


class CosineScheduler(LRScheduler, Buildable):
    class Config(LRScheduler.Config):
        pass

    def _lr_lambda(self, num_steps: int) -> float:
        if self.lr_warmup_boundary > 0 and num_steps <= self.lr_warmup_boundary:
            factor = _linear(m=1 / self.lr_warmup_boundary, c=0, x=num_steps)
        elif num_steps <= self.lr_constant_boundary:
            factor = 1
        elif num_steps <= self.lr_decay_boundary:
            factor = _cosine(
                a=1 - self.lr_decay_factor,
                b=self.lr_decay_factor,
                t=self.lr_decay_boundary - self.lr_constant_boundary,
                x=num_steps - self.lr_constant_boundary,
            )
        else:
            factor = self.lr_decay_factor

        return factor


class ExponentialScheduler(LRScheduler, Buildable):
    class Config(LRScheduler.Config):
        pass

    def _lr_lambda(self, num_steps: int) -> float:
        if self.lr_warmup_boundary > 0 and num_steps <= self.lr_warmup_boundary:
            factor = _linear(m=1 / self.lr_warmup_boundary, c=0, x=num_steps)
        elif num_steps <= self.lr_constant_boundary:
            factor = 1
        # we use full decay phase for exponential unlike linear or cosine which have a constant phase in the end
        else:
            factor = _exponential(
                a=(1 - self.lr_decay_factor) * math.e / (math.e - 1),
                b=(self.lr_decay_factor * math.e - 1) / (math.e - 1),
                t=self.lr_decay_boundary - self.lr_constant_boundary,
                x=num_steps - self.lr_constant_boundary,
            )

        return factor


class PowerScheduler(LRScheduler, Buildable):
    """the learning rate a * step ^ b, capped at the learning rate of the optimizer (https://arxiv.org/abs/2408.13359),
    with num_decay_steps the last steps of the training decay linearly from it to lr_decay_factor"""

    class Config(LRScheduler.Config):
        a: float
        b: float

        def model_post_init(self, __context: Any) -> None:
            super().model_post_init(__context)
            assert self.num_constant_steps == 0, "num_constant_steps should be 0 for power law scheduler"

    def __init__(
        self, config: Config, optimizer: Optimizer, last_epoch: int = -1, base_lr: float | None = None
    ) -> PowerScheduler:
        self.a = config.a
        self.b = config.b

        # the last num_decay_steps of the training decay linearly from the power law to lr_decay_factor
        self.lr_power_decay_start = None
        if config.num_decay_steps is not None:
            num_training_steps = config._num_training_steps
            assert (
                0 < config.num_decay_steps <= num_training_steps
            ), f"invalid num_decay_steps ({config.num_decay_steps})"
            self.lr_power_decay_start = num_training_steps - config.num_decay_steps
            self.lr_power_decay_end = num_training_steps

        super().__init__(config, optimizer=optimizer, last_epoch=last_epoch, base_lr=base_lr)

    def _power_factor(self, num_steps: int) -> float:
        # a negative power of 0 is infinite, capped at the learning rate
        if num_steps == 0 and self.b < 0:
            return 1

        return min(1, _power(a=self.a / self.base_lr, b=self.b, x=num_steps))

    def _lr_lambda(self, num_steps: int) -> float:
        if self.lr_warmup_boundary > 0 and num_steps <= self.lr_warmup_boundary:
            return _linear(m=self._power_factor(self.lr_warmup_boundary) / self.lr_warmup_boundary, c=0, x=num_steps)

        if self.lr_power_decay_start is not None and num_steps > self.lr_power_decay_start:
            if num_steps >= self.lr_power_decay_end:
                return self.lr_decay_factor

            lr_at_power_decay_start = self._power_factor(self.lr_power_decay_start)
            return _linear(
                m=(self.lr_decay_factor - lr_at_power_decay_start)
                / (self.lr_power_decay_end - self.lr_power_decay_start),
                c=lr_at_power_decay_start,
                x=num_steps - self.lr_power_decay_start,
            )

        return self._power_factor(num_steps)


class LRSchedulerContainer(_SteppableContainer):
    def state_dict(self) -> list[dict]:
        return [lr_scheduler.state_dict() for lr_scheduler in self]

    def load_state_dict(self, state_dict: list[dict]) -> None:
        assert len(self) == len(state_dict)

        for lr_scheduler, lr_scheduler_state_dict in zip(self, state_dict):
            lr_scheduler.load_state_dict(lr_scheduler_state_dict)


def get_scheduler_container(
    optimizer_container: _Container, config: LRScheduler.Config, num_training_steps: int, last_epoch: int = -1
) -> LRSchedulerContainer:
    """creates one lr scheduler per optimizer

    Args:
        optimizer_container (_Container): the optimizers
        config (LRScheduler.Config): the schedule, its type picks it
        num_training_steps (int): steps of the training, the decay lasts until its end without num_decay_steps
        last_epoch (int, optional): the last step (-1 to start the schedule). Defaults to -1.

    Returns:
        LRSchedulerContainer: an lr scheduler per optimizer
    """

    config = config.with_inferred(num_training_steps=num_training_steps)

    return LRSchedulerContainer(
        [config(optimizer=optimizer, last_epoch=last_epoch) for optimizer in optimizer_container]
    )


def get_learning_rate(lr_scheduler_container: LRSchedulerContainer) -> float:
    return lr_scheduler_container[0].get_last_lr()
