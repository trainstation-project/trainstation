from __future__ import annotations

import os

import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from trainstation.arguments import TrainingArgs
from trainstation.optimization import LRSchedulerContainer, OptimizerContainer, get_scheduler_container
from trainstation.parallel import run_rank_n


class _LRSchedulerSaver(Stateful):
    def __init__(self, lr_scheduler_container: LRSchedulerContainer) -> _LRSchedulerSaver:
        self.lr_scheduler_container = lr_scheduler_container

    def state_dict(self) -> list[dict]:
        return [lr_scheduler.state_dict() for lr_scheduler in self.lr_scheduler_container]

    def load_state_dict(self, state_dict: list[dict]) -> None:
        assert len(self.lr_scheduler_container) == len(state_dict)

        for lr_scheduler, lr_scheduler_state_dict in zip(self.lr_scheduler_container, state_dict):
            lr_scheduler.load_state_dict(lr_scheduler_state_dict)


def _resume_learning_rate(
    args: TrainingArgs, optimizer: Optimizer, lr_scheduler: LambdaLR, iteration: int | None = None
) -> None:
    """resyncs the lr scheduler with the optimizer loaded from disk (without the lr scheduler's state), the schedule
    is restarted at `iteration` with the current args (useful to change the schedule when resuming)"""

    initial_lr = []
    for group in optimizer.param_groups:
        initial_lr.append(group["initial_lr"])
        group["initial_lr"] = group["lr"]

    lr_scheduler_tmp = get_scheduler_container(
        optimizer_container=OptimizerContainer([optimizer]),
        num_warmup_steps=args.lr_scheduler_args.num_warmup_steps,
        num_constant_steps=args.lr_scheduler_args.num_constant_steps,
        num_decay_steps=args.lr_scheduler_args.num_decay_steps,
        num_training_steps=args.training_parameters.num_training_steps,
        lr_decay_style=args.lr_scheduler_args.lr_decay_style,
        lr_decay_factor=args.lr_scheduler_args.lr_decay_factor,
        extra_lr_scheduler_args=args.lr_scheduler_args.extra_lr_scheduler_args,
        last_epoch=-1 if iteration is None else iteration - 1,
    )[0]

    for group, lr in zip(optimizer.param_groups, initial_lr):
        group["initial_lr"] = lr

    lr_scheduler.load_state_dict(lr_scheduler_tmp.state_dict())
    del lr_scheduler_tmp


def _get_lr_scheduler_path(path: str) -> str:
    return os.path.join(path, "lr_scheduler.pt")


def _save_lr_scheduler(path: str, lr_scheduler_container: LRSchedulerContainer) -> None:
    # the lr schedulers are the same on every rank
    run_rank_n(torch.save)(_LRSchedulerSaver(lr_scheduler_container).state_dict(), _get_lr_scheduler_path(path))


def _load_lr_scheduler(path: str, lr_scheduler_container: LRSchedulerContainer) -> None:
    _LRSchedulerSaver(lr_scheduler_container).load_state_dict(
        torch.load(_get_lr_scheduler_path(path), weights_only=False)
    )
