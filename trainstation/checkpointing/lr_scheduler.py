from __future__ import annotations

import os

import torch

from trainstation.arguments import TrainingArgs
from trainstation.optimization.lr_scheduler import LRScheduler, LRSchedulerContainer
from trainstation.parallel import run_rank_n


def _resume_learning_rate(args: TrainingArgs, lr_scheduler: LRScheduler, iteration: int | None = None) -> None:
    """restarts the schedule of the lr scheduler (without its loaded state) from the lr of the optimizer loaded from
    disk, at `iteration` with the current args (useful to change the schedule when resuming)"""

    config = args.lr_scheduler_args.with_inferred(num_training_steps=args.training_parameters.num_training_steps)
    optimizer = lr_scheduler.optimizer
    restarted = config(
        optimizer=optimizer, last_epoch=-1 if iteration is None else iteration - 1, base_lr=optimizer.lr
    )

    lr_scheduler.load_state_dict(restarted.state_dict())


def _get_lr_scheduler_path(path: str) -> str:
    return os.path.join(path, "lr_scheduler.pt")


def _save_lr_scheduler(path: str, lr_scheduler_container: LRSchedulerContainer) -> None:
    # the lr schedulers are the same on every rank
    run_rank_n(torch.save)(lr_scheduler_container.state_dict(), _get_lr_scheduler_path(path))


def _load_lr_scheduler(path: str, lr_scheduler_container: LRSchedulerContainer) -> None:
    lr_scheduler_container.load_state_dict(torch.load(_get_lr_scheduler_path(path), weights_only=False))
