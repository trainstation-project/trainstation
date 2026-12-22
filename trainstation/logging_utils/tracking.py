from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING, Iterable

import torch
from torch.distributed.tensor import DTensor

from trainstation.logging_utils.metrics_tracking import MetricsTrackingDict
from trainstation.packages import is_wandb_available
from trainstation.parallel import is_tracking_rank


if TYPE_CHECKING:
    from trainstation.config_utils import BaseArgs


if is_wandb_available():
    import wandb


# track the Slurm job in W&B per run
_JOB_ID = os.getenv("SLURM_JOB_ID")


def get_git_info() -> dict:
    """the commit and branch of the code that runs and whether it has uncommitted changes, empty without git or
    outside a checkout"""

    # one git call: the commit and branch are headers (# branch.oid, # branch.head) and every changed file is a line,
    # untracked files (like the config a sweep trial writes into its checkout) aren't changes of the code
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain=v2", "--branch", "--untracked-files=no"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return {}

    headers = {}
    changes = []
    for line in status.splitlines():
        if line.startswith("# "):
            key, _, value = line[2:].partition(" ")
            headers[key] = value
        else:
            changes.append(line)

    return {
        "trainstation_commit": headers["branch.oid"],
        # (detached) for a checkout of a commit
        "trainstation_branch": headers["branch.head"],
        "trainstation_modified": len(changes) > 0,
    }


class ExperimentsTracker:
    """experiments tracker for training"""

    def __init__(
        self,
        wandb_args: BaseArgs | None,
        checkpoint_metadata: dict,
    ) -> ExperimentsTracker:
        self.is_tracking_rank = is_tracking_rank()
        self.tracking_enabled = wandb_args is not None

        if not self.is_tracking_rank or not self.tracking_enabled:
            return

        kwargs = wandb_args.to_dict() if checkpoint_metadata is None else checkpoint_metadata
        resume = None if checkpoint_metadata is None else "auto"

        wandb.init(resume=resume, **kwargs)

        # this is for a custom step, we can't use the wandb step
        # since it doesn't allow time travel to the past
        wandb.define_metric("iteration", hidden=True)
        if _JOB_ID is not None:
            wandb.define_metric("job_id", step_metric="iteration", step_sync=True)

        wandb.define_metric("train/*", step_metric="iteration", step_sync=True)
        wandb.define_metric("val/*", step_metric="iteration", step_sync=True)

    def log_args(self, args: BaseArgs, **extra_metadata) -> None:
        """log args

        Args:
            args (BaseArgs): pydantic object
        """

        if not self.is_tracking_rank:
            return

        if self.tracking_enabled:
            args: dict = args.to_dict()

            for k, v in get_git_info().items():
                args.setdefault(k, v)

            for k, v in extra_metadata.items():
                if k in args:
                    raise ValueError(f"duplicate key ({k})")
                args[k] = v

            wandb.config.update(args, allow_val_change=True)

    def track(self, values: dict, step: int | None = None, context: str | None = None) -> None:
        """main tracking method

        Args:
            value (Any): value of the object to track
            step (int, optional): current step, auto-incremented if None. Defaults to None.
            context (str, optional): context for tracking. Defaults to None.
        """

        if not self.tracking_enabled:
            return

        if context is not None:
            values = {f"{context}/{k}": v for k, v in values.items()}

        # this is for a custom step, we can't use the wandb step
        # since it doesn't allow time travel to the past
        values["iteration"] = step
        if _JOB_ID is not None:
            values["job_id"] = _JOB_ID

        if self.is_tracking_rank:
            wandb.log(values)

    def finish(self) -> None:
        if self.tracking_enabled and self.is_tracking_rank:
            wandb.finish()

    def state_dict(self) -> dict:
        if not self.is_tracking_rank:
            return

        state_dict = {}
        if self.tracking_enabled:
            state_dict = {
                "id": wandb.run.id,
                "name": wandb.run.name,
                "tags": wandb.run.tags,
                "group": wandb.run.group,
                "notes": wandb.run.notes,
                "entity": wandb.run.entity,
                "project": wandb.run.project,
            }

        return state_dict


@torch.no_grad()
def get_statistics_from_tensors(tensors: Iterable[tuple[str, DTensor]], prefix: str) -> MetricsTrackingDict:
    total_norm = 0
    metrics_tracker = MetricsTrackingDict({})

    for name, tensor in tensors:
        norm = 0 if tensor is None else tensor.norm().full_tensor()
        metrics_tracker[f"{prefix}-norm/{name}"] = norm
        total_norm += norm**2

    metrics_tracker[f"{prefix}-norm/total"] = total_norm**0.5

    return metrics_tracker
