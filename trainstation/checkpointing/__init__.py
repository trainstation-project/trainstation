import json
import logging
import os
import time

import torch
import torch.nn as nn
import yaml

from trainstation.accelerator import Accelerator
from trainstation.arguments import TrainingArgs, UnshardingArgs
from trainstation.checkpointing.dataloader import _load_dataloader, _save_dataloader
from trainstation.checkpointing.lr_scheduler import _load_lr_scheduler, _resume_learning_rate, _save_lr_scheduler
from trainstation.checkpointing.model_optimizer import (
    _async_save_model_optimizer,
    _load_model_optimizer,
    _load_unsharded_model_state_dict,
    _save_model_optimizer,
)
from trainstation.checkpointing.rng_state import _load_rng_state, _save_rng_state
from trainstation.containers import ModelContainer
from trainstation.data import ResumableDataLoader
from trainstation.logging_utils import ExperimentsTracker, log_rank_0
from trainstation.modeling_utils import get_model_container
from trainstation.optimization import OptimizerContainer
from trainstation.optimization.lr_scheduler import LRSchedulerContainer
from trainstation.parallel import ProcessGroupManager, run_rank_n
from trainstation.utils import GarbageCollection, load_yaml


_TRAINING_CONFIG_PREFIX = "training_config"
_KILLSWITCH = "KILLSWITCH"
_FUTURE = None
_ASYNC_PROCESS_GROUP = None


def ensure_last_checkpoint_is_saved() -> None:
    """waits for the last async checkpoint to finish saving"""

    if _FUTURE is not None:
        _FUTURE.result()


def save_checkpoint(
    args: TrainingArgs,
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer | None,
    lr_scheduler_container: LRSchedulerContainer | None,
    train_dataloader: ResumableDataLoader | None,
    experiments_tracker: ExperimentsTracker | None,
    iteration: int,
    metadata: dict | None = None,
) -> None:
    """save checkpoint during training

    Args:
        args (TrainingArgs): arguments for training
        model_container (ModelContainer): models to save
        optimizer_container (OptimizerContainer | None): optimizers to save
        lr_scheduler_container (LRSchedulerContainer | None): learning rate schedulers to save
        train_dataloader (ResumableDataLoader | None): train dataloader to save, pretraining resumes the dataloader
            from the consumed samples in the metadata instead
        experiments_tracker (ExperimentsTracker | None): experiment tracker to save
        iteration (int): current iteration
        metadata (dict | None): extra stuff to store. Defaults to None.
    """

    save_path = _get_base_path(args.save_args.save_path, iteration)
    os.makedirs(save_path, exist_ok=True)

    ensure_last_checkpoint_is_saved()

    # includes the time to save the LR scheduler, the RNG states etc
    start_time = time.perf_counter()

    if lr_scheduler_container is None:
        log_rank_0(logging.WARN, "lr_scheduler_container is not passed to save_checkpoint, it isn't saved")
    else:
        _save_lr_scheduler(save_path, lr_scheduler_container)

    accelerator = Accelerator.get_accelerator()

    _save_rng_state(save_path)

    if train_dataloader is not None:
        _save_dataloader(save_path, train_dataloader)

    if experiments_tracker is not None:
        run_rank_n(_dump_json)(experiments_tracker.state_dict(), _get_experiments_tracker_path(save_path))

    metadata = {} if metadata is None else dict(metadata)
    metadata["accelerator"] = accelerator.value
    metadata["world_size"] = ProcessGroupManager.get_world_size()
    run_rank_n(_dump_json)(metadata, _get_metadata_path(save_path))

    save_args(args, save_path)

    save_optimizer = args.save_args.save_optimizer
    if save_optimizer and optimizer_container is None:
        log_rank_0(
            logging.WARN,
            "optimizer_container is not passed to save_checkpoint but save_optimizer is set to True, the optimizer "
            "isn't saved",
        )
        save_optimizer = False

    # the sync and the async saves write the same checkpoint (the model and the optimizer in a single DCP checkpoint)
    if args.save_args.async_checkpointing:
        assert accelerator == Accelerator.cuda, "async checkpointing is only supported on CUDA"

        global _FUTURE, _ASYNC_PROCESS_GROUP
        if _ASYNC_PROCESS_GROUP is None:
            _ASYNC_PROCESS_GROUP = torch.distributed.new_group(backend="gloo")

        # like torchtitan, the garbage is collected before the async save copies the state dict to the CPU and after
        GarbageCollection.collect("garbage collection before the async checkpoint")

        _FUTURE = _async_save_model_optimizer(
            save_path,
            model_container,
            optimizer_container if save_optimizer else None,
            process_group=_ASYNC_PROCESS_GROUP,
        )

        GarbageCollection.collect("garbage collection after the async checkpoint")
        log_rank_0(
            logging.INFO,
            f"training blocked for {time.perf_counter() - start_time:.2f} seconds by the async checkpoint at "
            f"{iteration}",
        )

        _FUTURE.add_done_callback(
            lambda _future: _mark_checkpoint_as_saved(
                args.save_args.save_path, iteration, start_time=start_time, asynchronous=True
            )
        )
    else:
        _save_model_optimizer(save_path, model_container, optimizer_container if save_optimizer else None)
        torch.distributed.barrier()

        GarbageCollection.collect("garbage collection after the checkpoint")
        _mark_checkpoint_as_saved(args.save_args.save_path, iteration, start_time=start_time, asynchronous=False)


def killswitch_exists(save_path: str) -> bool:
    exists = torch.tensor(
        os.path.exists(os.path.join(save_path, _KILLSWITCH)), device=Accelerator.get_current_device()
    )

    torch.distributed.all_reduce(exists, op=torch.distributed.ReduceOp.MAX)

    return exists.item()


def load_checkpoint_for_training(
    args: TrainingArgs,
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer,
    lr_scheduler_container: LRSchedulerContainer,
    train_dataloader: ResumableDataLoader | None,
) -> tuple[int, dict, dict | None]:
    """load checkpoint for training

    Args:
        args (TrainingArgs): arguments for training
        model_container (ModelContainer): models to load
        optimizer_container (OptimizerContainer): optimizers to load
        lr_scheduler_container (LRSchedulerContainer): learning rate schedulers to load
        train_dataloader (ResumableDataLoader | None): train dataloader to load, pretraining resumes the dataloader
            from the consumed samples in the metadata instead

    Returns:
        tuple[int, dict, dict | None]: checkpointed iteration, metadata, experiments_tracker state dict
    """

    load_args = args.load_args

    iteration = load_args.iteration
    if iteration is None:
        iteration = _get_latest_checkpointed_iteration(load_args.load_path)

    load_path = _get_base_path(load_args.load_path, iteration)
    log_rank_0(logging.INFO, f"loading checkpoint saved at {load_path}")

    start_time = time.perf_counter()

    _load_model_optimizer(load_path, model_container, optimizer_container if load_args.load_optimizer else None)

    # without the optimizer's state, the state starts from the loaded model (like the radii of AdamHyperball)
    if not load_args.load_optimizer:
        optimizer_container.reset_parameters()

    if load_args.load_lr_scheduler:
        _load_lr_scheduler(load_path, lr_scheduler_container)
    elif load_args.resume_learning_rate:
        for optimizer, lr_scheduler in zip(optimizer_container, lr_scheduler_container):
            _resume_learning_rate(
                args,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                iteration=iteration if load_args.load_starting_iteration else None,
            )

    metadata = json.load(open(_get_metadata_path(load_path), "r"))
    world_size = ProcessGroupManager.get_world_size()

    if load_args.load_rng_state and metadata["world_size"] != world_size:
        log_rank_0(
            logging.WARN,
            f"the checkpoint was saved on {metadata['world_size']} ranks and is loaded on {world_size} ranks, the RNG "
            "states aren't loaded",
        )
    elif load_args.load_rng_state:
        _load_rng_state(load_path)

    if load_args.load_dataloader_state and train_dataloader is not None:
        _load_dataloader(load_path, train_dataloader)

    experiments_tracker_json = None
    if load_args.load_experiments_tracker_state and os.path.exists(_get_experiments_tracker_path(load_path)):
        experiments_tracker_json = json.load(open(_get_experiments_tracker_path(load_path), "r"))

    GarbageCollection.collect("garbage collection after loading the checkpoint")
    log_rank_0(logging.INFO, f"checkpoint loaded in {time.perf_counter() - start_time:.2f} seconds")

    if not load_args.load_starting_iteration:
        iteration = 0

    return iteration, metadata, experiments_tracker_json


def load_checkpoint_and_unshard(args: UnshardingArgs) -> tuple[nn.Module, TrainingArgs, dict]:
    """loads the sharded model of a checkpoint on a single process (on the CPU)

    Args:
        args (UnshardingArgs): arguments

    Returns:
        tuple[nn.Module, TrainingArgs, dict]: model, training args of the checkpoint and the model's state dict
    """

    iteration = args.load_args.iteration
    if iteration is None:
        iteration = _get_latest_checkpointed_iteration(args.load_args.load_path)

    load_path = _get_base_path(args.load_args.load_path, iteration)
    log_rank_0(logging.INFO, f"loading checkpoint saved at {load_path}")

    args_from_checkpoint = TrainingArgs(**load_yaml(os.path.join(load_path, f"{_TRAINING_CONFIG_PREFIX}.yml")))

    # materialized on the CPU (the non persistent buffers aren't in the checkpoint)
    with args_from_checkpoint.model_args.temporary_argument_value("efficient_initialization", False):
        model = get_model_container(args_from_checkpoint)[0]

    state = _load_unsharded_model_state_dict(load_path)
    model.load_state_dict(state)

    return model, args_from_checkpoint, state


@run_rank_n
def save_args(args: TrainingArgs, save_path: str) -> None:
    """saves training args as a yaml

    Args:
        args (TrainingArgs): arguments for training
        save_path (str): save location on disk
    """

    with open(os.path.join(save_path, f"{_TRAINING_CONFIG_PREFIX}.yml"), "w") as f:
        yaml.dump(args.to_dict(), f, indent=2)


def _dump_json(value: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(value, f, indent=4)


def _mark_checkpoint_as_saved(path: str, iteration: int, start_time: float, asynchronous: bool) -> None:
    run_rank_n(_dump_json)(
        {"latest_checkpointed_iteration": iteration}, _get_latest_checkpointed_iterations_path(path)
    )
    log_rank_0(
        logging.INFO,
        f"checkpoint saved {'asynchronously ' if asynchronous else ''}at {iteration} in "
        f"{time.perf_counter() - start_time:.2f} seconds",
    )


def _get_latest_checkpointed_iteration(path: str) -> int:
    with open(_get_latest_checkpointed_iterations_path(path), "r") as f:
        return json.load(f)["latest_checkpointed_iteration"]


def _get_checkpoint_tag(iteration: int) -> str:
    return f"global_step{iteration}"


def _get_base_path(path: str, iteration: int) -> str:
    return os.path.join(path, _get_checkpoint_tag(iteration))


def _get_latest_checkpointed_iterations_path(path: str) -> str:
    return os.path.join(path, "latest_checkpointed_iteration.json")


def _get_experiments_tracker_path(path: str) -> str:
    return os.path.join(path, "experiments_tracker.json")


def _get_metadata_path(path: str) -> str:
    return os.path.join(path, "metadata.json")
