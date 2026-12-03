import json
import logging
import os
import random

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import yaml
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

from trainstation.accelerator import Accelerator
from trainstation.arguments import TrainingArgs, UnshardingArgs
from trainstation.checkpointing.lr_scheduler import _get_lr_scheduler_path, _LRSchedulerSaver, _resume_learning_rate
from trainstation.checkpointing.model import _get_model_path, _ModelSaver
from trainstation.checkpointing.model_optimizer import _get_model_optimizer_path, _ModelOptimizerSaver
from trainstation.checkpointing.optimizer import _get_optimizer_path, _OptimizerSaver
from trainstation.containers import ModelContainer
from trainstation.data import ResumableDataLoader
from trainstation.logging_utils import ExperimentsTracker, log_rank_0
from trainstation.modeling_utils import get_model_container
from trainstation.optimization import LRSchedulerContainer, OptimizerContainer
from trainstation.parallel import ProcessGroupManager, run_rank_n
from trainstation.utils import load_yaml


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

    if lr_scheduler_container is None:
        log_rank_0(logging.WARN, "lr_scheduler_container is not passed to save_checkpoint, it isn't saved")
    else:
        run_rank_n(torch.save)(
            _LRSchedulerSaver(lr_scheduler_container).state_dict(), _get_lr_scheduler_path(save_path)
        )

    accelerator = Accelerator.get_accelerator()

    rng_state = {
        "random_rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        # the CPU's RNG is the torch RNG
        "accelerator_rng_state": None if accelerator == Accelerator.cpu else Accelerator.get_rng_state(),
    }
    rng_state_path = _get_rng_state_path(save_path)
    os.makedirs(os.path.dirname(rng_state_path), exist_ok=True)
    torch.save(rng_state, rng_state_path)

    if train_dataloader is not None:
        dataloader_path = _get_dataloader_path(save_path)
        os.makedirs(os.path.dirname(dataloader_path), exist_ok=True)
        torch.save(train_dataloader.state_dict(), dataloader_path)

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

    if args.save_args.async_checkpointing:
        assert accelerator == Accelerator.cuda, "async checkpointing is only supported on CUDA"

        global _FUTURE, _ASYNC_PROCESS_GROUP
        if _ASYNC_PROCESS_GROUP is None:
            _ASYNC_PROCESS_GROUP = torch.distributed.new_group(backend="gloo")

        _FUTURE = dcp.async_save(
            {"state": _ModelOptimizerSaver(model_container, optimizer_container if save_optimizer else None)},
            checkpoint_id=_get_model_optimizer_path(save_path),
            process_group=_ASYNC_PROCESS_GROUP,
        )

        _FUTURE.add_done_callback(
            lambda _future: _mark_checkpoint_as_saved(args.save_args.save_path, iteration, asynchronous=True)
        )
    else:
        dcp.save({"state": _ModelSaver(model_container)}, checkpoint_id=_get_model_path(save_path))

        if save_optimizer:
            dcp.save(
                {"state": _OptimizerSaver(model_container, optimizer_container)},
                checkpoint_id=_get_optimizer_path(save_path),
            )

        torch.distributed.barrier()

        _mark_checkpoint_as_saved(args.save_args.save_path, iteration, asynchronous=False)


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
    args_from_checkpoint = TrainingArgs(**load_yaml(os.path.join(load_path, f"{_TRAINING_CONFIG_PREFIX}.yml")))

    log_rank_0(logging.INFO, f"loading checkpoint saved at {load_path}")

    if args_from_checkpoint.save_args.async_checkpointing:
        saver = _ModelOptimizerSaver(model_container, optimizer_container if load_args.load_optimizer else None)
        _dcp_load(saver, _get_model_optimizer_path(load_path))
    else:
        _dcp_load(_ModelSaver(model_container), _get_model_path(load_path))

        if load_args.load_optimizer:
            _dcp_load(_OptimizerSaver(model_container, optimizer_container), _get_optimizer_path(load_path))

    if load_args.load_lr_scheduler:
        _LRSchedulerSaver(lr_scheduler_container).load_state_dict(
            torch.load(_get_lr_scheduler_path(load_path), weights_only=False)
        )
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
        rng_state = torch.load(_get_rng_state_path(load_path), weights_only=False)
        random.setstate(rng_state["random_rng_state"])
        np.random.set_state(rng_state["np_rng_state"])
        torch.set_rng_state(rng_state["torch_rng_state"])

        if rng_state["accelerator_rng_state"] is not None:
            Accelerator.set_rng_state(rng_state["accelerator_rng_state"])

    if load_args.load_dataloader_state and train_dataloader is not None:
        train_dataloader.load_state_dict(torch.load(_get_dataloader_path(load_path), weights_only=False))

    experiments_tracker_json = None
    if load_args.load_experiments_tracker_state and os.path.exists(_get_experiments_tracker_path(load_path)):
        experiments_tracker_json = json.load(open(_get_experiments_tracker_path(load_path), "r"))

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

    async_checkpointing = args_from_checkpoint.save_args.async_checkpointing

    state = {}
    _load_state_dict(
        state,
        storage_reader=FileSystemReader(
            _get_model_optimizer_path(load_path) if async_checkpointing else _get_model_path(load_path)
        ),
        planner=_EmptyStateDictLoadPlanner(),
        no_dist=True,
    )

    state = state["state"]["model"] if async_checkpointing else state["state"]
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


def _dcp_load(saver: _ModelSaver | _OptimizerSaver | _ModelOptimizerSaver, checkpoint_id: str) -> None:
    # DCP loads in place into the tensors of the state dict
    state_dict = {"state": saver.state_dict()}
    dcp.load(state_dict, checkpoint_id=checkpoint_id)
    saver.load_state_dict(state_dict["state"])


def _dump_json(value: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(value, f, indent=4)


def _mark_checkpoint_as_saved(path: str, iteration: int, asynchronous: bool) -> None:
    run_rank_n(_dump_json)(
        {"latest_checkpointed_iteration": iteration}, _get_latest_checkpointed_iterations_path(path)
    )
    log_rank_0(logging.INFO, f"checkpoint saved {'asynchronously ' if asynchronous else ''}at {iteration}")


def _get_latest_checkpointed_iteration(path: str) -> int:
    with open(_get_latest_checkpointed_iterations_path(path), "r") as f:
        return json.load(f)["latest_checkpointed_iteration"]


def _get_checkpoint_tag(iteration: int) -> str:
    return f"global_step{iteration}"


def _get_base_path(path: str, iteration: int) -> str:
    return os.path.join(path, _get_checkpoint_tag(iteration))


def _get_dataloader_path(path: str) -> str:
    return os.path.join(path, "dataloader", f"dataloader-{ProcessGroupManager.get_data_parallel_rank()}.pt")


def _get_rng_state_path(path: str) -> str:
    return os.path.join(path, "rng_state", f"rng_state-{ProcessGroupManager.get_global_rank()}.pt")


def _get_latest_checkpointed_iterations_path(path: str) -> str:
    return os.path.join(path, "latest_checkpointed_iteration.json")


def _get_experiments_tracker_path(path: str) -> str:
    return os.path.join(path, "experiments_tracker.json")


def _get_metadata_path(path: str) -> str:
    return os.path.join(path, "metadata.json")
