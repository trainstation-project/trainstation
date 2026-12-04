import os
from concurrent.futures import Future

import torch.distributed.checkpoint as dcp
from torch.distributed import ProcessGroup

from trainstation.checkpointing.utils import _load_without_distributed
from trainstation.containers import ModelContainer
from trainstation.optimization import OptimizerContainer


def _save_model_optimizer(
    path: str, model_container: ModelContainer, optimizer_container: OptimizerContainer | None
) -> None:
    dcp.save(_get_state_dict(model_container, optimizer_container), checkpoint_id=_get_model_optimizer_path(path))


def _async_save_model_optimizer(
    path: str,
    model_container: ModelContainer,
    optimizer_container: OptimizerContainer | None,
    process_group: ProcessGroup,
) -> Future:
    """saves the model and the optimizer (if not None) in the background

    Returns:
        Future: completes when the checkpoint is saved
    """

    return dcp.async_save(
        _get_state_dict(model_container, optimizer_container),
        checkpoint_id=_get_model_optimizer_path(path),
        process_group=process_group,
    )


def _load_model_optimizer(
    path: str, model_container: ModelContainer, optimizer_container: OptimizerContainer | None
) -> None:
    dcp.load(_get_state_dict(model_container, optimizer_container), checkpoint_id=_get_model_optimizer_path(path))


def _load_unsharded_model_state_dict(path: str) -> dict:
    return _load_without_distributed(_get_model_optimizer_path(path), keys={"model"})["model"]


def _get_state_dict(model_container: ModelContainer, optimizer_container: OptimizerContainer | None) -> dict:
    state_dict = {"model": model_container}
    if optimizer_container is not None:
        state_dict["optimizer"] = optimizer_container

    return state_dict


def _get_model_optimizer_path(path: str) -> str:
    return os.path.join(path, "model_optimizer")
