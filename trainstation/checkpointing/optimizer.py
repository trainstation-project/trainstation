import os

import torch.distributed.checkpoint as dcp

from trainstation.optimization import OptimizerContainer


def _save_optimizer(path: str, optimizer_container: OptimizerContainer) -> None:
    dcp.save({"optimizer": optimizer_container}, checkpoint_id=_get_optimizer_path(path))


def _load_optimizer(path: str, optimizer_container: OptimizerContainer) -> None:
    dcp.load({"optimizer": optimizer_container}, checkpoint_id=_get_optimizer_path(path))


def _get_optimizer_path(path: str) -> str:
    return os.path.join(path, "optimizer")
