import os

import torch

from trainstation.data import ResumableDataLoader
from trainstation.parallel import ProcessGroupManager


def _save_dataloader(path: str, dataloader: ResumableDataLoader) -> None:
    dataloader_path = _get_dataloader_path(path)
    os.makedirs(os.path.dirname(dataloader_path), exist_ok=True)
    torch.save(dataloader.state_dict(), dataloader_path)


def _load_dataloader(path: str, dataloader: ResumableDataLoader) -> None:
    dataloader.load_state_dict(torch.load(_get_dataloader_path(path), weights_only=False))


def _get_dataloader_path(path: str) -> str:
    return os.path.join(path, "dataloader", f"dataloader-{ProcessGroupManager.get_data_parallel_rank()}.pt")
