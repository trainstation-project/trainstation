import json
import os

from trainstation.data import MegatronDataLoader
from trainstation.parallel import run_rank_n


def _save_dataloader(path: str, dataloader: MegatronDataLoader) -> None:
    # the state is the same on every rank, rank 0 writes it
    run_rank_n(_dump_state)(dataloader.state_dict(), _get_dataloader_path(path))


def _load_dataloader(path: str, dataloader: MegatronDataLoader) -> None:
    with open(_get_dataloader_path(path), "r") as f:
        dataloader.load_state_dict(json.load(f))


def _dump_state(state_dict: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(state_dict, f, indent=4)


def _get_dataloader_path(path: str) -> str:
    return os.path.join(path, "dataloader.json")
