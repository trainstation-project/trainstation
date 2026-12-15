import json
import os

from trainstation.data import MegatronDataLoader
from trainstation.parallel import run_rank_n


@run_rank_n
def _save_dataloader(path: str, dataloader: MegatronDataLoader) -> None:
    with open(_get_dataloader_path(path), "w") as f:
        json.dump(dataloader.state_dict(), f, indent=4)


def _load_dataloader(path: str, dataloader: MegatronDataLoader) -> None:
    with open(_get_dataloader_path(path), "r") as f:
        dataloader.load_state_dict(json.load(f))


def _get_dataloader_path(path: str) -> str:
    return os.path.join(path, "dataloader.json")
