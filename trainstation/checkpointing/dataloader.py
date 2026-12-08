import json
import logging
import os

from trainstation.data import MegatronDataLoader
from trainstation.logging_utils import log_rank_0
from trainstation.parallel import run_rank_n


def _save_dataloader(path: str, dataloader: MegatronDataLoader) -> None:
    # the state is the same on every rank, rank 0 writes it
    run_rank_n(_dump_state)(dataloader.state_dict(), _get_dataloader_path(path))


def _load_dataloader(path: str, dataloader: MegatronDataLoader, metadata: dict) -> None:
    dataloader_path = _get_dataloader_path(path)

    if os.path.exists(dataloader_path):
        with open(dataloader_path, "r") as f:
            state_dict = json.load(f)
    else:
        # saved before the dataloader had a state, the position is in the metadata and the index can't be checked
        log_rank_0(
            logging.WARN,
            "the checkpoint has no dataloader state, resuming from the consumed samples in its metadata without "
            "checking the sample index",
        )
        state_dict = {**dataloader.state_dict(), "consumed_samples": metadata["consumed_samples"]}

    dataloader.load_state_dict(state_dict)


def _dump_state(state_dict: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(state_dict, f, indent=4)


def _get_dataloader_path(path: str) -> str:
    return os.path.join(path, "dataloader.json")
