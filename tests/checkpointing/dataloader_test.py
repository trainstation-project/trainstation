import os

import torch

from trainstation.checkpointing.dataloader import _load_dataloader, _save_dataloader
from trainstation.data import MegatronDataLoader


class _IndexDataset(torch.utils.data.Dataset):
    unique_description_hash = "index"

    def __len__(self) -> int:
        return 20

    def __getitem__(self, idx: int) -> dict:
        return {"text": torch.tensor([idx])}


def _dataloader() -> MegatronDataLoader:
    return MegatronDataLoader(
        _IndexDataset(), micro_batch_size=2, num_replicas=1, rank=0, num_workers=0, pin_memory=False
    )


def test_dataloader_round_trip(tmp_path) -> None:
    dataloader = _dataloader()
    next(dataloader)
    _save_dataloader(str(tmp_path), dataloader)

    # one file for all the ranks
    assert os.listdir(tmp_path) == ["dataloader.json"]

    resumed = _dataloader()
    _load_dataloader(str(tmp_path), resumed, metadata={})
    assert next(resumed)["text"].flatten().tolist() == [2, 3]


def test_dataloader_resumes_from_the_metadata_of_an_older_checkpoint(tmp_path) -> None:
    # checkpoints saved before the dataloader state kept the position in the metadata
    resumed = _dataloader()
    _load_dataloader(str(tmp_path), resumed, metadata={"consumed_samples": 4})

    assert next(resumed)["text"].flatten().tolist() == [4, 5]
