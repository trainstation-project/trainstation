import pytest
import torch

from trainstation.data import MegatronDataLoader


class _IndexDataset(torch.utils.data.Dataset):
    """returns the sample index, so a batch shows which samples a rank read"""

    def __init__(self, num_samples: int, unique_description_hash: str = "index") -> None:
        self.num_samples = num_samples
        self.unique_description_hash = unique_description_hash

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        return {"text": torch.tensor([idx])}


def _dataloader(
    dataset: _IndexDataset, num_replicas: int = 1, rank: int = 0, num_workers: int = 0, pad_last: bool = False
) -> MegatronDataLoader:
    return MegatronDataLoader(
        dataset,
        micro_batch_size=2,
        num_replicas=num_replicas,
        rank=rank,
        num_workers=num_workers,
        pin_memory=False,
        pad_last=pad_last,
    )


def _next_samples(dataloader: MegatronDataLoader) -> list[int]:
    return next(dataloader)["text"].flatten().tolist()


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dataloader_resumes_at_next_batch(num_workers: int) -> None:
    dataset = _IndexDataset(20)
    dataloader = _dataloader(dataset, num_workers=num_workers)

    assert _next_samples(dataloader) == [0, 1]
    assert _next_samples(dataloader) == [2, 3]

    # the workers have prefetched more batches, only the batches handed out are counted
    state_dict = dataloader.state_dict()
    assert state_dict["consumed_samples"] == 4
    assert _next_samples(dataloader) == [4, 5]
    del dataloader

    resumed = _dataloader(dataset, num_workers=num_workers)
    resumed.load_state_dict(state_dict)
    assert _next_samples(resumed) == [4, 5]


def test_dataloader_state_is_global() -> None:
    dataset = _IndexDataset(40)
    ranks = [_dataloader(dataset, num_replicas=2, rank=rank) for rank in range(2)]

    assert [_next_samples(dataloader) for dataloader in ranks] == [[0, 1], [2, 3]]
    assert ranks[0].state_dict() == ranks[1].state_dict()
    assert ranks[0].state_dict()["consumed_samples"] == 4


def test_dataloader_resumes_with_a_different_data_parallel_world_size() -> None:
    dataset = _IndexDataset(40)
    dataloader = _dataloader(dataset, num_replicas=2, rank=0)
    next(dataloader)
    state_dict = dataloader.state_dict()

    # 4 ranks continue after the 4 samples consumed by 2 ranks
    resumed = [_dataloader(dataset, num_replicas=4, rank=rank) for rank in range(4)]
    for dataloader in resumed:
        dataloader.load_state_dict(state_dict)

    assert [_next_samples(dataloader) for dataloader in resumed] == [[4, 5], [6, 7], [8, 9], [10, 11]]


def test_dataloader_load_restarts_a_started_iterator() -> None:
    dataloader = _dataloader(_IndexDataset(20))
    state_dict = dataloader.state_dict()

    next(dataloader)
    next(dataloader)
    dataloader.load_state_dict(state_dict)

    assert _next_samples(dataloader) == [0, 1]


def test_dataloader_warns_when_the_index_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = []
    monkeypatch.setattr("trainstation.data.megatron.dataloader.log_rank_0", lambda level, msg: messages.append(msg))

    state_dict = _dataloader(_IndexDataset(20, unique_description_hash="old")).state_dict()
    _dataloader(_IndexDataset(20, unique_description_hash="new")).load_state_dict(state_dict)

    assert len(messages) == 1
    assert "follows a different sample order" in messages[0]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dataloader_pad_last_reads_every_sample_once(num_workers: int) -> None:
    # 11 samples on 3 ranks of 2: the last global batch has 5 samples, rank 2 gets 1 sample and 1 padding
    dataset = _IndexDataset(11)
    ranks = [
        _dataloader(dataset, num_replicas=3, rank=rank, num_workers=num_workers, pad_last=True) for rank in range(3)
    ]

    samples = []
    for dataloader in ranks:
        batches = list(dataloader)
        # every rank runs the same number of batches
        assert len(batches) == 2

        for batch in batches:
            assert batch["is_padding"].shape == (2,)
            samples += batch["text"].flatten()[~batch["is_padding"]].tolist()

    assert sorted(samples) == list(range(11))


def test_dataloader_without_pad_last_has_no_padding_mask() -> None:
    assert "is_padding" not in next(_dataloader(_IndexDataset(4)))
