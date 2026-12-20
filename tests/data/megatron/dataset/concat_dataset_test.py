import numpy as np
import pytest

from trainstation.data.megatron import ConcatDataset


class _Dataset:
    """samples are their index plus an offset, so a sample shows which dataset it came from"""

    def __init__(self, num_samples: int, offset: int) -> None:
        self.num_samples = num_samples
        self.offset = offset
        self.unique_identifiers = {"num_samples": num_samples, "offset": offset}

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        assert 0 <= idx < self.num_samples
        return {"text": np.array([self.offset + idx])}


def test_concat_dataset_reads_the_datasets_one_after_the_other() -> None:
    dataset = ConcatDataset([_Dataset(2, 0), _Dataset(1, 100), _Dataset(3, 200)], names=["a", "b", "c"])

    assert len(dataset) == 6
    samples = [dataset[i] for i in range(len(dataset))]
    assert [sample["dataset_id"] for sample in samples] == [0, 0, 1, 2, 2, 2]
    assert [sample["text"].item() for sample in samples] == [0, 1, 100, 200, 201, 202]

    with pytest.raises(IndexError):
        dataset[6]


def test_concat_dataset_is_identified_by_its_datasets() -> None:
    a, b = _Dataset(2, 0), _Dataset(1, 100)

    assert (
        ConcatDataset([a, b], ["a", "b"]).unique_description_hash
        == ConcatDataset([a, b], ["a", "b"]).unique_description_hash
    )
    assert (
        ConcatDataset([a, b], ["a", "b"]).unique_description_hash
        != ConcatDataset([b, a], ["b", "a"]).unique_description_hash
    )


def test_concat_dataset_needs_samples_in_every_dataset() -> None:
    with pytest.raises(AssertionError, match="b has no sample"):
        ConcatDataset([_Dataset(2, 0), _Dataset(0, 100)], names=["a", "b"])
