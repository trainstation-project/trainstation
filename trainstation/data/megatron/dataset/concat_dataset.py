from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import numpy as np
import torch

from trainstation.data.megatron.dataset.gpt_dataset import GPTDataset


class ConcatDataset(torch.utils.data.Dataset):
    """the samples of every dataset one after the other (for an evaluation, which reads them all), every sample has
    the index of its dataset in `dataset_id`, so the metrics can be computed per dataset

    Args:
        datasets (list[GPTDataset]): the datasets, in order
        names (list[str]): name of every dataset, for the errors
    """

    def __init__(self, datasets: list[GPTDataset], names: list[str]) -> ConcatDataset:
        assert len(datasets) > 0, "no dataset to concatenate"
        assert len(datasets) == len(names)
        assert len(datasets) < np.iinfo(np.int16).max

        for dataset, name in zip(datasets, names):
            assert len(dataset) > 0, f"{name} has no sample, it has fewer tokens than a sequence"

        self.datasets = datasets
        # the first sample of every dataset, and the number of samples
        self.offsets = np.cumsum([0] + [len(dataset) for dataset in datasets])

        unique_identifiers = OrderedDict()
        unique_identifiers["class"] = type(self).__name__
        unique_identifiers["datasets"] = [dataset.unique_identifiers for dataset in datasets]

        self.unique_description = json.dumps(unique_identifiers, indent=4)
        self.unique_description_hash = hashlib.md5(self.unique_description.encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, idx: int) -> dict[str, int | np.ndarray]:
        if not 0 <= idx < len(self):
            raise IndexError(f"sample {idx} of a dataset of {len(self)} samples")

        dataset_id = int(np.searchsorted(self.offsets, idx, side="right")) - 1
        return {"dataset_id": dataset_id, **self.datasets[dataset_id][idx - int(self.offsets[dataset_id])]}
