from enum import Enum

import numpy as np

from trainstation.data.megatron.dataset.utils.helpers import build_blending_indices, build_sample_idx


MSC_PREFIX = "msc://"


class Split(Enum):
    train = 0
    valid = 1
    test = 2


def build_blending_indices(
    dataset_index: np.ndarray, dataset_sample_index: np.ndarray, weights: list[float], num_datasets: int, size: int
) -> None:
    helpers.build_blending_indices(dataset_index, dataset_sample_index, weights, num_datasets, size)


def build_sample_idx(
    sizes: np.ndarray, doc_idx: np.ndarray, sequence_length: int, num_epochs: int, tokens_per_epoch: int
) -> np.ndarray:
    # the sizes of a memory mapped index can be misaligned, the helpers read aligned contiguous arrays (copied if not)
    sizes = np.require(sizes, dtype=np.int32, requirements=["C", "A"])
    doc_idx = np.require(doc_idx, dtype=np.int64, requirements=["C", "A"])
    return helpers.build_sample_idx(sizes, doc_idx, sequence_length, num_epochs, tokens_per_epoch)


def normalize(weights: list[float]) -> list[float]:
    w = np.array(weights, dtype=np.float64)
    w_sum = np.sum(w)
    w = (w / w_sum).tolist()
    return w
