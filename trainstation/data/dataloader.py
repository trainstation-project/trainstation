from __future__ import annotations

import logging
from collections.abc import Iterator

from torch.utils.data import DataLoader

from trainstation.data.megatron import BlendedDataset, ConcatenatedDataset, GPTDataset, MegatronBatchSampler
from trainstation.logging_utils import log_rank_0


# 1: one global consumed_samples plus the fingerprint of the sample index
_STATE_VERSION = 1


def _get_index_fingerprint(dataset: BlendedDataset | ConcatenatedDataset | GPTDataset) -> str:
    """identifies the sample order by the cache hash of each built index

    Args:
        dataset (BlendedDataset | ConcatenatedDataset | GPTDataset): the dataset

    Returns:
        str: the fingerprint
    """

    # the parts of a ConcatenatedDataset are Subsets of GPTDatasets, it has no hash of its own
    if isinstance(dataset, ConcatenatedDataset):
        return ",".join(subset.dataset.unique_description_hash for subset in dataset.datasets)

    return dataset.unique_description_hash


class MegatronDataLoader:
    """iterates over a Megatron dataset in lm-engine's sample order and saves its position for resuming

    The position is the number of samples consumed by all the data parallel ranks, it is counted when a batch is
    handed to the trainer (not when the workers prefetch it), so a checkpoint resumes at the next unseen batch. It is
    the same on every rank, so a run can resume with a different data parallel world size.

    Args:
        dataset (BlendedDataset | ConcatenatedDataset | GPTDataset): the dataset
        micro_batch_size (int): samples in a batch of this rank
        num_replicas (int): data parallel world size
        rank (int): data parallel rank
        num_workers (int): number of worker processes of the torch DataLoader
        pin_memory (bool): whether to pin the memory of the batches
    """

    def __init__(
        self,
        dataset: BlendedDataset | ConcatenatedDataset | GPTDataset,
        micro_batch_size: int,
        num_replicas: int,
        rank: int,
        num_workers: int,
        pin_memory: bool,
    ) -> MegatronDataLoader:
        self.dataset = dataset
        self.micro_batch_size = micro_batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.samples_per_global_batch = micro_batch_size * num_replicas
        self.index_fingerprint = _get_index_fingerprint(dataset)
        self.consumed_samples = 0
        self._iterator: Iterator[dict] | None = None

    def _batches(self) -> Iterator[dict]:
        dataloader = DataLoader(
            self.dataset,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(self.dataset),
                consumed_samples=self.consumed_samples,
                micro_batch_size=self.micro_batch_size,
                num_replicas=self.num_replicas,
                rank=self.rank,
            ),
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

        for batch in dataloader:
            self.consumed_samples += self.samples_per_global_batch
            yield batch

    def __iter__(self) -> MegatronDataLoader:
        return self

    def __next__(self) -> dict:
        # the torch DataLoader is created on the first batch, after the checkpoint is loaded
        if self._iterator is None:
            self._iterator = self._batches()

        return next(self._iterator)

    def state_dict(self) -> dict:
        return {
            "version": _STATE_VERSION,
            "consumed_samples": self.consumed_samples,
            "index_fingerprint": self.index_fingerprint,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if state_dict.get("version") != _STATE_VERSION:
            raise ValueError(f"unsupported MegatronDataLoader state version ({state_dict.get('version')})")

        # e.g. num_training_steps or the global batch size changed the number of samples, which reshuffles the index:
        # consumed_samples then points into a new sample order, so some data repeats and some is skipped
        if state_dict["index_fingerprint"] != self.index_fingerprint:
            log_rank_0(
                logging.WARN,
                "the sample index differs from the checkpoint's (the data paths, the split, the seed or the number "
                f"of samples changed), resuming at sample {state_dict['consumed_samples']} follows a different "
                "sample order",
            )

        self.close()
        self.consumed_samples = state_dict["consumed_samples"]

    def close(self) -> None:
        # dropping the generator releases the torch DataLoader and its worker processes
        self._iterator = None
