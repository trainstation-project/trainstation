from __future__ import annotations

import logging
from collections.abc import Iterator

import torch
from torch.utils.data import DataLoader

from trainstation.data.megatron.dataset import BlendedDataset, GPTDataset
from trainstation.data.megatron.sampler import MegatronBatchSampler
from trainstation.logging_utils import log_rank_0


class MegatronDataLoader:
    """iterates over a Megatron dataset in lm-engine's sample order and saves its position for resuming

    The position is the number of samples consumed by all the data parallel ranks, it is counted when a batch is
    handed to the trainer (not when the workers prefetch it), so a checkpoint resumes at the next unseen batch. It is
    the same on every rank, so a run can resume with a different data parallel world size.

    Args:
        dataset (BlendedDataset | GPTDataset): the dataset
        micro_batch_size (int): samples in a batch of this rank
        num_replicas (int): data parallel world size
        rank (int): data parallel rank
        num_workers (int): number of worker processes of the torch DataLoader
        pin_memory (bool): whether to pin the memory of the batches
        pad_last (bool, optional): read every sample by padding the last partial global batch (for evaluation),
            every batch then has an `is_padding` boolean tensor of shape (micro_batch_size,) marking the padded
            samples, they must not count in the metrics. Defaults to False, the last partial batch is dropped.
    """

    def __init__(
        self,
        dataset: BlendedDataset | GPTDataset,
        micro_batch_size: int,
        num_replicas: int,
        rank: int,
        num_workers: int,
        pin_memory: bool,
        pad_last: bool = False,
    ) -> MegatronDataLoader:
        self.dataset = dataset
        self.micro_batch_size = micro_batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.pad_last = pad_last

        self.samples_per_global_batch = micro_batch_size * num_replicas
        self.index_fingerprint = dataset.unique_description_hash
        self.consumed_samples = 0
        self._iterator = self._get_iterator()

    def __iter__(self) -> MegatronDataLoader:
        return self

    def __next__(self) -> dict:
        # counted when the batch is handed out, not when the workers prefetch it
        batch = next(self._iterator)

        if self.pad_last:
            # this rank reads the samples from `first_sample`, the ones past the end of the dataset are padding
            first_sample = self.consumed_samples + self.rank * self.micro_batch_size
            num_samples = min(max(len(self.dataset) - first_sample, 0), self.micro_batch_size)
            batch["is_padding"] = torch.arange(self.micro_batch_size) >= num_samples

        self.consumed_samples += self.samples_per_global_batch

        return batch

    def reset(self) -> None:
        """restarts at the first sample, an evaluation reads all of its dataset every time"""

        self.consumed_samples = 0
        self._iterator = self._get_iterator()

    def state_dict(self) -> dict:
        return {
            "consumed_samples": self.consumed_samples,
            "index_fingerprint": self.index_fingerprint,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        # e.g. num_training_steps or the global batch size changed the number of samples, which reshuffles the index:
        # consumed_samples then points into a new sample order, so some data repeats and some is skipped
        if state_dict["index_fingerprint"] != self.index_fingerprint:
            log_rank_0(
                logging.WARN,
                "the sample index differs from the checkpoint's (the data paths, the seed or the number "
                f"of samples changed), resuming at sample {state_dict['consumed_samples']} follows a different "
                "sample order",
            )

        self.consumed_samples = state_dict["consumed_samples"]
        # a new torch DataLoader starts at the loaded position, dropping the old iterator shuts down its workers
        self._iterator = self._get_iterator()

    def _get_iterator(self) -> Iterator[dict]:
        dataloader = DataLoader(
            self.dataset,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(self.dataset),
                consumed_samples=self.consumed_samples,
                micro_batch_size=self.micro_batch_size,
                num_replicas=self.num_replicas,
                rank=self.rank,
                pad_last=self.pad_last,
            ),
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

        return iter(dataloader)
