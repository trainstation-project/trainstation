from __future__ import annotations


class MegatronBatchSampler:
    def __init__(
        self,
        total_samples: int,
        consumed_samples: int,
        micro_batch_size: int,
        num_replicas: int,
        rank: int,
        drop_last: bool = True,
        pad_last: bool = False,
    ) -> MegatronBatchSampler:
        """yields the indices of this rank's micro batches, every rank reads `micro_batch_size` samples of each global
        batch of `micro_batch_size * num_replicas` samples

        Args:
            total_samples (int): number of samples of the dataset
            consumed_samples (int): samples already read by all the ranks, the first index yielded
            micro_batch_size (int): samples in a batch of this rank
            num_replicas (int): data parallel world size
            rank (int): data parallel rank
            drop_last (bool, optional): drop the last partial global batch. Defaults to True.
            pad_last (bool, optional): pad the last partial global batch to a full one by repeating its first
                index, so every rank reads every sample and runs the same number of batches (the
                `MegatronDataLoader` marks the padded samples). Defaults to False.
        """

        self.total_samples = total_samples
        self.consumed_samples = consumed_samples
        self.micro_batch_size = micro_batch_size
        self.drop_last = drop_last
        self.pad_last = pad_last
        self.num_replicas = num_replicas
        self.rank = rank
        self.micro_batch_times_num_replicas = self.micro_batch_size * self.num_replicas

        # Sanity checks.
        assert self.total_samples > 0, "no sample to consume: {}".format(self.total_samples)
        assert self.consumed_samples < self.total_samples, "no samples left to consume: {}, {}".format(
            self.consumed_samples, self.total_samples
        )
        assert self.micro_batch_size > 0
        assert not pad_last or drop_last, "pad_last pads the last partial batch, drop_last must be True"

    def __len__(self) -> int:
        return self.total_samples

    def _get_start_end_idx(self) -> tuple[int, int]:
        start_idx = self.rank * self.micro_batch_size
        end_idx = start_idx + self.micro_batch_size
        return start_idx, end_idx

    def __iter__(self):
        batch = []
        # Last batch will be dropped if drop_last is not set False
        for idx in range(self.consumed_samples, self.total_samples):
            batch.append(idx)
            if len(batch) == self.micro_batch_times_num_replicas:
                start_idx, end_idx = self._get_start_end_idx()
                yield batch[start_idx:end_idx]
                batch = []

        if len(batch) == 0:
            return

        if self.pad_last:
            batch += [batch[0]] * (self.micro_batch_times_num_replicas - len(batch))

        if self.pad_last or not self.drop_last:
            start_idx, end_idx = self._get_start_end_idx()
            yield batch[start_idx:end_idx]
