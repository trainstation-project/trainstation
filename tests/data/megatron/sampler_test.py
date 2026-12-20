import pytest

from trainstation.data.megatron import MegatronBatchSampler


def _batches(**kwargs) -> list[list[int]]:
    sampler_kwargs = {"total_samples": 10, "consumed_samples": 0, "micro_batch_size": 2, "num_replicas": 1, "rank": 0}
    sampler_kwargs.update(kwargs)
    return list(MegatronBatchSampler(**sampler_kwargs))


def test_sampler_yields_micro_batches_in_order() -> None:
    assert _batches() == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


def test_sampler_shards_each_global_batch_across_ranks() -> None:
    rank_0 = _batches(num_replicas=2, rank=0)
    rank_1 = _batches(num_replicas=2, rank=1)

    assert rank_0 == [[0, 1], [4, 5]]
    assert rank_1 == [[2, 3], [6, 7]]


def test_sampler_resumes_from_consumed_samples() -> None:
    assert _batches(consumed_samples=6) == [[6, 7], [8, 9]]


def test_sampler_drop_last() -> None:
    assert _batches(total_samples=7) == [[0, 1], [2, 3], [4, 5]]
    assert _batches(total_samples=7, drop_last=False) == [[0, 1], [2, 3], [4, 5], [6]]


def test_sampler_pad_last() -> None:
    assert _batches(total_samples=7, pad_last=True) == [[0, 1], [2, 3], [4, 5], [6, 6]]
    # a full last batch isn't padded
    assert _batches(pad_last=True) == _batches()


def test_sampler_pad_last_gives_every_rank_a_batch() -> None:
    # 13 samples on 4 ranks of 2: the last global batch has 5 samples, every rank still gets a full batch
    batches = [_batches(total_samples=13, num_replicas=4, rank=rank, pad_last=True) for rank in range(4)]
    assert batches == [[[0, 1], [8, 9]], [[2, 3], [10, 11]], [[4, 5], [12, 8]], [[6, 7], [8, 8]]]


@pytest.mark.parametrize(
    "kwargs",
    [{"total_samples": 0}, {"consumed_samples": 10}, {"micro_batch_size": 0}, {"drop_last": False, "pad_last": True}],
)
def test_sampler_sanity_checks(kwargs: dict) -> None:
    with pytest.raises(AssertionError):
        _batches(**kwargs)
