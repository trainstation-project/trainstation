import numpy as np
import pytest
import torch
from torch.utils.cpp_extension import is_ninja_available

from trainstation.arguments import TrainingArgs
from trainstation.data import custom_iterator, get_next_batch, get_pretraining_dataloaders
from trainstation.data.megatron import MegatronBatchSampler
from trainstation.data.megatron.bin import get_bin_path
from trainstation.data.megatron.indexed_dataset import MMapIndexedDatasetBuilder, get_idx_path
from trainstation.parallel import ProcessGroupManager


# sampler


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


@pytest.mark.parametrize("kwargs", [{"total_samples": 0}, {"consumed_samples": 10}, {"micro_batch_size": 0}])
def test_sampler_sanity_checks(kwargs: dict) -> None:
    with pytest.raises(AssertionError):
        _batches(**kwargs)


# iterator utils


def test_custom_iterator() -> None:
    assert custom_iterator(None, infinite=True) is None
    assert list(custom_iterator([1, 2], infinite=False)) == [1, 2]

    iterator = custom_iterator([1, 2], infinite=True)
    assert [next(iterator) for _ in range(5)] == [1, 2, 1, 2, 1]


def test_get_next_batch() -> None:
    assert get_next_batch(None) is None
    assert get_next_batch(iter([{"a": 1}])) == {"a": 1}


# pretraining dataloaders


_SEQUENCE_LENGTH = 4
_MICRO_BATCH_SIZE = 2


def _single_process(monkeypatch: pytest.MonkeyPatch) -> None:
    # pretend to be rank 0 of a single process run instead of setting up a process group
    for name, value in [
        ("is_initialized", False),
        ("get_global_rank", 0),
        ("get_data_parallel_rank", 0),
        ("get_data_parallel_world_size", 1),
    ]:
        monkeypatch.setattr(ProcessGroupManager, name, staticmethod(lambda value=value: value))

    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)


def _training_args(tmp_path, num_documents: int = 100) -> TrainingArgs:
    prefix = str(tmp_path / "dataset")
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix))
    for _ in range(num_documents):
        builder.add_item(torch.arange(8))
        builder.end_document()
    builder.finalize(get_idx_path(prefix))

    args = TrainingArgs(
        model_args={"pretrained_config": {"model_type": "gpt_base"}},
        optimizer_args={"param_groups": [{"name": "normal", "patterns": ["*"]}]},
        datasets=[
            {
                "class_name": "MegatronDataset",
                "class_args": {
                    "data_path": [prefix],
                    "split": "98,1,1",
                    "sequence_length": _SEQUENCE_LENGTH,
                    "eval_steps": 2,
                    "data_cache_path": str(tmp_path / "cache"),
                    "num_workers": 0,
                },
            }
        ],
        save_args={"save_path": str(tmp_path / "checkpoints"), "save_interval": 10},
        training_parameters={
            "num_training_steps": 10,
            "eval_interval": 5,
            "micro_batch_size": _MICRO_BATCH_SIZE,
            "gradient_accumulation_steps": 1,
        },
    )
    # done by the trainer once the data parallel world size is known, fills in global_batch_size
    args.training_parameters.reset_training_parameters(data_loading_world_size=1)

    return args


def test_pretraining_dataloaders_only_support_megatron(tmp_path) -> None:
    args = _training_args(tmp_path)
    args.datasets[0].class_name = "HuggingFaceDataset"

    with pytest.raises(AssertionError, match="only MegatronDataset is supported"):
        get_pretraining_dataloaders(args, tokenizer=None, consumed_samples=0)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_dataloaders(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    train, val, test = get_pretraining_dataloaders(args, tokenizer=None, consumed_samples=0)

    assert len(val) == 1
    assert len(test) == 1

    for dataloader in [train, val[0], test[0]]:
        batch = next(dataloader)
        assert batch["text"].shape == (_MICRO_BATCH_SIZE, _SEQUENCE_LENGTH + 1)

    # every document is arange(8), so a sample is a contiguous window of the stream 0..7, 0..7, ...
    for sample in next(train)["text"].numpy():
        assert (np.diff(sample) % 8 == 1).all()


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_dataloaders_resume_from_consumed_samples(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    train, _, _ = get_pretraining_dataloaders(args, tokenizer=None, consumed_samples=0)
    batches = [next(train)["text"] for _ in range(3)]

    resumed, _, _ = get_pretraining_dataloaders(args, tokenizer=None, consumed_samples=2 * _MICRO_BATCH_SIZE)

    assert torch.equal(next(resumed)["text"], batches[2])
