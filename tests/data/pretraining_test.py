import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch.utils.cpp_extension import is_ninja_available

from trainstation.arguments import TrainingArgs
from trainstation.data import MegatronDatasetBuilder, get_eval_groups, get_pretraining_dataloaders
from trainstation.data.megatron import MMapIndexedDatasetBuilder, get_bin_path, get_idx_path
from trainstation.parallel import ProcessGroupManager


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
        dataset={
            "train_data_path": [prefix],
            "val_data_path": [{"dataset": [prefix]}],
            "test_data_path": [{"dataset": [prefix]}],
            "sequence_length": _SEQUENCE_LENGTH,
            "data_cache_path": str(tmp_path / "cache"),
            "num_workers": 0,
        },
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


def test_pretraining_dataloaders_need_a_tokenizer_for_fim(tmp_path) -> None:
    args = _training_args(tmp_path)
    args.dataset.fim_rate = 0.5

    with pytest.raises(AssertionError, match="FIM needs a tokenizer"):
        get_pretraining_dataloaders(args)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_dataloaders(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    train, val, test = get_pretraining_dataloaders(args)

    assert len(val) == 1
    assert len(test) == 1

    for dataloader in [train, val[0], test[0]]:
        batch = next(dataloader)
        assert batch["text"].shape == (_MICRO_BATCH_SIZE, _SEQUENCE_LENGTH + 1)

    # every document is arange(8), so a sample is a contiguous window of the stream 0..7, 0..7, ...
    for sample in next(train)["text"].numpy():
        assert (np.diff(sample) % 8 == 1).all()


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_dataloaders_resume_from_state_dict(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    train, _, _ = get_pretraining_dataloaders(args)
    batches = [next(train)["text"] for _ in range(2)]
    state_dict = train.state_dict()
    assert state_dict["consumed_samples"] == 2 * _MICRO_BATCH_SIZE
    batches.append(next(train)["text"])

    resumed, _, _ = get_pretraining_dataloaders(args)
    resumed.load_state_dict(state_dict)

    assert torch.equal(next(resumed)["text"], batches[2])


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_pretraining_dataloaders_have_a_dataloader_per_eval_dataset_with_all_its_samples(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    # 2 validation datasets of 100 and 50 documents of 8 tokens, not blended
    other = str(tmp_path / "other")
    builder = MMapIndexedDatasetBuilder(get_bin_path(other))
    for _ in range(50):
        builder.add_item(torch.arange(8))
        builder.end_document()
    builder.finalize(get_idx_path(other))

    args.dataset.val_data_path = [{"dataset": [str(tmp_path / "dataset")]}, {"other": [other]}]
    args.dataset.test_data_path = []

    _, val, test = get_pretraining_dataloaders(args)

    assert test == []
    assert len(val) == 2

    for dataloader, num_tokens in zip(val, [800, 400]):
        # all the samples of an epoch, the last token of a sample is the first of the next
        num_samples = (num_tokens - 1) // _SEQUENCE_LENGTH
        assert len(dataloader.dataset) == num_samples

        # the last partial batch is padded, the padding isn't counted
        batches = list(dataloader)
        assert len(batches) == -(-num_samples // _MICRO_BATCH_SIZE)
        assert sum((~batch["is_padding"]).sum().item() for batch in batches) == num_samples

        # an evaluation reads the whole dataset again
        dataloader.reset()
        assert sum(1 for _ in dataloader) == len(batches)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_megatron_dataset_is_built_by_its_config(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    config = _training_args(tmp_path).dataset

    dataset = config(num_train_samples=40, seed=1)

    assert type(dataset) is MegatronDatasetBuilder
    # whole epochs of the data, at least the samples asked for
    assert len(dataset.train_dataset) >= 40
    assert len(dataset.val_datasets) == len(dataset.test_datasets) == 1

    # the seed of the config replaces the run's
    def _first_samples(dataset: MegatronDatasetBuilder) -> list[list[int]]:
        return [dataset.train_dataset[i]["text"].tolist() for i in range(8)]

    assert _first_samples(config(num_train_samples=40, seed=2)) != _first_samples(dataset)
    assert _first_samples(config.model_copy(update={"seed": 1})(num_train_samples=40, seed=2)) == _first_samples(
        dataset
    )


def _write_dataset(prefix: str, num_documents: int) -> None:
    builder = MMapIndexedDatasetBuilder(get_bin_path(prefix))
    for _ in range(num_documents):
        builder.add_item(torch.arange(8))
        builder.end_document()
    builder.finalize(get_idx_path(prefix))


def test_get_eval_groups() -> None:
    groups = get_eval_groups([{"c4_en": ["data/c4_en"]}, {"dolma": ["data/dolma/books", "data/dolma/wiki"]}])
    assert groups == [("c4_en", ["data/c4_en"]), ("dolma", ["data/dolma/books", "data/dolma/wiki"])]


@pytest.mark.parametrize(
    "val_data_path,match",
    [
        ([{"a": ["x"], "b": ["y"]}], "name: \\[prefixes\\]"),
        ([{"a": []}], "has no dataset"),
        ([{"a": ["x", "x"]}], "given twice"),
        ([{"a": ["x"]}, {"a": ["y"]}], "same name"),
        # a prefix alone isn't a dataloader
        (["data/a"], "val_data_path"),
    ],
)
def test_eval_data_path_checks(val_data_path: list, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        MegatronDatasetBuilder.Config(train_data_path=["x"], val_data_path=val_data_path, sequence_length=4)


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_a_dataloader_of_several_datasets_reads_all_their_samples(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    # 100 and 51 documents of 8 tokens, the second has an odd number of samples so the last batch is padded
    other = str(tmp_path / "other")
    _write_dataset(other, num_documents=51)
    args.dataset.val_data_path = [{"both": [str(tmp_path / "dataset"), other]}]

    _, val, _ = get_pretraining_dataloaders(args)
    assert len(val) == 1

    num_samples = [(800 - 1) // _SEQUENCE_LENGTH, (408 - 1) // _SEQUENCE_LENGTH]
    assert len(val[0].dataset) == sum(num_samples)

    samples_per_dataset = [0, 0]
    for batch in val[0]:
        for dataset_id, is_padding in zip(batch["dataset_id"].tolist(), batch["is_padding"].tolist()):
            if not is_padding:
                samples_per_dataset[dataset_id] += 1

    # every sample of each dataset once, the first dataset before the second
    assert samples_per_dataset == num_samples


@pytest.mark.skipif(not is_ninja_available(), reason="ninja is needed to compile helpers.cpp")
def test_a_dataset_shorter_than_a_sequence_is_an_error(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _single_process(monkeypatch)
    args = _training_args(tmp_path)

    # 3 tokens, a sample needs sequence_length + 1
    short = str(tmp_path / "short")
    builder = MMapIndexedDatasetBuilder(get_bin_path(short))
    builder.add_item(torch.arange(3))
    builder.end_document()
    builder.finalize(get_idx_path(short))

    args.dataset.val_data_path = [{"both": [str(tmp_path / "dataset"), short]}]

    with pytest.raises(AssertionError, match="short has no sample"):
        get_pretraining_dataloaders(args)
