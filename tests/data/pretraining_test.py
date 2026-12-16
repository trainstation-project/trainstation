import numpy as np
import pytest
import torch
from torch.utils.cpp_extension import is_ninja_available

from trainstation.arguments import TrainingArgs
from trainstation.data import get_pretraining_dataloaders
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
        datasets=[
            {
                "class_name": "MegatronDataset",
                "class_args": {
                    "train_data_path": [prefix],
                    "val_data_path": [prefix],
                    "test_data_path": [prefix],
                    "sequence_length": _SEQUENCE_LENGTH,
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
        get_pretraining_dataloaders(args)


def test_pretraining_dataloaders_need_a_tokenizer_for_fim(tmp_path) -> None:
    args = _training_args(tmp_path)
    args.datasets[0].class_args["fim_rate"] = 0.5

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

    args.datasets[0].class_args["val_data_path"] = [args.datasets[0].class_args["val_data_path"][0], other]
    del args.datasets[0].class_args["test_data_path"]

    _, val, test = get_pretraining_dataloaders(args)

    assert test == []
    assert len(val) == 2

    for dataloader, num_tokens in zip(val, [800, 400]):
        # all the samples of an epoch, the last token of a sample is the first of the next
        num_samples = (num_tokens - 1) // _SEQUENCE_LENGTH
        assert len(dataloader.dataset) == num_samples

        num_batches = sum(1 for _ in dataloader)
        assert num_batches == num_samples // _MICRO_BATCH_SIZE

        # an evaluation reads the whole dataset again
        dataloader.reset()
        assert sum(1 for _ in dataloader) == num_batches
