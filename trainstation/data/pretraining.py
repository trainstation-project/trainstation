from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from trainstation.accelerator import Accelerator
from trainstation.config_utils import Buildable, BuildableArgs
from trainstation.data.megatron import (
    BlendedDataset,
    ConcatDataset,
    GPTDataset,
    MegatronDataLoader,
    Split,
    build,
    build_gpt_dataset,
    compile_helpers,
)
from trainstation.logging_utils import log_rank_0
from trainstation.parallel import ProcessGroupManager
from trainstation.tokenizer import Tokenizer


# only for the type hint, the arguments import the dataset's config
if TYPE_CHECKING:
    from trainstation.arguments import TrainingArgs


def get_eval_groups(data_path: list[dict[str, list[str]]]) -> list[tuple[str, list[str]]]:
    """the name and the Megatron prefixes of every evaluation dataloader of `val_data_path` or `test_data_path`, every
    entry is a dataloader `{name: [prefixes]}`

    Args:
        data_path (list[dict[str, list[str]]]): the dataloaders

    Returns:
        list[tuple[str, list[str]]]: the name and the prefixes of every dataloader
    """

    groups = []
    for entry in data_path:
        assert len(entry) == 1, f"an evaluation dataloader is `name: [prefixes]`, got {entry}"
        ((name, prefixes),) = entry.items()
        assert len(prefixes) > 0, f"the dataloader {name} has no dataset"
        assert len(set(prefixes)) == len(prefixes), f"a dataset is given twice in the dataloader {name}"
        groups.append((name, list(prefixes)))

    names = [name for name, _ in groups]
    assert len(set(names)) == len(names), f"two evaluation dataloaders have the same name: {names}"

    return groups


def _get_dataloader(
    dataset: BlendedDataset | ConcatDataset | GPTDataset | None,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    num_pipeline_stages: int,
    num_workers: int,
    pad_last: bool = False,
) -> MegatronDataLoader | None:
    if dataset is None:
        return None

    accelerator = Accelerator.get_accelerator()

    if accelerator == Accelerator.trainium:
        num_workers = 0

    return MegatronDataLoader(
        dataset,
        micro_batch_size=(
            micro_batch_size if num_pipeline_stages == 1 else micro_batch_size * gradient_accumulation_steps
        ),
        num_replicas=ProcessGroupManager.get_data_parallel_world_size(),
        rank=ProcessGroupManager.get_data_parallel_rank(),
        num_workers=num_workers,
        pin_memory=accelerator not in [Accelerator.cpu, Accelerator.trainium],
        pad_last=pad_last,
    )


class MegatronDatasetBuilder(Buildable):
    """the train, validation and test datasets of Megatron prefixes (the .bin and .idx files of
    `tools.preprocess`), calling the config builds them (`MegatronDatasetBuilder.Config(...)(...)`)"""

    class Config(BuildableArgs):
        # a list of Megatron prefixes, or of weights and prefixes to blend several datasets
        train_data_path: list[str | float]
        # the evaluation dataloaders `{name: [Megatron prefixes]}`, every sample of every dataset is read, the loss is
        # tracked per dataset (of a dataloader of several), per dataloader and for all the dataloaders (when several)
        val_data_path: list[dict[str, list[str]]] = []
        test_data_path: list[dict[str, list[str]]] = []
        sequence_length: int
        # directory of the sample indices, None keeps them next to the data
        data_cache_path: str | None = None
        # number of worker processes of every dataloader
        num_workers: int = 2
        # fraction of the samples transformed with fill-in-the-middle (FIM needs a tokenizer)
        fim_rate: float = 0
        # fraction of the FIM samples in the suffix-prefix-middle order
        fim_spm_rate: float = 0.5
        # whether every node has its own copy of the data (every node builds the sample indices)
        node_uses_local_storage: bool = False
        # seed of the sample order, None is the seed of the run
        seed: int | None = None

        def model_post_init(self, __context: Any) -> None:
            get_eval_groups(self.val_data_path)
            get_eval_groups(self.test_data_path)

    def __init__(
        self, config: Config, num_train_samples: int, seed: int, tokenizer: Tokenizer | None = None
    ) -> MegatronDatasetBuilder:
        """
        Args:
            config (Config): the config
            num_train_samples (int): number of samples of the train dataset (repeats the data if it has fewer)
            seed (int): seed of the sample order when the config has none
            tokenizer (Tokenizer | None): tokenizer, only needed for FIM (the data is already tokenized)
        """

        assert config.fim_rate == 0 or tokenizer is not None, "FIM needs a tokenizer, set tokenizer_args"

        self.config = config

        compile_helpers()

        log_rank_0(logging.INFO, "> building train, validation, and test datasets for GPT ...")

        dataset_kwargs = dict(
            sequence_length=config.sequence_length,
            path_to_cache=config.data_cache_path,
            fim_rate=config.fim_rate,
            fim_spm_rate=config.fim_spm_rate,
            tokenizer=tokenizer,
            node_uses_local_storage=config.node_uses_local_storage,
            random_seed=seed if config.seed is None else config.seed,
        )

        self.train_dataset = build(
            config.train_data_path, index_split=Split.train, num_samples=num_train_samples, **dataset_kwargs
        )

        self.val_datasets = [
            _build_eval_dataset(prefixes, Split.valid, dataset_kwargs)
            for _, prefixes in get_eval_groups(config.val_data_path)
        ]

        self.test_datasets = [
            _build_eval_dataset(prefixes, Split.test, dataset_kwargs)
            for _, prefixes in get_eval_groups(config.test_data_path)
        ]

        log_rank_0(logging.INFO, "> finished creating GPT datasets ...")


def _build_eval_dataset(prefixes: list[str], index_split: Split, dataset_kwargs: dict) -> ConcatDataset | None:
    """the datasets of an evaluation dataloader one after the other, None on the ranks that don't build them"""

    datasets = [build_gpt_dataset(prefix, index_split=index_split, **dataset_kwargs) for prefix in prefixes]
    return None if any(dataset is None for dataset in datasets) else ConcatDataset(datasets, names=prefixes)


def get_pretraining_dataloaders(
    args: TrainingArgs, tokenizer: Tokenizer | None = None
) -> tuple[MegatronDataLoader, list[MegatronDataLoader], list[MegatronDataLoader]]:
    """builds the train, validation and test dataloaders, all start at the first sample

    The train dataloader is resumed by loading the checkpoint into it (`load_checkpoint_for_training`).
    """

    training_parameters = args.training_parameters

    dataset = args.dataset(
        num_train_samples=training_parameters.num_training_steps * training_parameters.global_batch_size,
        seed=args.random_args.seed,
        tokenizer=tokenizer,
    )

    kwargs = dict(
        micro_batch_size=training_parameters.micro_batch_size,
        gradient_accumulation_steps=training_parameters.gradient_accumulation_steps,
        num_pipeline_stages=args.distributed_args.num_pipeline_stages,
        num_workers=args.dataset.num_workers,
    )

    train_dataloader = _get_dataloader(dataset.train_dataset, **kwargs)
    # an evaluation reads every sample, the last partial batch is padded instead of dropped
    val_dataloaders = [_get_dataloader(i, pad_last=True, **kwargs) for i in dataset.val_datasets]
    test_dataloaders = [_get_dataloader(i, pad_last=True, **kwargs) for i in dataset.test_datasets]

    return train_dataloader, val_dataloaders, test_dataloaders
