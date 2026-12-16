from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from trainstation.accelerator import Accelerator
from trainstation.arguments import TrainingArgs
from trainstation.data.megatron import (
    BlendedDataset,
    GPTDataset,
    MegatronDataLoader,
    Split,
    build,
    build_gpt_dataset,
    compile_helpers,
)
from trainstation.logging_utils import log_rank_0
from trainstation.packages import is_transformers_available
from trainstation.parallel import ProcessGroupManager


if is_transformers_available():
    from transformers import AutoTokenizer

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def _get_tokenizer(args: TrainingArgs) -> PreTrainedTokenizerBase | None:
    """the data is already tokenized, a tokenizer is only needed for FIM (fim_rate > 0)"""

    if args.datasets[0].class_args.get("fim_rate", 0) == 0:
        return None

    assert is_transformers_available(), "FIM needs a tokenizer, install transformers"

    tokenizer_name = args.tokenizer_args.tokenizer_name or args.model_args.model_name
    assert tokenizer_name is not None, "FIM needs a tokenizer, set tokenizer_args.tokenizer_name"

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=args.model_args.trust_remote_code)

    if args.tokenizer_args.additional_special_tokens is not None:
        tokenizer.add_special_tokens({"additional_special_tokens": args.tokenizer_args.additional_special_tokens})

    return tokenizer


def _get_dataloader(
    dataset: BlendedDataset | GPTDataset | None,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    num_pipeline_stages: int,
    num_workers: int,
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
    )


def get_pretraining_dataloaders(
    args: TrainingArgs,
) -> tuple[MegatronDataLoader, list[MegatronDataLoader], list[MegatronDataLoader]]:
    """builds the train, validation and test dataloaders, all start at the first sample

    The train dataloader is resumed by loading the checkpoint into it (`load_checkpoint_for_training`).
    """

    assert len(args.datasets) == 1
    class_args = args.datasets[0].class_args

    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    num_pipeline_stages = args.distributed_args.num_pipeline_stages
    num_workers = class_args.get("num_workers", 2)

    assert (
        args.datasets[0].class_name == "MegatronDataset"
    ), f"only MegatronDataset is supported, got ({args.datasets[0].class_name})"

    tokenizer = _get_tokenizer(args)

    compile_helpers()

    log_rank_0(logging.INFO, "> building train, validation, and test datasets for GPT ...")

    dataset_kwargs = dict(
        sequence_length=class_args.get("sequence_length"),
        path_to_cache=class_args.get("data_cache_path"),
        fim_rate=class_args.get("fim_rate", 0),
        fim_spm_rate=class_args.get("fim_spm_rate", 0.5),
        tokenizer=tokenizer,
        node_uses_local_storage=class_args.get("node_uses_local_storage", False),
        random_seed=class_args.get("seed", args.random_args.seed),
    )

    train_ds = build(
        class_args["train_data_path"],
        index_split=Split.train,
        num_samples=args.training_parameters.num_training_steps * args.training_parameters.global_batch_size,
        **dataset_kwargs,
    )

    val_ds = [
        build_gpt_dataset(prefix, index_split=Split.valid, **dataset_kwargs)
        for prefix in class_args.get("val_data_path", [])
    ]

    test_ds = [
        build_gpt_dataset(prefix, index_split=Split.test, **dataset_kwargs)
        for prefix in class_args.get("test_data_path", [])
    ]

    log_rank_0(logging.INFO, "> finished creating GPT datasets ...")

    kwargs = dict(
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_pipeline_stages=num_pipeline_stages,
        num_workers=num_workers,
    )

    train_ds = _get_dataloader(train_ds, **kwargs)
    val_ds = [_get_dataloader(i, **kwargs) for i in val_ds]
    test_ds = [_get_dataloader(i, **kwargs) for i in test_ds]

    return train_ds, val_ds, test_ds
