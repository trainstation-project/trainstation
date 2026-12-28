import logging
import os
from functools import partial

import torch
from torch.distributed.fsdp import FSDPModule

from trainstation.accelerator import Accelerator
from trainstation.constants import HARDWARE_FLOPS, MODEL_FLOPS, TOKENS
from trainstation.containers import ModelContainer
from trainstation.data import MegatronDataLoader
from trainstation.logging_utils import ExperimentsTracker, MetricsTrackingDict, get_color, log_rank_0
from trainstation.modeling_utils import (
    IGNORE_INDEX,
    get_autoregressive_language_modeling_loss,
    get_bits_per_byte,
    get_input_ids_and_labels,
    get_num_bytes,
)


def track_val_metrics(
    global_step: int,
    global_step_in_tokens: int,
    experiments_tracker: ExperimentsTracker,
    metrics_tracker: MetricsTrackingDict,
    group_name: str | None,
    context: str = "val",
) -> None:
    """tracks metrics like validation loss

    Args:
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        experiments_tracker (ExperimentsTracker): experiments tracker
        metrics_tracker (MetricsTrackingDict): metrics tracker
        group_name (str | None): name of the validation / test dataset, None for all of them
        context (str): context
    """

    # same colors as torchtitan's validation logs
    color = get_color()

    message = f"{color.yellow}step = {global_step:,}, tokens = {global_step_in_tokens:,}"
    message += f", group_name = {'all' if group_name is None else group_name}"

    for key in metrics_tracker:
        message += f", {color.green if key == 'loss' else color.reset}{context}-{key} = {metrics_tracker[key]:.4f}"

    log_rank_0(logging.INFO, message + color.reset)

    message = {key if group_name is None else f"{group_name}-{key}": metrics_tracker[key] for key in metrics_tracker}
    experiments_tracker.track(message, step=global_step, context=context)


def _get_val_metrics(totals: torch.Tensor, track_bits_per_byte: bool) -> MetricsTrackingDict:
    """the metrics of the summed loss, number of tokens and number of bytes of an evaluation"""

    # normalized by the number of tokens, like the training loss
    loss = totals[0] / totals[1]
    metrics_tracker = MetricsTrackingDict({"loss": loss, "perplexity": torch.exp(loss)})

    if track_bits_per_byte:
        metrics_tracker["bits-per-byte"] = get_bits_per_byte(totals[0], totals[2])

    return metrics_tracker


@torch.no_grad()
def evaluate(
    val_dataloaders: list[MegatronDataLoader],
    groups: list[tuple[str, list[str]]],
    model_container: ModelContainer,
    global_step: int,
    global_step_in_tokens: int,
    global_step_in_model_flops: float,
    global_step_in_hardware_flops: float,
    experiments_tracker: ExperimentsTracker,
    context: str,
    torch_compile: bool,
    token_byte_lengths: torch.Tensor | None = None,
) -> None:
    """main validation loop for the program, every dataset is read entirely, the loss is tracked for every dataset of
    a dataloader (when it has several), for every dataloader and for all of them (when there are several), each
    normalized by its number of tokens

    Args:
        val_dataloaders (list[MegatronDataLoader]): a dataloader per validation (or test) group of datasets
        groups (list[tuple[str, list[str]]]): name and Megatron prefixes of every dataloader (`get_eval_groups`)
        model_container (ModelContainer): container of models
        global_step (int): global step during training
        global_step_in_tokens (int): global step during training in number of tokens
        global_step_in_model_flops (float): model FLOPs of the training so far
        global_step_in_hardware_flops (float): FLOPs computed in the training so far
        experiments_tracker (ExperimentsTracker): metrics tracker
        context (str): context
        torch_compile (bool): compile the loss
        token_byte_lengths (torch.Tensor | None): number of bytes of every token (`Tokenizer`), on the device, the
            bits per byte are tracked with it
    """

    model_container.eval()

    assert len(model_container) == 1
    model = model_container[0]

    track_kwargs = dict(
        global_step=global_step,
        global_step_in_tokens=global_step_in_tokens,
        experiments_tracker=experiments_tracker,
        context=context,
    )

    get_metrics = partial(_get_val_metrics, track_bits_per_byte=token_byte_lengths is not None)

    # the totals of all the dataloaders
    all_totals = torch.zeros(3, dtype=torch.float64)
    num_evaluated = 0

    for (group_name, prefixes), val_dataloader in zip(groups, val_dataloaders):
        if val_dataloader is None:
            continue

        val_dataloader.reset()

        # the summed loss, number of tokens and number of bytes of every dataset, in fp64 to sum a whole dataset exactly
        totals = torch.zeros(len(prefixes), 3, dtype=torch.float64, device=Accelerator.get_current_device())
        for batch in val_dataloader:
            input_ids, labels = get_input_ids_and_labels(batch)
            # the padding of the last partial batch (so every rank runs the same batches) isn't counted
            labels = labels.masked_fill(batch["is_padding"].to(labels.device).unsqueeze(-1), IGNORE_INDEX)
            hidden_states = model(input_ids, compute_logits=False).last_hidden_state

            # a batch can span several datasets (`ConcatDataset` reads them one after the other), the loss of each is
            # computed on its samples (the dataset ids are on the CPU, so this doesn't synchronize)
            dataset_ids = batch["dataset_id"]
            for dataset_id in dataset_ids.unique().tolist():
                # copies from CPU to GPU
                is_other_dataset = (dataset_ids != dataset_id).to(labels.device).unsqueeze(-1)
                dataset_labels = labels.masked_fill(is_other_dataset, IGNORE_INDEX)

                loss = get_autoregressive_language_modeling_loss(
                    hidden_states, model.get_lm_head_weight(), dataset_labels, torch_compile=torch_compile
                )

                num_tokens = (dataset_labels != IGNORE_INDEX).sum()

                if token_byte_lengths is None:
                    num_bytes = num_tokens.new_zeros(())
                else:
                    num_bytes = get_num_bytes(dataset_labels, token_byte_lengths)

                totals[dataset_id] += torch.stack([loss.double(), num_tokens.double(), num_bytes.double()])

        # summed across the ranks, the metrics are computed on the CPU
        totals = MetricsTrackingDict({"totals": totals}).all_reduce(average=False)["totals"].cpu()

        if len(prefixes) > 1:
            # every dataset of the dataloader
            for prefix, dataset_totals in zip(prefixes, totals):
                track_val_metrics(
                    metrics_tracker=get_metrics(dataset_totals),
                    group_name=f"{group_name}/{os.path.basename(prefix)}",
                    **track_kwargs,
                )

        group_totals = totals.sum(dim=0)
        track_val_metrics(metrics_tracker=get_metrics(group_totals), group_name=group_name, **track_kwargs)

        all_totals += group_totals
        num_evaluated += 1

    if num_evaluated > 1:
        track_val_metrics(metrics_tracker=get_metrics(all_totals), group_name=None, **track_kwargs)

    # the progress of the training at the evaluation (like train/tokens and train/model_flops), once for all the groups
    if num_evaluated > 0:
        experiments_tracker.track(
            {
                TOKENS: global_step_in_tokens,
                MODEL_FLOPS: global_step_in_model_flops,
                HARDWARE_FLOPS: global_step_in_hardware_flops,
            },
            step=global_step,
            context=context,
        )

    # the forward of an FSDP unit that isn't resharded after forward (the root) leaves its parameters gathered, which
    # only a backward reshards. A captured training step replays without FSDP's bookkeeping, so the unit would stay
    # gathered (stale gathered parameters instead of the sharded ones) for the rest of training
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()

    model_container.train()
