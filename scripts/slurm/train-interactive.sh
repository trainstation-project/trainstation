#!/bin/bash
# single-node training on all 8 GPUs, e.g. inside an allocation from interactive.sh:
#   bash scripts/slurm/train-interactive.sh configs/pretraining-examples/transformer.yml

set -euo pipefail

CONFIG="${1:?usage: bash scripts/slurm/train-interactive.sh <config>}"

export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1

torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node=8 \
    -m trainstation.train \
    --config "${CONFIG}"
