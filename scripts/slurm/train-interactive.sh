#!/bin/bash
# single-node training on the visible GPUs (all 8 by default), e.g. inside an allocation from interactive.sh:
#   bash scripts/slurm/train-interactive.sh configs/pretraining-examples/transformer.yml
# on specific GPUs (one process per GPU of CUDA_VISIBLE_DEVICES, the config's zero_topology and batch size need to
# match the number of GPUs):
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/slurm/train-interactive.sh configs/pretraining-examples/transformer.yml

set -eu

CONFIG="${1:?usage: bash scripts/slurm/train-interactive.sh <config>}"

# one process per visible GPU
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)
else
    NUM_GPUS=8
fi

export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1

# --standalone picks a free port, so several jobs can run on the same node
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NUM_GPUS}" \
    -m trainstation.train \
    --config "${CONFIG}"
