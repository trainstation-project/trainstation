#!/bin/bash
# multi-node training with Slurm, one torchrun per node with a process per GPU:
#   sbatch --nodes=4 scripts/slurm/train-job.sh configs/pretraining-examples/transformer.yml
#SBATCH --job-name=train
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=1000G

set -euo pipefail

CONFIG="${1:?usage: sbatch scripts/slurm/train-job.sh <config>}"

# a share of the CPU cores per GPU, so the thread pools of the ranks don't oversubscribe the node
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / SLURM_GPUS_PER_NODE ))
export MKL_NUM_THREADS=${OMP_NUM_THREADS}
export OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS}
export SLURM_CPU_BIND=cores

export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# a traceback on fatal signals
export PYTHONFAULTHANDLER=1
# the HF tokenizers thread pool warns after a fork and competes for the CPU
export TOKENIZERS_PARALLELISM=false
export TRITON_PRINT_AUTOTUNING=1

# the first node of the allocation hosts the rendezvous
MASTER_ADDR=$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)
MASTER_PORT=29500

echo "[INFO] config: ${CONFIG}" >&2
echo "[INFO] ${SLURM_JOB_NUM_NODES} node(s), rendezvous at ${MASTER_ADDR}:${MASTER_PORT}" >&2

srun torchrun \
    --nnodes="${SLURM_JOB_NUM_NODES}" \
    --nproc_per_node="${SLURM_GPUS_PER_NODE}" \
    --rdzv_id="${SLURM_JOB_ID}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    -m trainstation.train \
    --config "${CONFIG}"
