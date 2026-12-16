#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example Slurm wrapper for a cluster with pyxis/enroot: run_study.sh inside the NGC PyTorch container
# (Python 3.12, CUDA 13) on GPU 0 of an exclusive node. This is how results/gb200 was produced on a GB200
# cluster. Submit from this directory; WORK must be on a file system the compute node can see:
#
#   WORK=/shared/relaybp_work sbatch --account=<account> --output=/shared/relaybp_work/%x_%j.out slurm_pyxis.sbatch
#
# Everything run_study.sh reads from the environment passes through (VERSIONS, CODES, PS, MODES, CASES,
# BATCH_SIZE, NUM_BATCHES, SERIAL_SHOTS, BENCH_ARGS, TAG, RELAY_DIR). IMAGE overrides the container.
#SBATCH --job-name=relaybp_release_perf
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --time=04:00:00
set -euo pipefail
: "${WORK:?set WORK to a directory on a shared file system}"
export WORK
export SCRIPTS=${SCRIPTS:-$SLURM_SUBMIT_DIR}
export TAG=${TAG:-$(date +%Y%m%d)_${SLURM_JOB_ID}}
IMAGE=${IMAGE:-nvcr.io#nvidia/pytorch:26.04-py3}
mkdir -p "$WORK"
echo "=== $(date -Is) job $SLURM_JOB_ID on $(hostname) image $IMAGE scripts $SCRIPTS work $WORK tag $TAG"
srun --container-image="$IMAGE" --container-mounts="$SCRIPTS:$SCRIPTS,$WORK:$WORK" --container-workdir="$WORK" \
  --export=ALL bash -c '
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 TMPDIR=/tmp PIP_CACHE_DIR=$WORK/pip-cache CUDA_CACHE_PATH=$WORK/cuda-cache
mkdir -p "$PIP_CACHE_DIR" "$CUDA_CACHE_PATH"
nvidia-smi -i 0 --query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm --format=csv,noheader
python3 --version; uname -m; nproc
bash "$SCRIPTS/run_study.sh"
'
echo "=== $(date -Is) job done"
