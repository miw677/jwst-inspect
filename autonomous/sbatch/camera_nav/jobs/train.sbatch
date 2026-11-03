#!/bin/bash
#SBATCH --job-name=cnav-train
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:55:00
# Landmark detector fine-tune: train.sbatch <out_dir> <shard_dir>... [train_detector.py args...].
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cnav_srun /root/isaacpy.sh tools/train_detector.py "$@"
