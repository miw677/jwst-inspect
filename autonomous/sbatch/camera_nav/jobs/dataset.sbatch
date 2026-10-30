#!/bin/bash
#SBATCH --job-name=cnav-dataset
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:55:00
# Labelled FAST training frames for the landmark detector: dataset.sbatch <out_dir> [make_dataset.py args...].
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
cnav_srun /root/isaacpy.sh tools/make_dataset.py "$@"
