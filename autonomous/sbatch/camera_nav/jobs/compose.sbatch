#!/bin/bash
#SBATCH --job-name=cnav-compose
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=6G
#SBATCH --time=01:30:00
# Composed 1920x1080 video frames: compose.sbatch <run_dir> <frames_dir> [compose_video.py args...].
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
cnav_srun /root/isaacpy.sh tools/compose_video.py "$@"
