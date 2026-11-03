#!/bin/bash
#SBATCH --job-name=cnav-render
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:55:00
# Video frames for one recorded mission: render.sbatch <run_dir> <frames_dir> [render_video_frames.py args...].
# Resumable: frames already on disk are skipped, so a timed-out part is finished by submitting it again.
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
cnav_srun /root/isaacpy.sh tools/render_video_frames.py "$@"
