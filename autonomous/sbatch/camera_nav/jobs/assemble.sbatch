#!/bin/bash
#SBATCH --job-name=cnav-assemble
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:45:00
# Title and end cards plus ffmpeg encode of the composed frames into $CNAV_WORK/out (host python3 with PIL, host ffmpeg).
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
python3 "$CNAV_CODE/tools/make_video.py" "$CNAV_WORK" && sha256sum "$CNAV_WORK"/out/jwst_camera_nav_progress_*.mp4
