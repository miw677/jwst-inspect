#!/bin/bash
#SBATCH --job-name=cnav-study-video
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:45:00
# The R2P study video around one flight: study_video.sbatch <name> [recorded]. Cards from the archived analysis
# outputs, the mission card from the outcomes of the flight flown here (or, with recorded, of the study's recorded
# flight, from the archived analysis), the clip from $CNAV_WORK/video/frames/<name>/comp (host python3 with PIL and
# numpy, host ffmpeg; no GPU). Writes $CNAV_WORK/video/out/jwst_r2p_study_1080p.mp4 and ..._720p.mp4.
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
V="$CNAV_WORK/video"; mkdir -p "$V"
cp "$CNAV_STUDY/analysis/stats.json" "$CNAV_STUDY/analysis/tables.json" "$V/"
if [ "${2:-}" = recorded ]; then
  src=(--note "Rendered on the JWST workstation from the study's recorded flight")
else
  src=(--flight "$CNAV_WORK/mission/runs/$1" --note "Flown and rendered on the JWST workstation")
fi
python3 "$CNAV_CODE/tools/make_study_video.py" "$V" --run "$1" --every 3 "${src[@]}" \
  --end "$CNAV_CODE/configs/study/video-end.txt" && sha256sum "$V"/out/jwst_r2p_study_*.mp4
