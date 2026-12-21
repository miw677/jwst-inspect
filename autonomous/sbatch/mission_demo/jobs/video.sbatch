#!/bin/bash
#SBATCH --job-name=md-video
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Compositor, CPU only: video.sbatch <name> [--preview t1,t2 | --encode] [compose.py options]
source "$MD_HERE/env.sh"
name=$1; shift
python3 "$MD_CODE/tools/compose.py" "$MD_WORK" --run "$name" --out "$MD_WORK/out/$name" --backdrop "$MD_WORK/assets/eso0932a-milky-way.jpg" \
  --geometry "$MD_WORK/assets/geometry.npz" --geometry-metadata "$MD_WORK/assets/geometry.json" "$@"
