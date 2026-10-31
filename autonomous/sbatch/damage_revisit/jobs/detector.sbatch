#!/bin/bash
#SBATCH --job-name=dmg-detector
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# detector.sbatch: Stage 2 detector from Group 1's paired telephoto renders (read-only mounts /g1/tables, /g1/pairs):
# 48 px patches -> /work/detector/patches.npz, then the leave-sites-out CNN -> /work/detector/v1 (cue_table.json, metrics.json).
source "$DMG_HERE/env.sh"; dmg_check || exit 1
dmg_py /root/dmg/tools/patches.py /g1/tables/verdicts.csv /g1/pairs /work/detector/patches.npz
dmg_py /root/dmg/tools/detector.py /work/detector/patches.npz /work/detector/v1 --threads 8
