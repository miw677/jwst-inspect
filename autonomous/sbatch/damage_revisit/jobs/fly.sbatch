#!/bin/bash
#SBATCH --job-name=dmg-fly
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:6
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:55:00
# One mission with the revisit phase: fly.sbatch <name> <dmg.mission args...>; output in /work/missions/<name>.
# Finished runs (score.json present) are left alone.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
name=$1; shift
[ -e "$DMG_WORK/missions/$name/score.json" ] && { echo "$name already finished"; exit 0; }
rm -rf "$DMG_WORK/missions/$name"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
dmg_py -m dmg.mission --out "/work/missions/$name" --labels /pack/labels/damage_labels.csv --tris /work/stage1/tris.npz "$@"
