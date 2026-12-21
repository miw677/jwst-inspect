#!/bin/bash
#SBATCH --job-name=md-fly
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:7
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:55:00
# The demo mission: fly.sbatch <name> <start> <ppo seed> [extra arguments]. Output in /work/missions/<name>, frames in
# /work/frames/<name>. The flags are the study's FINAL camera flags for that start, plus the hover.
source "$MD_HERE/env.sh"; dmg_check || exit 1
name=$1; start=$2; seed=$3; shift 3
[ -e "$MD_WORK/missions/$name/score.json" ] && { echo "$name already finished"; exit 0; }
rm -rf "$MD_WORK/missions/$name" "$MD_WORK/frames/$name"; mkdir -p "$MD_WORK/frames"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
dmg_py /root/demo/demo/fly.py --frames "/work/frames/$name" --hover-s 120 --hover-family micrometeoroid_crater \
  --out "/work/missions/$name" --labels /pack/labels/damage_labels.csv --tris /work/stage1/tris.npz --arm camera \
  --start "/root/dmg/configs/final/starts/start-$start-private-environment.json" --chooser "learned:/work/policies/policy-seed$seed.pt" \
  --candidates "/root/dmg/configs/final/candidates/cand-$start.json" --targets /work/stage1/targets.json --revisit-window-s 1800 \
  --cue-table /work/detector/v1/cue_table.json --cue-seed 0 --floods 3e6 "$@"
