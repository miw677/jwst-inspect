#!/bin/bash
#SBATCH --job-name=dmg-cues
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
# cues.sbatch <n> <auc>: cue files /work/cues/cue-<i>.json (seed 1000+i) on the test decoys.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
for i in $(seq 0 $(($1 - 1))); do
  dmg_py /root/dmg/tools/cues.py /work/stage1/targets.json /work/stage1/decoys.json /work/cues/cue-$i.json --seed $((1000 + i)) --auc "$2" --split test
done
