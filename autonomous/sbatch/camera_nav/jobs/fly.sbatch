#!/bin/bash
#SBATCH --job-name=cnav-fly
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:7
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:55:00
# One oa.loop mission: fly.sbatch <name> <oa.loop args...>; output in /work/mission/runs/<name>.
# A full PT mission runs longer than the interactive limit without a plan: pass a longer --time and the measured plan
# (see README, Flights) through CNAV_SBATCH_OPTS. Finished runs (score.json present) are left alone.
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
name=$1; shift
[ -e "$CNAV_WORK/mission/runs/$name/score.json" ] && { echo "$name already finished"; exit 0; }
rm -rf "$CNAV_WORK/mission/runs/$name"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cnav_srun /root/isaacpy.sh -m oa.loop --out "/work/mission/runs/$name" "$@"
