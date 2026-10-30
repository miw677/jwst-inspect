#!/bin/bash
#SBATCH --job-name=dmg-fit
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Travel model and confirmation rate from flown revisit legs, the start states, and the shell-route leg matrix.
# fit.sbatch [run_dir...] (container paths); default: every Stage 1 mission /work/missions/s1-*
source "$DMG_HERE/env.sh"; dmg_check || exit 1
S=/work/stage1
runs=("$@"); [ ${#runs[@]} -gt 0 ] || mapfile -t runs < <(cd "$DMG_WORK" && ls -d missions/s1-* | sed "s#^#/work/#")
dmg_py /root/dmg/tools/fit_travel.py $S/targets.json $S/travel.json $S/starts.json "${runs[@]}"
dmg_py /root/dmg/tools/candidates.py legs $S/targets.json $S/decoys.json $S/starts.json $S/legs.npz
