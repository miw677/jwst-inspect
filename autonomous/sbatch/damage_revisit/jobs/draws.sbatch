#!/bin/bash
#SBATCH --job-name=dmg-draws
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:30:00
# Pre-registered decoy draws (prereg/PREREG-v1.md section 2) -> /work/draws: draws K1-K5, reference draws W (the
# workstation decoy file) and R (DMG_REF_DECOYS, the 31 Oct first-flight decoy order), coverage looks over the truth
# Stage 1 missions, revisit start points of the flown missions, and the leg matrix. CPU only (DMG_DEVICE=cpu).
source "$DMG_HERE/env.sh"; dmg_check || exit 1
O=/work/draws; S=/work/stage1; R=${DMG_REF_DECOYS:-/work/ref-r1/archive/v3/dmg-data/decoys.json}
mkdir -p "$DMG_WORK/draws"
set -e; export DMG_DEVICE=cpu
dmg_py /root/dmg/tools/decoy_draws.py draws $S/tris.npz $S/targets.json $O
dmg_py /root/dmg/tools/decoy_draws.py refs $O W=$S/decoys.json R=$R
dmg_py /root/dmg/tools/decoy_draws.py merge $O
mapfile -t t1 < <(cd "$DMG_WORK" && ls -d missions/t1-* | sed "s#^#/work/#")
mapfile -t runs < <(cd "$DMG_WORK" && ls -d missions/[ts][13]-* | sed "s#^#/work/#")
dmg_py /root/dmg/tools/looks.py /pack/labels/damage_labels.csv $S/tris.npz $S/targets.json $O/all-decoys.json $O/looks.json "${t1[@]}" --device cpu
dmg_py /root/dmg/tools/decoy_draws.py starts $O/starts-named.json "${runs[@]}" --list $S/starts.json cam --alias truthA=t1-dev000 truthB=t1-dev001
dmg_py /root/dmg/tools/decoy_draws.py legs $S/targets.json $O $O/starts-named.json
