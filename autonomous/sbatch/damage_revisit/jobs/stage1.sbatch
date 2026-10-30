#!/bin/bash
#SBATCH --job-name=dmg-stage1
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Stage 1 known-target preparation: telescope triangles of the flown scene, revisit feasibility of every drawn site of
# the fault pack's flagship scene, one revisit pose per resolvable site, and healthy decoys with matched poses.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
S=/work/stage1
dmg_py /root/dmg/tools/audit.py extract /root/o2/scene/space_supported.usdc $S/tris.npz
dmg_py /root/dmg/tools/audit.py revisit /pack/labels/damage_labels.csv $S/tris.npz $S/revisit60.json 60
dmg_py /root/dmg/tools/plan_targets.py $S/revisit60.json $S/targets.json
dmg_py /root/dmg/tools/candidates.py decoys $S/tris.npz $S/targets.json $S/decoys.json --n 60
