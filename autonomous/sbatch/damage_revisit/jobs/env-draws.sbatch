#!/bin/bash
#SBATCH --job-name=dmg-envdraws
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Stage 3 environment across the decoy draws (prereg/PREREG-v1.md sections 3-4), CPU only: replay of the flown
# missions, delta-v fit, evaluation at T = 1800 s and mixed windows, and the delta-v-capped evaluation.
# Output: /work/draws/{replay,dv,env-draws,env-draws-dv}.json
source "$DMG_HERE/env.sh"; dmg_check || exit 1
O=/work/draws; S=/work/stage1; P=/work/policies; C=/work/detector/v1/cue_table.json
set -e
mapfile -t runs < <(cd "$DMG_WORK" && ls -d missions/[ts][13]-* ref-r1/s3det/runs/[de]3-* 2>/dev/null | sed "s#^#/work/#")
pol=($P/policy-seed5{0,1,2,3,4}.pt)
dmg_py /root/dmg/tools/env_draws.py replay $O $S/travel.json $O/replay.json "${pol[@]}" --runs "${runs[@]}"
dmg_py /root/dmg/tools/env_draws.py dvfit $O $S/travel.json $O/dv.json "${runs[@]}"
dmg_py /root/dmg/tools/env_draws.py eval $O $S/travel.json $C $S/targets.json $O/env-draws.json "${pol[@]}"
dmg_py /root/dmg/tools/env_draws.py eval $O $S/travel.json $C $S/targets.json $O/env-draws-dv.json "${pol[@]}" --dv $O/dv.json --dv-budget 1.0
