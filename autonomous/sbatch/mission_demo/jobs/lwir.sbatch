#!/bin/bash
#SBATCH --job-name=md-lwir
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
# Thermal zoom frames in Group 1's environment: lwir.sbatch <run_dir> <out_dir> (host paths).
source "$MD_HERE/env.sh"
export PYTHONPATH=/data/groups/digital_twin/src:/data/groups/digital_twin/src/programs
"$MD_G1_PY" "$MD_CODE/tools/lwir_frames.py" "$@"
