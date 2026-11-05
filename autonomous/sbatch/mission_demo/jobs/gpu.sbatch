#!/bin/bash
#SBATCH --job-name=md-gpu
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# One python step in the Isaac Sim container: gpu.sbatch <container path of the script> <args...>
source "$MD_HERE/env.sh"; dmg_check || exit 1
dmg_py "$@"
