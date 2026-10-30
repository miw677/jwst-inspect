#!/bin/bash
#SBATCH --job-name=dmg-py
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# One python step of the damage package (paths are container paths): py.sbatch tools/<script>.py <args...>
source "$DMG_HERE/env.sh"; dmg_check || exit 1
dmg_py "/root/dmg/$1" "${@:2}"
