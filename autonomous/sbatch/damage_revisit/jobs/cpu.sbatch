#!/bin/bash
#SBATCH --job-name=dmgt-cpu
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# One CPU-only python step of the damage package (container paths): cpu.sbatch tools/<script>.py <args...>
source "$DMG_HERE/env.sh"; dmg_check || exit 1
dmg_py "/root/dmg/$1" "${@:2}"
