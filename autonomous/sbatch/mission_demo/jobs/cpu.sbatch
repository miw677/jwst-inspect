#!/bin/bash
#SBATCH --job-name=md-cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
# One CPU step outside the container: cpu.sbatch <script> <args...>
python3 "$@"
