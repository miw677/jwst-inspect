#!/bin/bash
#SBATCH --job-name=cnav-tests
#SBATCH --partition=interactive
#SBATCH --gres=shard:user:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# Unit tests for the estimator, the fail-soft supervisor and the mission rules.
source "$CNAV_HERE/env.sh"; cnav_check || exit 1
cnav_srun bash -c 'rc=0; for t in tests/test_*.py; do echo "== $t"; /root/isaacpy.sh "$t" || rc=1; done; echo "tests rc=$rc"; exit $rc'
