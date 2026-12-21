#!/bin/bash
#SBATCH --job-name=dmgt-tests
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# Actor tests (CPU): truth firewall and injected-trigger abort for the revisit phase and its choosers.
# tests.sbatch [policy.pt ...]: trained policies (container paths) are added to the firewall test.
source "$DMG_HERE/env.sh"; dmg_check || exit 1
rc=0
dmg_py /root/dmg/tests/test_firewall.py "$@" || rc=1
dmg_py /root/dmg/tests/test_abort.py 100 || rc=1
echo "tests rc=$rc"; exit $rc
