#!/usr/bin/env bash
#SBATCH --job-name=nbv-chooser-gate-driver
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=24:00:00
#SBATCH --output=/data/scratch/%u/nbv_chooser_gate_driver_%j.log
# Fly the 100-seed gate (seeds 50-149) through sbatch/gate_nbv_chooser.sbatch, keeping at most WINDOW flights of
# this set queued or running, so the member QOS submit cap (24 queued jobs) is never exceeded. Idempotent: a
# completed flight (status.json "completed") is skipped and a queued one is not resubmitted, so a requeued or
# restarted driver carries on. A flight that fails twice is recorded in <GATE_ROOT>/driver_failed.txt.
# Runs on the CPU lane or on the login node, from autonomous/src/jwst_code:
#   GATE_ROOT=<dir> SCENE=jwst|simple LABEL=<track> BUNDLES=<b0>:...:<b4> [CONTROLLER=scripted] [WINDOW=1] \
#     sbatch sbatch/gate_nbv_chooser_driver.sh
set -u
: "${GATE_ROOT:?}" "${SCENE:?}" "${LABEL:?}"
CONTROLLER="${CONTROLLER:-ppo_nbv}"
WINDOW="${WINDOW:-1}"
FIRST="${FIRST:-50}"
LAST="${LAST:-149}"
cd "${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
mkdir -p "${GATE_ROOT}/logs"
declare -A attempts
name_of() { echo "g307-gate-${LABEL}-${SCENE}-$1"; }
completed() { grep -qs '"completed"' "${GATE_ROOT}/${SCENE}-$(printf %03d "$1")/status.json"; }
queued() { squeue -h -u "${USER}" -n "$(name_of "$1")" -o %i 2>/dev/null | grep -q .; }
in_flight() { squeue -h -u "${USER}" -o %j 2>/dev/null | grep -c "^g307-gate-${LABEL}-${SCENE}-" || true; }
echo "$(date '+%F %T') driver job=${SLURM_JOB_ID:-login} set=${LABEL}/${SCENE} controller=${CONTROLLER} window=${WINDOW}"
while :; do
    remaining=0
    for seed in $(seq "${FIRST}" "${LAST}"); do
        completed "${seed}" && continue
        remaining=$((remaining + 1))
        queued "${seed}" && continue
        tries=${attempts[$seed]:-0}
        if [ -f "${GATE_ROOT}/${SCENE}-$(printf %03d "${seed}")/gate_measure.json" ] && [ "${tries}" -ge 2 ]; then
            grep -qx "${seed}" "${GATE_ROOT}/driver_failed.txt" 2>/dev/null || echo "${seed}" >> "${GATE_ROOT}/driver_failed.txt"
            remaining=$((remaining - 1))
            continue
        fi
        [ "$(in_flight)" -ge "${WINDOW}" ] && continue
        # The driver's own SLURM_* variables must not leak into the flight job (srun inside it reads them).
        unset_slurm=()
        for var in $(compgen -e | grep '^SLURM_'); do unset_slurm+=(-u "${var}"); done
        if job=$(env "${unset_slurm[@]}" SEED="${seed}" sbatch --parsable -J "$(name_of "${seed}")" \
                -o "${GATE_ROOT}/logs/${SCENE}-${seed}_%j.log" sbatch/gate_nbv_chooser.sbatch 2>&1); then
            attempts[$seed]=$((tries + 1))
            echo "$(date '+%F %T') seed ${seed} job ${job} attempt ${attempts[$seed]}"
        else
            echo "$(date '+%F %T') submit refused (${job}); retrying later"
            sleep 60
        fi
    done
    [ "${remaining}" -eq 0 ] && break
    sleep 20
done
echo "$(date '+%F %T') set ${LABEL}/${SCENE} done; failed: $(cat "${GATE_ROOT}/driver_failed.txt" 2>/dev/null | tr '\n' ' ')"
