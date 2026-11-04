#!/usr/bin/env bash
#SBATCH --job-name=nbv-chooser-gate-driver
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=24:00:00
#SBATCH --output=/data/scratch2/%u/nbv_chooser_gate_driver_%j.log
# Fly the 100-seed gate (seeds 50-149) through sbatch/gate_nbv_chooser.sbatch, keeping at most WINDOW flights of
# this set queued or running, so the member QOS submit cap (24 queued jobs) is never exceeded. Idempotent: a
# completed flight (status.json "completed") is skipped and a queued one is not resubmitted, so a requeued or
# restarted driver carries on.
# Failure limits, so a broken environment cannot loop: every flight job that leaves the queue without completing
# counts as a failed attempt, however early it died (a job Slurm cannot even start, for example because its log
# cannot be created, fails in 0 s and writes nothing). A seed that fails MAX_TRIES times (default 3) is recorded in
# <GATE_ROOT>/driver_failed.txt and not flown again by this driver; delete its line to retry it. After each failure
# the driver waits BACKOFF_S (default 60 s), doubling per consecutive failure up to 15 min. After MAX_FAILS_IN_ROW consecutive failures
# (default 6), or when GATE_ROOT has under MIN_FREE_MB free (default 2048) or cannot be written, the driver stops
# with exit 75 and submits nothing more.
# Runs on the CPU lane or on the login node, from autonomous/src/jwst_code. Put GATE_ROOT under
# "${JWST_SCRATCH_ROOT}/${USER}" (not the frozen /data/scratch):
#   GATE_ROOT=<dir> SCENE=jwst|simple LABEL=<track> BUNDLES=<b0>:...:<b4> [CONTROLLER=scripted] [WINDOW=1] \
#     sbatch -o <dir>/driver_%j.log sbatch/gate_nbv_chooser_driver.sh
set -u
: "${GATE_ROOT:?}" "${SCENE:?}" "${LABEL:?}"
CONTROLLER="${CONTROLLER:-ppo_nbv}"
WINDOW="${WINDOW:-1}"
FIRST="${FIRST:-50}"
LAST="${LAST:-149}"
MAX_TRIES="${MAX_TRIES:-3}"
MAX_FAILS_IN_ROW="${MAX_FAILS_IN_ROW:-6}"
MIN_FREE_MB="${MIN_FREE_MB:-2048}"
BACKOFF_S="${BACKOFF_S:-60}"
cd "${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
mkdir -p "${GATE_ROOT}/logs"
FAILED="${GATE_ROOT}/driver_failed.txt"
declare -A attempts pending
fails_in_row=0
name_of() { echo "g307-gate-${LABEL}-${SCENE}-$1"; }
completed() { grep -qs '"completed"' "${GATE_ROOT}/${SCENE}-$(printf %03d "$1")/status.json"; }
# If squeue itself fails, treat the seed as queued and the window as full, so a scheduler hiccup is not a failure.
queued() { local out; out=$(squeue -h -u "${USER}" -n "$(name_of "$1")" -o %i 2>/dev/null) || return 0; [ -n "${out}" ]; }
in_flight() {
    local out; out=$(squeue -h -u "${USER}" -o %j 2>/dev/null) || { echo "${WINDOW}"; return; }
    grep -c "^g307-gate-${LABEL}-${SCENE}-" <<< "${out}" || true
}
given_up() { grep -qsx "$1" "${FAILED}"; }
stop() { echo "$(date '+%F %T') STOPPING set ${LABEL}/${SCENE}: $1"; exit 75; }
writable() {
    local free_mb probe="${GATE_ROOT}/logs/.driver_probe_$$"
    free_mb=$(df -Pm "${GATE_ROOT}" | awk 'NR == 2 {print $4}')
    [ "${free_mb:-0}" -ge "${MIN_FREE_MB}" ] || { echo "${GATE_ROOT} has ${free_mb:-0} MB free (< ${MIN_FREE_MB})"; return 1; }
    head -c 65536 /dev/zero > "${probe}" 2>/dev/null && rm -f "${probe}" || { echo "${GATE_ROOT} cannot be written"; return 1; }
}
echo "$(date '+%F %T') driver job=${SLURM_JOB_ID:-login} set=${LABEL}/${SCENE} controller=${CONTROLLER} window=${WINDOW}" \
    "max_tries=${MAX_TRIES} max_fails_in_row=${MAX_FAILS_IN_ROW}"
while :; do
    remaining=0
    for seed in $(seq "${FIRST}" "${LAST}"); do
        if completed "${seed}"; then
            [ -n "${pending[$seed]:-}" ] && { unset "pending[$seed]"; fails_in_row=0; }
            continue
        fi
        given_up "${seed}" && continue
        remaining=$((remaining + 1))
        queued "${seed}" && continue
        if [ -n "${pending[$seed]:-}" ]; then
            # Its last job left the queue without completing.
            unset "pending[$seed]"
            fails_in_row=$((fails_in_row + 1))
            echo "$(date '+%F %T') seed ${seed} attempt ${attempts[$seed]} failed (${fails_in_row} in a row)"
            [ "${fails_in_row}" -ge "${MAX_FAILS_IN_ROW}" ] && stop "${fails_in_row} consecutive failed flights"
            if [ "${attempts[$seed]}" -ge "${MAX_TRIES}" ]; then
                echo "${seed}" >> "${FAILED}"
                remaining=$((remaining - 1))
                echo "$(date '+%F %T') seed ${seed} given up after ${attempts[$seed]} attempts"
                continue
            fi
            backoff=$(( BACKOFF_S * (1 << (fails_in_row - 1)) ))
            [ "${backoff}" -gt 900 ] && backoff=900
            sleep "${backoff}"
        fi
        [ "$(in_flight)" -ge "${WINDOW}" ] && continue
        why=$(writable) || stop "${why}"
        # The driver's own SLURM_* variables must not leak into the flight job (srun inside it reads them).
        unset_slurm=()
        for var in $(compgen -e | grep '^SLURM_'); do unset_slurm+=(-u "${var}"); done
        if job=$(env "${unset_slurm[@]}" SEED="${seed}" sbatch --parsable -J "$(name_of "${seed}")" \
                -o "${GATE_ROOT}/logs/${SCENE}-${seed}_%j.log" sbatch/gate_nbv_chooser.sbatch 2>&1); then
            attempts[$seed]=$(( ${attempts[$seed]:-0} + 1 ))
            pending[$seed]=1
            echo "$(date '+%F %T') seed ${seed} job ${job} attempt ${attempts[$seed]}"
        else
            echo "$(date '+%F %T') submit refused (${job}); retrying later"
            sleep 60
        fi
    done
    [ "${remaining}" -eq 0 ] && break
    sleep 20
done
echo "$(date '+%F %T') set ${LABEL}/${SCENE} done; failed: $(cat "${FAILED}" 2>/dev/null | tr '\n' ' ')"
