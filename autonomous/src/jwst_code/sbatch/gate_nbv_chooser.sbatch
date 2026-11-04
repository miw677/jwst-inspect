#!/usr/bin/env bash
#SBATCH --job-name=nbv-chooser-gate
#SBATCH --partition=interactive
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/data/scratch2/%u/nbv_chooser_gate_%A_%a.log
# One bounded gate flight per array task, the qualification recipe's flight (CONTINUOUS=0, EPISODES=1,
# MAX_STEPS=8000, directional survey, an abort injected at step 600 on seeds 54, 59, ..., 149), flown by the
# PPO viewpoint chooser or, for a reference, by Scripted. The array index is the scenario seed.
#
#   GATE_ROOT=<dir> SCENE=jwst|simple BUNDLES=<b0>:<b1>:<b2>:<b3>:<b4> \
#     sbatch --array=50-55%2 sbatch/gate_nbv_chooser.sbatch          # a few seeds
#   (all 100 seeds: sbatch/gate_nbv_chooser_driver.sh, which stays within the member QOS submit cap)
#
# BUNDLES lists one chooser.pt per training seed; seed block k (50+20k ... 69+20k) flies bundle k, so 100 seeds
# give 20 held-out episodes per training seed. CONTROLLER=scripted (no BUNDLES) flies the matched reference.
# Submit from autonomous/src/jwst_code. Measured: about 100 s of wall per flight on 1 shard (peak VRAM 0.7 GB of
# a 2.9 GB slice, peak RSS 2.1 GB, about 1.2 cores busy); a Scripted flight on 1 shard and 4 CPUs is byte-identical to
# the baseline-of-record flight.
set -uo pipefail
SEED="${SEED:-${SLURM_ARRAY_TASK_ID:?array index is the seed}}"
SCENE="${SCENE:?jwst or simple}"
GATE_ROOT="${GATE_ROOT:?output root}"
CONTROLLER="${CONTROLLER:-ppo_nbv}"
TREE="${INSPECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${TREE}"

unset GROUP1_SCENE_MODE POLICY_CHECKPOINT PPO_CHECKPOINT
case "${SCENE}" in
    jwst) export SCENE_SOURCE=group1 GROUP1_SCENE_MODE=jwst ;;
    simple) export SCENE_SOURCE=simple ;;
    *) echo "SCENE must be jwst or simple" >&2; exit 64 ;;
esac
if [[ "${CONTROLLER}" == "ppo_nbv" ]]; then
    IFS=: read -r -a bundles <<< "${BUNDLES:?colon-separated chooser bundles, one per training seed}"
    block=$(( (SEED - 50) / 20 ))
    (( block >= 0 && block < ${#bundles[@]} )) || { echo "no bundle for seed ${SEED}" >&2; exit 64; }
    export POLICY_CHECKPOINT="${bundles[$block]}"
fi
ABORT_EVERY=0
(( (SEED - 49) % 5 == 0 )) && ABORT_EVERY=1
export CONTROLLER SEED ABORT_EVERY
export CONTINUOUS=0 EPISODES=1 MAX_STEPS=8000 ABORT_TRIGGER_STEP=600 GATE_MIN_EPISODES=1 REQUIRE_GREEN=0 RUN_CONFIG=
export OUT_DIR="${GATE_ROOT}/${SCENE}-$(printf %03d "${SEED}")"
if [[ -f "${OUT_DIR}/status.json" ]] && grep -q '"completed"' "${OUT_DIR}/status.json"; then
    echo "already completed: ${OUT_DIR}"; exit 0
fi
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"
echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} head=$(git rev-parse --short HEAD 2>/dev/null) scene=${SCENE} seed=${SEED} controller=${CONTROLLER} abort=${ABORT_EVERY} checkpoint=${POLICY_CHECKPOINT:-none}"
started=$(date +%s)
bash sbatch/run_batch.sbatch --set "survey_mode=\"directional\""
rc=$?
printf '{"launcher_exit": %d, "wall_s": %d, "job_id": "%s", "seed": %d, "scene": "%s", "controller": "%s", "checkpoint": "%s"}\n' \
    "${rc}" "$(( $(date +%s) - started ))" "${SLURM_JOB_ID:-}" "${SEED}" "${SCENE}" "${CONTROLLER}" "${POLICY_CHECKPOINT:-}" \
    > "${OUT_DIR}/gate_measure.json"
exit ${rc}
