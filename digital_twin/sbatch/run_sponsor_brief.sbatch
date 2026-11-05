#!/bin/bash
#SBATCH -J dt-sponsor-brief
#SBATCH -p batch
#SBATCH --gres=shard:16
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH -o /data/scratch2/%u/logs/dt_sponsor_brief_%j.log

# Build the sponsor brief from published scenes, published proof notebooks and the sealed v7 release evidence: exploded views, frame-locked orbits, the photo triptych,
# version strips, inspector stills, figures, the film, the staged markdown and the PDF, each step logged and the chain stopped at the first failure.
#   ATT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment sponsor_brief_v1 | tail -1)
#   BRIEF_GPU_UUID=<granted card> BRIEF_SESSION_ATTEMPT=<observatory attempt holding the session encounters and heartbeat> BRIEF_SESSION=<release session id>
#   BRIEF_RELEASE_EVIDENCE=<sealed release evidence directory> BRIEF_LIVE_DIR=<sealed live recordings> BRIEF_TOUR_START=<UTC> BRIEF_TOUR_END=<UTC>
#   BRIEF_STILLS_SESSION and BRIEF_STILLS_INTERVALS name an earlier session and its track_intervals.csv when the stills come from another session than the release
#   DT_ATTEMPT_ROOT=$ATT sbatch --comment="$(jwst-gpu-plan comment plan.json)" sbatch/run_sponsor_brief.sbatch
set -uo pipefail

PY="${DT_NOTEBOOK_BIN:-/data/shared/env/miniforge3/envs/jwst-dt/bin}/python"
PKG="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
STEPS="${BRIEF_STEPS:-explode orbit triptych strips stills figures film stage pdf}"
STILLS_SESSION="${BRIEF_STILLS_SESSION:-${BRIEF_SESSION:-}}"
STILLS_INTERVALS="${BRIEF_STILLS_INTERVALS:-${BRIEF_RELEASE_EVIDENCE:-}/track_acceptance/track_intervals.csv}"
NOTEBOOK="${BRIEF_DAMAGE_NOTEBOOK:-/data/groups/digital_twin/docs/notebooks/damage_detection_v2_full_d2ca5d/damage_detection_v2.ipynb}"
QUERY=uuid,name,memory.total,ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure

if [ -z "${SLURM_JOB_ID:-}" ] || [[ "${BRIEF_GPU_UUID:-}" != GPU-* ]]; then
  echo "dt sponsor brief refused: a scheduled GPU grant and its BRIEF_GPU_UUID are required" >&2
  exit 2
fi
if [ -z "${DT_ATTEMPT_ROOT:-}" ] || [ ! -f "${DT_ATTEMPT_ROOT}/attempt.json" ]; then
  echo "dt sponsor brief refused: DT_ATTEMPT_ROOT must name an allocated attempt root (tools/allocate_attempt.py)" >&2
  exit 2
fi
for name in BRIEF_SESSION_ATTEMPT BRIEF_SESSION BRIEF_RELEASE_EVIDENCE BRIEF_LIVE_DIR BRIEF_TOUR_START BRIEF_TOUR_END; do
  [ -n "${!name:-}" ] || { echo "dt sponsor brief refused: $name is required" >&2; exit 2; }
done
export CUDA_VISIBLE_DEVICES="$BRIEF_GPU_UUID"
jwst-gpu-budget || exit $?
export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"
export DT_CONTAINER_MOUNTS="${DT_CONTAINER_MOUNTS:-/data,$HOME}"
OUT="$DT_ATTEMPT_ROOT/outputs"
LOGS="$DT_ATTEMPT_ROOT/logs"
mkdir -p "$OUT/figures" "$LOGS"
cd "$PKG"
echo "dt sponsor brief start $(date -u +%FT%TZ) job $SLURM_JOB_ID steps [$STEPS] attempt $DT_ATTEMPT_ROOT session $BRIEF_SESSION stills_session $STILLS_SESSION stills_intervals $STILLS_INTERVALS source $(git rev-parse HEAD)"
nvidia-smi --query-gpu=$QUERY --format=csv > "$LOGS/brief_ecc_start.csv"
cat "$LOGS/brief_ecc_start.csv"

run() {
  local name=$1; shift
  echo "[BRIEF $name start] $(date -u +%FT%TZ)"
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "[BRIEF $name done] rc=$rc $(date -u +%FT%TZ) $(tail -1 "$LOGS/$name.log" | cut -c1-200)"
  [ $rc -eq 0 ] || { tail -20 "$LOGS/$name.log"; exit $rc; }
}

for STEP in $STEPS; do
  case $STEP in
    explode) run explode "$PY" tools/brief/explode.py --targets jwst,roman --out-dir "$OUT/exploded" ;;
    orbit) run orbit "$PY" tools/brief/orbit.py --out-dir "$OUT/orbits" ;;
    triptych) run triptych env BRIEF_FIT_START_AZIMUTH_DEG="${BRIEF_FIT_START_AZIMUTH_DEG:--60,-30,0,30,60}" BRIEF_FIT_START_ELEVATION_DEG="${BRIEF_FIT_START_ELEVATION_DEG:--45,-15,15,45}" \
        BRIEF_FIT_START_ROLL_DEG="${BRIEF_FIT_START_ROLL_DEG:--30,0,30}" BRIEF_FIT_RESAMPLE_FACTORS="${BRIEF_FIT_RESAMPLE_FACTORS:-1.0,0.83}" "$PY" tools/brief/triptych.py --photos jwst_chamber_a_2017 --out-dir "$OUT/triptychs" ;;
    strips)
      for TARGET in jwst roman inspector; do
        run "strip_$TARGET" env DT_COMPARE_WIDTH="${DT_COMPARE_WIDTH:-3840}" DT_COMPARE_HEIGHT="${DT_COMPARE_HEIGHT:-2160}" DT_COMPARE_WORKERS="${DT_COMPARE_WORKERS:-2}" "$PY" tools/render_version_comparison.py "config/brief/version_strip_${TARGET}_v1.json" --out-dir "$OUT/version_strips/$TARGET"
        run "strip_${TARGET}_figure" "$PY" tools/brief/version_strip.py --spec "config/brief/version_strip_${TARGET}_v1.json" --run-dir "$OUT/version_strips/$TARGET" --view three_quarter --out "$OUT/figures/version_strip_$TARGET.png"
      done ;;
    stills) run stills "$PY" tools/brief/inspector_stills.py --attempt "$BRIEF_SESSION_ATTEMPT" --session "$STILLS_SESSION" --out-dir "$OUT/stills" --intervals "$STILLS_INTERVALS" ;;
    figures)
      run tracking_figure "$PY" tools/brief/plot_tracking.py --acceptance "$BRIEF_RELEASE_EVIDENCE/track_acceptance" --out "$OUT/figures/tracking_error.png"
      run performance_figure "$PY" tools/brief/plot_performance.py --heartbeat "$BRIEF_SESSION_ATTEMPT/outputs/performance/$BRIEF_SESSION/heartbeat.csv" --start "$BRIEF_TOUR_START" --end "$BRIEF_TOUR_END" --window "v7 tour, JWST and Roman" --out "$OUT/figures/performance.png"
      run thermal_figure "$PY" tools/brief/notebook_figure.py --notebook "$NOTEBOOK" --comment "draw the wide thermal lens beside the zoom" --out "$OUT/figures/thermal_windows.png"
      run vehicle_figure "$PY" tools/brief/notebook_figure.py --notebook "$NOTEBOOK" --comment "draw the vehicle sheet with numbered mounts" --out "$OUT/figures/vehicle_sheet.png"
      run stills_figure "$PY" tools/brief/stills_grid.py --stills-dir "$OUT/stills" --out "$OUT/figures/stills_grid.png" ;;
    film) run film "$PY" tools/brief/compose_film.py config/brief/film_brief_v1.json --root brief="$OUT" --root live="$BRIEF_LIVE_DIR" --root release="$BRIEF_RELEASE_EVIDENCE" --out "$OUT/film/sponsor_film_v1.mp4" ;;
    stage) run stage "$PY" tools/brief/stage_brief.py --root brief="$OUT" --root release="$BRIEF_RELEASE_EVIDENCE" --out "$OUT/brief_stage" ;;
    pdf) run pdf "$PY" tools/brief/export_pdf.py --staged "$OUT/brief_stage" --out "$OUT/pdf/sponsor_brief_v1.pdf" ;;
    *) echo "dt sponsor brief refused: unknown step $STEP" >&2; exit 2 ;;
  esac
done
nvidia-smi --query-gpu=$QUERY --format=csv > "$LOGS/brief_ecc_end.csv"
cat "$LOGS/brief_ecc_end.csv"
echo "dt sponsor brief done $(date -u +%FT%TZ)"
