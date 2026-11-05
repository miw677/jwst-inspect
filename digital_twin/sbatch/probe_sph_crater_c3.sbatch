#!/bin/bash
#SBATCH --job-name=c3-converge-probe
#SBATCH --partition=interactive
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
set -euo pipefail
# Bounded probe of the C3 shape ladder code path: verify the regenerated c3_a20 inputs against the reference run, then run c3_a30 and c3_a30_r<R>mm for a few hundred steps each while jwst-gpu-preflight samples the device. Submit from the package root:
#   sbatch --gres=shard:<type>:<n> --export=ALL,PROBE_GRES_TYPE=<type>,PROBE_ATTEMPT=<attempt>,PROBE_REFERENCE=<sph_crater_cp1b attempt>,DT_SPH_MATERIALS_ATTEMPT=<a>,DT_DAMAGE_SOURCES_ATTEMPT=<b> sbatch/probe_sph_crater_c3.sbatch
WT="${DT_PACKAGE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
GRES_TYPE="${PROBE_GRES_TYPE:?name the shard type the job holds}"
A="${PROBE_ATTEMPT:?allocate the probe attempt with tools/allocate_attempt.py}"
REF="${PROBE_REFERENCE:?name the sph_crater_cp1b attempt that holds the finished c3_a20}"
LARGE_MM="${PROBE_LARGE_MM:-15}"
PROBE_S="${GPU_PREFLIGHT_PROBE_S:-600}"
WARMUP_S="${GPU_PREFLIGHT_WARMUP_S:-60}"
# card types on which a running ladder-* job refuses the probe; the user card is shared with the ladder by owner decision D-apmc5-422
GUARD_TYPES="${PROBE_LADDER_GUARD_TYPES:-admin}"
# end fractions of the boundary return that give about 200 solver steps at 30 across: c3_a20 took 200 steps to 4.07e-8 s (its heartbeats.csv), dt scales with the spacing
FRAC_SMALL="${PROBE_FRAC_SMALL:-0.036}"
FRAC_LARGE="${PROBE_FRAC_LARGE:-$(python3 -c "print(f'{0.036 * 5 / $LARGE_MM:.4f}')")}"
# probed cases as space separated case:end_fraction pairs; at 20 across the same step count needs 1.5 times the fraction
CASES="${PROBE_CASES:-c3_a30:$FRAC_SMALL c3_a30_r${LARGE_MM}mm:$FRAC_LARGE}"
SAMPLE_S="${PROBE_GPU_SAMPLE_S:-1}"  # process VRAM cadence; the solver allocates its integrator copies within seconds of starting
if [[ ",$GUARD_TYPES," == *",$GRES_TYPE,"* ]] && squeue -h -t R -o '%j %b' | awk -v t="shard:$GRES_TYPE:" '$1 ~ /^ladder-/ && index($2, t)' | grep -q .; then
  echo "[c3-probe] refused: a ladder job runs on shard:$GRES_TYPE (guarded types $GUARD_TYPES)" >&2; squeue -h -t R -o '%i %j %b' >&2; exit 3
fi
export DT_ATTEMPT_ROOT="$A" DT_SPH_MATERIALS_ATTEMPT="${DT_SPH_MATERIALS_ATTEMPT:?name the sph_materials_v1 attempt}"
export DT_DAMAGE_SOURCES_ATTEMPT="${DT_DAMAGE_SOURCES_ATTEMPT:?name the damage_sources_v1 attempt}" DT_SPH_C3_ACROSS=20,30 DT_SPH_C3_RADIUS_MM="5,$LARGE_MM" DT_PACKAGE_ROOT="$WT"
export PYTHONPATH="$WT/src"
cd "$WT"
mkdir -p "$A/outputs/runs" "$A/logs"
UUID="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)"
echo "[c3-probe] job=$SLURM_JOB_ID gres=shard:$GRES_TYPE guarded=$GUARD_TYPES attempt=$A commit=$(git -C "$WT" rev-parse HEAD) large=${LARGE_MM}mm fracs=$FRAC_SMALL,$FRAC_LARGE smi='$(nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader)'"
[[ -e "$A/outputs/runs/c3_a20_ref" ]] || cp -al "$REF/outputs/runs/c3_a20" "$A/outputs/runs/c3_a20_ref"
"${DT_PYTHON:-/data/shared/env/miniforge3/envs/jwst-dt/bin/python}" -u tools/run_crater_case.py --experiment sph_crater_cp1b --attempt "$A" --materials-attempt "$DT_SPH_MATERIALS_ATTEMPT" --sources-attempt "$DT_DAMAGE_SOURCES_ATTEMPT" --case c3_a20 --run-name c3_a20_ref --verify-only
for spec in $CASES; do
  CASE="${spec%%:*}" FRAC="${spec#*:}"
  echo "[c3-probe] case $CASE end_frac=$FRAC sample_s=$SAMPLE_S"
  ( while [[ ! -s "$A/outputs/runs/$CASE/miluphcuda.output" ]]; do sleep 5; done
    jwst-gpu-preflight probe --seconds "$PROBE_S" --warmup-s "$WARMUP_S" --uuid "$UUID" --out "$A/logs/probe_${CASE}.json" ) &
  DT_GPU_SAMPLE_S="$SAMPLE_S" DT_SPH_END_FRAC_RETURN="$FRAC" DT_SPH_DUMPS=2 DT_SPH_CASES="$CASE" bash sbatch/run_sph_crater_c3_cases.sbatch
  wait
done
echo "[c3-probe] done $(date -u +%FT%TZ)"
