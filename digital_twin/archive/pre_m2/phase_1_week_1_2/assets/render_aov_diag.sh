#!/bin/bash
# Run assets/render_aov_diag.py in the run's own container, on the run's own stage, lighting and camera.
#
#   ./assets/render_aov_diag.sh [run-id] [spec-path]
#
# It borrows a finished run's tree rather than building one: the stage, the latency spec, the generated Kit
# application and src/kit_app.py are all already there, and reusing them is what makes the answer apply to the
# launch that failed rather than to a launch that resembles it. The shader cache of that run's own probe is
# mounted too, so this starts warm instead of paying the five-minute cold compile again.
#
# The second argument points it at a spec of your own, for asking the same questions about a stage the latency
# lane never renders. Write that spec outside the run tree: a run's own directory is its evidence, and a file a
# diagnostic dropped there would be indistinguishable from one the run produced.
#
# It requests slices of the shared team card through the batch queue, the same allocation the run itself uses.
# Nothing it writes is evidence; the report lands in /data/scratch/$USER/logs.
set -uo pipefail
cd "$(dirname "$0")/.."

RUN="${1:-$(ls -1dt runs/*/outputs/capture/latency_spec_*_cold_launch.json 2>/dev/null | head -1 | cut -d/ -f2)}"
[ -n "$RUN" ] || { echo "no run in runs/ has written a latency spec yet; there is nothing to reproduce" >&2; exit 2; }
SPEC="${2:-$(ls -1 "runs/$RUN"/outputs/capture/latency_spec_*_cold_launch.json 2>/dev/null | head -1)}"
[ -f "$SPEC" ] || { echo "no spec to run: ${2:-runs/$RUN/outputs/capture has no cold-launch latency spec}" >&2; exit 2; }
SRC="$PWD/runs/$RUN/src"
[ -f "$SRC/kit_app.py" ] || { echo "run $RUN has no src/kit_app.py, so its container application cannot be started" >&2; exit 2; }
CONTRACT="$PWD/runs/$RUN/interface/kit_contract.json"
[ -f "$CONTRACT" ] || { echo "run $RUN has no interface/kit_contract.json, which is what names the experience to start" >&2; exit 2; }

STAGE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['stage'])" "$SPEC")
# DIAG_CACHE names the shader cache to start from. Whether the cache is warm is a variable of the question in
# any launch whose first frames are what is being asked about, so it is settable rather than found.
CACHE="${DIAG_CACHE:-/data/shared/ov-cache/kit-6.0/$USER/latency_${RUN}_${STAGE}}"
[ -d "$CACHE" ] || CACHE="/data/shared/ov-cache/kit-6.0/$USER/render_aov_diag"
mkdir -p "$CACHE"
OPTIX="/usr/share/nvidia/nvoptix.bin"
# A slice is a fraction of a card and what the fraction is worth is a site knob: the same card was
# republished from 16 slices to 32 on 2026-08-10 and every slice count written down halved in meaning
# without being edited. So this asks for an amount and lets the site say how many slices that is.
SHARD_ENV="${SHARD_ENV:-/data/shared/project/gpu-shard.env}"
GPU_MEM_MIB="${GPU_MEM_MIB:-23440}"
SLICE_MIB="$(sed -n 's/^GPU_SHARD_BUDGET_MIB=//p' "$SHARD_ENV" 2>/dev/null)"
SLICE_MIB="${SLICE_MIB:-2930}"
SHARDS=$(( (GPU_MEM_MIB + SLICE_MIB - 1) / SLICE_MIB ))

IMAGE="/data/shared/containers/isaac-sim-6.0.1.sqsh"
OUT="/data/scratch/$USER/logs/render_aov_diag_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$(dirname "$OUT")"

# The script has to sit beside kit_app.py: Python puts the directory of the script it is given first on the
# import path, and that import is how the launch gets this run's application configuration. It is a visitor in
# that tree, so it leaves: a file in src/ that no step produced carries no provenance row, and packaging
# requires one for every path it finds. The bytecode the import writes goes with it.
cp assets/render_aov_diag.py "$SRC/render_aov_diag.py"
trap 'rm -f "$SRC/render_aov_diag.py" "$SRC"/__pycache__/render_aov_diag.*.pyc' EXIT

export DIAG_SPEC=$(readlink -f "$SPEC")
export DIAG_OUT="${OUT}.json"

echo "reproducing $STAGE from run $RUN"
echo "spec $SPEC"
echo "cache $CACHE ($(du -sh "$CACHE" 2>/dev/null | cut -f1) warm)"
echo "report ${OUT}.json, log ${OUT}.log"

srun -p batch --qos="${GPU_QOS:-admin}" --gres=shard:user:"$SHARDS" --ntasks=1 --cpus-per-task=8 --mem=64G --time 00:40:00 \
  --job-name=p1_aov_diag \
  --container-image="$IMAGE" --no-container-entrypoint --container-writable \
  --container-mounts="/data:/data,$CACHE:/isaac-sim/kit/cache,$OPTIX:$OPTIX" \
  --container-env=DIAG_SPEC,DIAG_OUT,DIAG_TIMING_FRAMES,DIAG_PRIME_FRAMES,DIAG_START_RENDERER,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y \
  bash -c "unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV MPLBACKEND MPLCONFIGDIR;
           export DT_P1_KIT_CONTRACT='$CONTRACT';
           /isaac-sim/python.sh '$SRC/render_aov_diag.py'" 2>&1 | tee "${OUT}.log"
code=${PIPESTATUS[0]}

echo "--- what each annotator held ---"
grep -E "^\[|^environment authored|^framing centre|^annotators attached|^settings |^extensions |^  .*brightest scene-linear|^--- which" "${OUT}.log" || true
exit "$code"
