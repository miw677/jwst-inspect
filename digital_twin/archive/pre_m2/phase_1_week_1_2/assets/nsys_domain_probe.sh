#!/bin/bash
# Which Nsight trace domains can this Kit build start under?
#
#   ./assets/nsys_domain_probe.sh [run-id]
#
# The profiled lane's target hangs during extension startup and is killed at the window edge with nothing
# written, and the run cannot tell a hang from a slow launch by looking at the corpse. This runs the run's own
# latency probe under the profiler several times, changing only --trace, and reports for each attempt how far
# Kit got and whether the probe wrote its record. One job answers what a knob guess would take one job per
# guess to approach.
#
# Every attempt rides the shader cache of the run it borrows, so none of them is paying a cold compile, and the
# window is long enough that a launch which merely started slowly would still finish. Nothing it writes is
# evidence; the reports land in /data/scratch/$USER/logs.
set -uo pipefail
cd "$(dirname "$0")/.."

RUN="${1:-$(ls -1dt runs/*/outputs/capture/latency_spec_nsys_profile.json 2>/dev/null | head -1 | cut -d/ -f2)}"
[ -n "$RUN" ] || { echo "no run in runs/ has written an nsys probe spec yet" >&2; exit 2; }
SPEC="$PWD/runs/$RUN/outputs/capture/latency_spec_nsys_profile.json"
[ -f "$SPEC" ] || { echo "run $RUN has no outputs/capture/latency_spec_nsys_profile.json" >&2; exit 2; }
SRC="$PWD/runs/$RUN/src"
CONTRACT="$PWD/runs/$RUN/interface/kit_contract.json"
[ -f "$SRC/latency_probe.py" ] || { echo "run $RUN has no src/latency_probe.py" >&2; exit 2; }
[ -f "$CONTRACT" ] || { echo "run $RUN has no interface/kit_contract.json" >&2; exit 2; }

STAGE=$(python3 -c "import json,sys;print(json.load(open('$SPEC'))['stage'])")
CACHE="/data/shared/ov-cache/kit-6.0/$USER/latency_${RUN}_${STAGE}"
[ -d "$CACHE" ] || { echo "no warm shader cache at $CACHE; a cold compile would be mistaken for the hang" >&2; exit 2; }
NSYS="${DT_P1_NSYS_HOST_ROOT:-/usr/local/cuda-13.0/nsight-systems-2025.3.2}"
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
OUT="/data/scratch/$USER/logs/nsys_domain_probe_$(date -u +%Y%m%dT%H%M%SZ)"
WORK="/data/scratch/$USER/nsysprobe"
DURATION="${NSYS_PROBE_DURATION_S:-200}"
mkdir -p "$(dirname "$OUT")" "$WORK"

# The domain sets, coarsest first. The lane's stated evidence is the NVTX correlation and the CUDA timelines,
# so the question each attempt answers is how much of the rest can be carried on top of that.
SETS=(
  "full|cuda,cuda-hw,nvtx,vulkan,vulkan-annotations,opengl"
  "no_opengl|cuda,cuda-hw,nvtx,vulkan,vulkan-annotations"
  "no_vulkan|cuda,cuda-hw,nvtx"
  "nvtx_only|nvtx"
  "unprofiled|"
)

echo "run $RUN, stage $STAGE, cache $CACHE ($(du -sh "$CACHE" 2>/dev/null | cut -f1))"
echo "each attempt gets a ${DURATION}s window; an unprofiled launch of this stage measured 50s end to end"
echo "log ${OUT}.log"

for entry in "${SETS[@]}"; do
  name="${entry%%|*}"; domains="${entry#*|}"
  record="$WORK/${name}_record.json"
  rm -f "$record" "$WORK/${name}.nsys-rep"
  # A distinct spec per attempt: the probe writes its record to the path the spec names, and an attempt that
  # inherited another's record would report a launch it never made.
  python3 - "$SPEC" "$WORK" "$name" <<'PY'
import json, sys
spec_path, work, name = sys.argv[1:4]
spec = json.load(open(spec_path))
spec.update(kind=f"nsys_domain_{name}", record_path=f"{work}/{name}_record.json",
            out_png=f"{work}/{name}.png", repeat_png=f"{work}/{name}_repeat.png")
json.dump(spec, open(f"{work}/{name}_spec.json", "w"), indent=1)
PY
  if [ -n "$domains" ]; then
    inner="/opt/nsys-host/target-linux-x64/nsys profile --force-overwrite=true --trace=$domains --sample=none --duration=$DURATION --kill=sigkill -o $WORK/$name /isaac-sim/python.sh '$SRC/latency_probe.py'"
  else
    inner="/isaac-sim/python.sh '$SRC/latency_probe.py'"
  fi
  echo "=== attempt $name (${domains:-no profiler})"
  export LATENCY_SPEC="$WORK/${name}_spec.json"
  timeout $((DURATION + 240)) srun -p batch --qos="${GPU_QOS:-admin}" --gres=shard:user:"$SHARDS" --ntasks=1 --cpus-per-task=8 --mem=64G --time 00:20:00 \
    --job-name="p1_nsys_dom_$name" \
    --container-image="$IMAGE" --no-container-entrypoint --container-writable \
    --container-mounts="/data:/data,$CACHE:/isaac-sim/kit/cache,$OPTIX:$OPTIX,$NSYS:/opt/nsys-host" \
    --container-env=LATENCY_SPEC,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y \
    bash -c "unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV MPLBACKEND MPLCONFIGDIR;
             export DT_P1_KIT_CONTRACT='$CONTRACT';
             $inner" > "${OUT}_${name}.log" 2>&1
  code=$?
  last_ext=$(grep -o '\[ext: [^]]*\]' "${OUT}_${name}.log" | tail -1)
  last_kit=$(grep -oE '^\[[0-9]+\.[0-9]+s\]' "${OUT}_${name}.log" | tail -1)
  milestones=$(grep -c 'probe milestone' "${OUT}_${name}.log")
  if [ -f "$record" ]; then verdict="RECORD WRITTEN"; else verdict="no record"; fi
  echo "  exit $code, $verdict, $milestones milestone(s), Kit reached ${last_kit:-nothing} at ${last_ext:-no extension}"
  echo "$name|$code|$verdict|$milestones|${last_kit:-none}|${last_ext:-none}" >> "${OUT}.summary"
done

echo "--- summary ---"
cat "${OUT}.summary"
