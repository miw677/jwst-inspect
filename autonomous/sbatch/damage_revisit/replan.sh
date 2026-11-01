#!/bin/bash
# replan.sh [jobid]: re-measure a running camera mission and rewrite plans/fly-camera.json from it (the scheduler
# refuses a plan file older than 12 h). VRAM: peak used_memory of the job's own processes (scontrol listpids), sampled
# every 10 s for about 7 min; SM use from jwst-gpu-preflight probe; wall s per simulated s from the newest finished
# camera mission. Default job: the first running batch dmg-fly job. Evidence goes to $DMG_WORK/measure.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
P="$DMG_HERE/plans/fly-camera.json"; M="$DMG_WORK/measure"; mkdir -p "$M"
J=${1:-$(squeue -u "$USER" -h -t RUNNING -p batch -n dmg-fly -o %i | head -1)}
[ -n "$J" ] || { echo "no running camera mission to measure"; exit 1; }
srun --jobid="$J" --overlap jwst-gpu-preflight probe --seconds 120 --out "$M/probe_$J.json" > "$M/probe_$J.log" 2>&1 &
for i in $(seq 1 40); do
  [ -z "$(squeue -h -j "$J")" ] && break
  pids=$(scontrol listpids "$J" 2>/dev/null | awk 'NR > 1 {print $1}' | paste -sd'|')
  [ -n "$pids" ] && nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -E "^($pids)," | sed "s/^/$(date +%s) /" >> "$M/vram_$J.txt" || true
  sleep 10
done
wait
S=$(ls -t "$DMG_WORK"/missions/{fc,s3,s1}-*/score.json 2>/dev/null | while read -r f; do grep -q '"arm": "camera"' "$f" && echo "$f" && break; done)
python3 - "$P" "$J" "$S" "$M" <<"PY"
import json, sys
p, j, s, m = sys.argv[1:]
vram = max(int(l.split(",")[1].split()[0]) for l in open(f"{m}/vram_{j}.txt") if "," in l)
sm = json.load(open(f"{m}/probe_{j}.json"))["sm_median"]
sc = json.load(open(s)); k = sc["wall_loop_s"] / sc["sim_t_s"]; wall = int(round(k * 8700, -2)); name = s.split("/")[-2]
d = json.load(open(p))
d["per_worker_vram_mib"] = {"value": vram, "source": f"peak used_memory of job {j}'s own processes (scontrol listpids) from nvidia-smi --query-compute-apps every 10 s ({m}/vram_{j}.txt)"}
d["single_worker_profile"] = {"unit_wall_s": {"value": wall, "source": f"{name}: {sc['wall_loop_s']:.0f} s wall loop for {sc['sim_t_s']:.0f} simulated s ({k:.2f} wall s per simulated s, missions/{name}/score.json) x 8,700 simulated s per full mission"},
                              "gpu_util_pct": {"value": sm, "source": f"jwst-gpu-preflight probe sm_median during job {j}, {m}/probe_{j}.json (device shared)"}}
d["expected_wall_s"] = {"value": wall, "source": f"1 mission x {wall:,} s from {name}"}
d["bottleneck_evidence"] = f"one mission peaks at {vram:,} MiB (7 slices x 2.9 GiB = 20.4 GiB); one simulation per process, device at {sm:.0f} % SM, so one worker per job"
open(p, "w").write(json.dumps(d, indent=2) + "\n")
PY
jwst-gpu-plan check "$P"
