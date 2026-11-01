#!/usr/bin/env bash
# Kill/resume drill for the PPO viewpoint chooser under Slurm (G3-07): job A trains a run root and is cancelled
# once update KILL_AT is durable; job B resumes the same root to the end; job C trains an identical root without
# interruption. The drill passes when B's per-update log and final weights equal C's exactly.
# Run from autonomous/src/jwst_code on the login node (it only submits and polls):
#   bash sbatch/drill_nbv_chooser.sh <drill dir>
set -u
DRILL="${1:?drill directory}"
KILL_AT="${KILL_AT:-12}"
PY="${ISAACLAB_ROOT:-/data/shared/env/IsaacLab}/env_isaaclab/bin/python"
CONFIG='{"num_envs":64,"bc_episodes":64,"bc_epochs":5,"validation_interval":10,"validation_episodes":64,"save_interval":4}'
ARGS=(--seed 7 --track oracle --start cloned --iterations 40 --config "${CONFIG}")
mkdir -p "${DRILL}"
submit() {  # submit <name> <root>
    sbatch --parsable -c 4 --mem=8G -t 00:30:00 -J "nbv-drill-$1" -o "${DRILL}/job_$1_%j.log" \
        sbatch/train_nbv_chooser.sbatch "$2" "${ARGS[@]}"
}
done_iters() { "${PY}" -c "import json,sys; print(json.load(open(sys.argv[1]))['iteration'])" "$1/heartbeat.json" 2>/dev/null || echo 0; }
wait_gone() { while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 5; done; }

C=$(submit uninterrupted "${DRILL}/uninterrupted"); echo "$(date +%T) job C ${C} (uninterrupted)"
A=$(submit a "${DRILL}/resumed"); echo "$(date +%T) job A ${A}"
while squeue -h -j "${A}" 2>/dev/null | grep -q .; do
    n=$(done_iters "${DRILL}/resumed")
    if [ "${n}" -ge "${KILL_AT}" ] && [ -f "${DRILL}/resumed/checkpoints/model_$(printf %04d $(( n / 4 * 4 ))).pt" ]; then
        echo "$(date +%T) ${n} updates durable; cancelling A"; scancel "${A}"; break
    fi
    sleep 2
done
wait_gone "${A}"
echo "$(date +%T) after A: $(done_iters "${DRILL}/resumed") updates in the log"
B=$(submit b "${DRILL}/resumed"); echo "$(date +%T) job B ${B} (resume)"
wait_gone "${B}"; wait_gone "${C}"
"${PY}" -B - "${DRILL}" <<'EOF'
import json, sys
from pathlib import Path
import torch
drill = Path(sys.argv[1])
def rows(root):
    return [{k: v for k, v in json.loads(x).items() if k != "wall_s"}
            for x in (drill / root / "progress.jsonl").read_text().splitlines()]
a, b = rows("resumed"), rows("uninterrupted")
iters = [r["iteration"] for r in a]
fa = torch.load(drill / "resumed/checkpoints/final.pt", weights_only=False)
fb = torch.load(drill / "uninterrupted/checkpoints/final.pt", weights_only=False)
same_weights = all(torch.equal(fa["model"][k], fb["model"][k]) for k in fb["model"])
same_optimizer = all(torch.equal(x, y) for s, t in zip(fa["optimizer"]["state"].values(), fb["optimizer"]["state"].values())
                     for x, y in zip(s.values(), t.values()) if torch.is_tensor(x))
events = [json.loads(x) for x in (drill / "resumed/events.jsonl").read_text().splitlines()]
# A killed job may have logged updates after its last checkpoint; the resumed job repeats those from the checkpoint.
resumed_at = events[0]["iteration"]
kept = [r for i, r in enumerate(a) if not (r["iteration"] > resumed_at and r["iteration"] in iters[i + 1:])]
report = {"schema": "nbv-chooser-drill-v1", "resumed_from_iteration": resumed_at, "events": events,
          "logged_rows": len(a), "rows_after_dedup": len(kept), "uninterrupted_rows": len(b),
          "progress_identical": kept == b, "final_weights_identical": same_weights,
          "final_optimizer_identical": same_optimizer,
          "final_state": json.loads((drill / "resumed/state.json").read_text())["state"]}
report["passed"] = report["progress_identical"] and same_weights and same_optimizer
(drill / "drill.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
EOF
sacct -j "${A},${B},${C}" -X -o JobID,JobName%22,State,Elapsed -n
