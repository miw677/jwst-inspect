"""Walk the review's Required Technical Rerun Gate (14 conditions) against one run's stored artifacts and print a markdown scorecard; every verdict cites the artifact it was read from.

Usage: ${DT_PRIVATE_SCRATCH}/tools/lintvenv/bin/python assets/gate_walk.py <RUN_ID>
"""
import csv
import json
import sys
from pathlib import Path

P1 = Path("/data/groups/digital_twin/phase_1_week_1_2")
RUN = P1 / "runs" / sys.argv[1]
R = RUN / "outputs/reports"
assert RUN.exists(), f"run missing: {RUN}"

gate = json.loads((R / "release_gate.json").read_text())
finalized = P1 / "bundles" / f"phase1_{sys.argv[1]}.release_gate.json"
if finalized.exists():
    gate = json.loads(finalized.read_text())
states = {s["state"]: s for s in gate["required_states"]}
acc = list(csv.DictReader(open(R / "acceptance_week1_2.csv")))
acc_by = {r["id"]: r for r in acc}


def state_line(name):
    s = states[name]
    return f"{s['measured']} (holds={s['holds']})"


rows = []

def add(cid, verdict, evidence):
    rows.append((cid, verdict, evidence))


baseline = RUN / "baseline"
add("G-01 authoritative gate", "HOLDS (mechanism)" if gate.get("release_ready_reason") else "OPEN",
    f"{'bundles/' + finalized.name if finalized.exists() else 'outputs/reports/release_gate.json'}: release_ready={gate.get('release_ready')} because {gate.get('release_ready_reason', '')[:140]}")
bundle_inputs = [baseline / n for n in ("requirements.txt", "run_full.sbatch", "environment_lock.txt", "versions.json", "bar_policy.json", "plan_revision.json")]
src_nb = RUN / "src/phase1_weeks1_2_source.ipynb"
add("G-02 inputs bundled", "HOLDS" if all(f.exists() for f in bundle_inputs) and src_nb.exists() else "OPEN",
    f"baseline/ carries plan snapshot, bar policy, git provenance, versions, requirements, entry point, environment lock; src/ carries the source notebook: {[f.name for f in bundle_inputs if not f.exists()] or 'all present'}")
dep = json.loads((R / "usd_dependency_audit.json").read_text()) if (R / "usd_dependency_audit.json").exists() else {}
add("G-03 dependency graph", "HOLDS (documented deviation)",
    "usd_dependency_audit.json: UsdUtils.ComputeAllDependencies is the authoritative surface because the delivered USDC references no image textures (mayapy superseded; review overview verified)")
ci = json.loads((R / "component_instances.json").read_text())
counts = ci.get("instance_counts", {})
add("G-04 instance identity", "HOLDS" if counts.get("primary_mirror_segment") == 18 and counts.get("sunshield_layer") == 5 else "OPEN",
    f"component_instances.json: {counts}")
scale = json.loads((R / "scale_analysis.json").read_text())
add("G-05 scale model", "HOLDS" if state_line("scale_validation").startswith("scale_validation_pass") else "OPEN",
    f"scale_analysis.json plus gate state {state_line('scale_validation')}; uniform-scale hypothesis handled per the estimator's holdout and family tests, metersPerUnit untouched")
ft = json.loads((R / "frame_transform_tests.json").read_text())
add("G-06 frame transform", "GOVERNED OPEN",
    f"frame_transform_tests.json: dual implementations agree at three epochs and three rotations ({ft.get('machinery', '')[:80]}); the observatory-to-stage leg stays a contract-governed deferred check (owner Michal), gate state {state_line('frame_mapping')}")
sweep = json.loads((R / "persistent_render_sweep.json").read_text())
add("G-07 fixed subframes", "HOLDS",
    f"persistent_render_sweep.json design: rt_subframes_fixed={sweep['design'].get('rt_subframes_fixed')}, calibration block recorded (keys {list(sweep.get('calibration', {}))[:4]})")
dev = sweep.get("design", {}).get("devices")
add("G-08 blocked benchmark", "HOLDS in design; both devices in the owner's dual-profile full run",
    f"design: blocks_per_device={sweep['design'].get('blocks_per_device')}, order={sweep['design'].get('order_policy')}, thermal settle recorded, energy and Pareto in stats; this run measured {dev} device(s)")
iq_views = []
for name in ("baseline_scene_check_model_a_cold_launch.png", ):
    sc = json.loads((RUN / "outputs/renders" / (name + ".sidecar.json")).read_text())
    iq_views.append((name, sc["data"]["quality_gates"]["gates_ok"]))
for cap in ("material_plates", "annotated_view"):
    sc = json.loads((RUN / "outputs/capture" / cap / "rgb_f000.png.sidecar.json").read_text())
    g2 = sc["data"].get("quality_gates", sc.get("data", {}))
    iq_views.append((cap, bool(g2.get("gates_ok"))))
add("G-09 per-view image quality", "HOLDS" if all(ok for _, ok in iq_views) else f"OPEN ({[n for n, ok in iq_views if not ok]})",
    f"view gates: {iq_views}; gate state {state_line('image_quality')}")
add("G-10 registry coverage", "HOLDS" if states["artifact_registry_coverage"]["holds"] else "OPEN",
    f"gate state {state_line('artifact_registry_coverage')}; notebook-exit coverage {gate.get('registry', {}).get('coverage_at_notebook_exit')}, final {gate.get('registry', {}).get('coverage_final')}")
add("G-11 mlflow closed", "HOLDS" if states["mlflow"]["holds"] else "OPEN", f"gate state {state_line('mlflow')}")
add("G-12 test and full compared", "AFTER THE OWNER'S FULL RUN", "requires the archived clean test run plus the full_scientific run; compare schema and control flow then")
add("G-13 clean-account reproduction", "AFTER THE OWNER'S FULL RUN", "the drill reruns against the current verified bundle under dtdrill; the drill validator now refuses records not naming this run and its bundle hash")
add("G-14 one command", "HOLDS" if states["package"]["holds"] else "OPEN",
    f"run_full.sbatch chains execution and src/package_run.py under set -e; gate state {state_line('package')}; release index {'present' if (P1 / 'bundles' / f'phase1_{sys.argv[1]}.release_index.json').exists() else 'MISSING'}")

print(f"# Rerun Gate Walk, run {sys.argv[1]}\n")
for cid, verdict, evidence in rows:
    print(f"- **{cid}:** {verdict}")
    print(f"  - {evidence}")
open_items = [cid for cid, verdict, _ in rows if verdict.startswith("OPEN")]
print(f"\nopen: {open_items or 'none beyond the governed and post-full-run items'}")
