"""Package a golden_set_design run of record as a render_regression_golden publication source: each preset's golden set, repeat and thresholds, the segment-tilt canary GATE-10 must refuse, the expected-change annotations, an index with version-relative paths, provenance and REPRODUCE.json (G1-18, OI-19)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

TEAM_ROOT = Path(__file__).resolve().parents[1]
CANARY = "segment_tilt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="the golden_set_design run directory of the sealed attempt (outputs/runs/<run>)")
    parser.add_argument("--sealed-record", required=True, help="the sealed attempt record under /data/groups/digital_twin/records/runs/")
    parser.add_argument("--job", required=True, help="the scheduler job that ran the attempt")
    parser.add_argument("--commit", required=True, help="the 40-character commit the attempt ran, reachable from canonical main")
    parser.add_argument("--deliverable", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--supersedes", default="none")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-commit", default="", help="the commit the sealed run executed, as its notebook printed it; empty when the run executed --commit")
    parser.add_argument("--floor-regression-subdir", default="regression", help="a release gate floor run's regression arm under its renders/, as REGRESSION_FLOOR_REGRESSION_SUBDIR named it")
    args = parser.parse_args(argv)
    if len(args.commit) != 40:
        raise SystemExit(f"--commit must be the full 40-character commit, got {args.commit!r}")
    index = json.loads((args.run / "reports" / "golden_index.json").read_text(encoding="utf-8"))
    if not index["acceptance_green"]:
        raise SystemExit(f"{args.run} did not close green; a golden set is published only from a green run")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; package into a fresh directory")
    args.out.mkdir(parents=True)
    presets = {}
    for preset, entry in index["presets"].items():
        for kind in ("golden", "repeat"):
            shutil.copytree(args.run / entry[kind], args.out / kind / preset)
        (args.out / "thresholds").mkdir(exist_ok=True)
        shutil.copy2(args.run / entry["thresholds"], args.out / "thresholds" / f"{preset}.json")
        presets[preset] = {**entry, "golden": f"golden/{preset}", "repeat": f"repeat/{preset}", "thresholds": f"thresholds/{preset}.json"}
        print(f"[package preset] {preset} views={len(entry['views'])} exposure_time_s={entry['exposure_time_s']}", flush=True)
    shutil.copytree(args.run / index["fixtures"][CANARY], args.out / "fixtures" / CANARY)
    shutil.copy2(TEAM_ROOT / index["expected_changes"], args.out / "expected_changes.yaml")
    published = {**index, "presets": presets, "fixtures": {CANARY: f"fixtures/{CANARY}"}, "expected_changes": "expected_changes.yaml",
                 "other_fixtures": {arm: f"{args.sealed_record}/attempt/outputs/runs/{args.run.name}/{path}" for arm, path in index["fixtures"].items() if arm != CANARY}}
    (args.out / "golden_index.json").write_text(json.dumps(published, indent=2) + "\n", encoding="utf-8")
    release = Path(index["release_stage"])
    views_dir = Path(index["views_dir"])
    inputs = [{"path": str(release), "sha256": sha256(release)}, {"path": str(views_dir.parent / "lighting_exposure_v1.json"), "sha256": sha256(views_dir.parent / "lighting_exposure_v1.json")}]
    inputs += [{"path": str(views_dir / preset / "capture_report.json"), "sha256": sha256(views_dir / preset / "capture_report.json")} for preset in presets]
    # floor runs are sealed records, not shared inputs: each is cited in provenance by the file that fixed its renders' configuration
    floor_records = []
    for floor_run, floor in index.get("floor_runs", {}).items():
        if floor["kind"] == "golden_set_design":
            evidence = [Path(floor_run) / "reports" / "golden_index.json"]
        else:
            evidence = sorted((Path(floor_run) / "renders" / args.floor_regression_subdir).glob("*/capture_report.json"))
        if not evidence:
            raise SystemExit(f"floor run {floor_run} ({floor['kind']}) has no evidence file to cite")
        floor_records.append({**floor, "run_dir": floor_run, "evidence": [{"path": str(path), "sha256": sha256(path)} for path in evidence]})
    reproduce = {"schema": "jwst-asset-reproduce-v1", "repository": "jwst-inspect/jwst_inspect", "commit": args.commit,
                 "entry_point": f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {args.commit} && ROOT=$(python tools/allocate_attempt.py --study render_fidelity_regression --experiment golden_set_design | tail -1) && DT_TARGET={index['target']} DT_ATTEMPT_ROOT=$ROOT sbatch --comment=\"$(jwst-gpu-plan comment <plan.json>)\" sbatch/run_golden_set_design.sbatch, then python tools/package_golden_set.py on the sealed run",
                 "environment": "kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; embedding in jwst-base; Isaac Sim container /data/shared/containers/isaac-sim-6.1.0.sqsh",
                 "run_record": args.sealed_record, "inputs": inputs}
    (args.out / "REPRODUCE.json").write_text(json.dumps(reproduce, indent=1) + "\n", encoding="utf-8")
    provenance = {"schema": "render_regression_golden_v3", "task_card": "G1-18", "open_item": "OI-19", "target": index["target"], "release_stage": str(release), "presets": sorted(presets),
                  "fixture_preset": index["fixture_preset"], "sealed_record": args.sealed_record, "source_run": args.run.name, "slurm_job_id": args.job, "code_commit": args.commit, "run_commit": args.run_commit or args.commit,
                  "supersedes": args.supersedes, "floor_runs": floor_records, "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n", encoding="utf-8")
    lines = [f"# {args.deliverable} {args.version}", "",
             f"Golden set of `{release}` for the G1-18 render regression check and the release gate's GATE-10: for every lighting preset the release ships ({', '.join(sorted(presets))}), the golden renders, the floor renders and the thresholds frozen from that preset's own floor, at the release's camera, lens, calibrated exposure and 128 samples.", "",
             "## Contents", "", "- [1. Layout](#1-layout)", "- [2. Use](#2-use)", "- [3. Provenance](#3-provenance)", "",
             "## 1. Layout", "",
             "- **golden_index.json:** every preset's golden, repeat and thresholds paths relative to this version, its exposure and views, the fixture preset and the canary.",
             "- **golden/<preset>/:** sidecars, buffers and labels of every view.",
             "- **repeat/<preset>/:** the unchanged repeat, a second launch in the golden set's own job.",
             "- **thresholds/<preset>.json:** the per-view thresholds, their floors, the floor comparison named by `floor_arm` and, where the floor pooled renders of the unchanged release from other jobs (the floor runs in provenance.json), each view's class-share noise under `share_noise`.",
             f"- **fixtures/{CANARY}/:** the unannotated segment tilt that GATE-10 must refuse in every run; the other fixtures stay in the sealed record named in the index.",
             "- **expected_changes.yaml:** the annotations a deliberate change is judged against.", "",
             "## 2. Use", "",
             f"- **Gate:** `python -m programs.golden_gate --golden <this version> --candidate <render root with one folder per preset> --out <dir>`, or set `RELEASE_GOLDEN_SET` to this version's pinned path for `release_gate_v1`.",
             "- **Pin the version path:** cite `versions/<version>`, never the `current` pointer.", "",
             "## 3. Provenance", "",
             f"- **Run of record:** `{args.sealed_record}`, job {args.job}, run commit `{args.run_commit or args.commit}`; packaged at commit `{args.commit}`.",
             *[f"- **Floor run:** `{floor['run_dir']}` ({floor['kind']}), differing render inputs: {', '.join(floor['differing_render_files']) or 'none'}." for floor in floor_records],
             f"- **Supersedes:** {args.supersedes}."]
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = [p for p in args.out.rglob("*") if p.is_file()]
    print(f"[package done] out={args.out} files={len(files)} bytes={sum(p.stat().st_size for p in files)} presets={sorted(presets)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
