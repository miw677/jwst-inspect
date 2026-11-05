"""GATE-10: judge a release's renders against a published golden set, one regression check per lighting preset, and require the golden set's own unannotated segment-tilt fixture to be refused in the same run, so a green verdict is never a check that cannot fail; exits 0 on a pass, 1 otherwise."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from programs import regression_check

CANARY = "segment_tilt"


def _exposure(render_dir: Path, view: str) -> float | None:
    """The fixed exposure a rendered view declares in its sidecar, or None where it declares none."""
    sidecar = json.loads((render_dir / f"{view}.sidecar.json").read_text(encoding="utf-8"))
    block = sidecar.get("exposure") or {}
    value = block.get("exposure_time_s", (block.get("readback") or {}).get("exposure_time_s"))
    return float(value) if value is not None else None


def gate(golden_version: Path, candidate_root: Path, out_dir: Path, *, annotation: str | None = None, embed: bool = True) -> dict:
    """Run the per-preset checks and the canary, write gate_report.json and return it."""
    started = time.perf_counter()
    golden_version, candidate_root = Path(golden_version), Path(candidate_root)
    index = json.loads((golden_version / "golden_index.json").read_text(encoding="utf-8"))
    # the check reads the golden set's own target layer and the annotations published with it
    os.environ["DT_TARGET"] = index["target"]
    expected = golden_version / index["expected_changes"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[GATE-10 start] golden={golden_version} target={index['target']} presets={','.join(index['presets'])} candidate={candidate_root} annotation={annotation or 'none'} embed={embed}", flush=True)
    presets, exposure_mismatch = {}, {}
    for preset, entry in index["presets"].items():
        candidate = candidate_root / preset
        if not candidate.is_dir():
            raise FileNotFoundError(f"the candidate carries no renders for preset {preset!r} under {candidate_root}")
        mismatched = {view: exposure for view in entry["views"] if (exposure := _exposure(candidate, view)) is not None and exposure != float(entry["exposure_time_s"])}
        if mismatched:
            exposure_mismatch[preset] = {"golden_exposure_time_s": entry["exposure_time_s"], "candidate": mismatched}
        report = regression_check.check(golden_version / entry["golden"], golden_version / entry["repeat"], candidate, golden_version / entry["thresholds"], expected, annotation, out_dir / preset, embed=embed)
        presets[preset] = {k: report[k] for k in ("views", "failed_views", "verdicts", "passed", "views_passed", "embedding_checked")} | {"report": str((out_dir / preset / "check_report.json").relative_to(out_dir))}
        print(f"[GATE-10 preset] {preset} passed={report['passed']} failed_views={report['failed_views']} verdicts={report['verdicts']} exposure_mismatch={bool(mismatched)}", flush=True)
    fixture_preset = index["fixture_preset"]
    entry = index["presets"][fixture_preset]
    canary = regression_check.check(golden_version / entry["golden"], golden_version / entry["repeat"], golden_version / index["fixtures"][CANARY], golden_version / entry["thresholds"], expected, None, out_dir / f"canary_{CANARY}", embed=embed)
    canary_refused = not canary["views_passed"] and canary["verdicts"].get("regression", 0) > 0
    print(f"[GATE-10 canary] {CANARY} unannotated refused={canary_refused} failed_views={canary['failed_views']} verdicts={canary['verdicts']}", flush=True)
    passed = all(p["passed"] for p in presets.values()) and not exposure_mismatch and canary_refused
    report = {"schema": "golden_gate_v1", "criterion": "GATE-10", "golden": str(golden_version), "target": index["target"], "candidate": str(candidate_root), "annotation": annotation,
              "presets": presets, "exposure_mismatch": exposure_mismatch, "canary": {"fixture": CANARY, "refused": canary_refused, "failed_views": canary["failed_views"], "verdicts": canary["verdicts"], "report": f"canary_{CANARY}/check_report.json"},
              "passed": passed, "elapsed_s": round(time.perf_counter() - started, 1)}
    (out_dir / "gate_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"[GATE-10 done] passed={passed} presets_passed={sum(p['passed'] for p in presets.values())}/{len(presets)} exposure_mismatch={sorted(exposure_mismatch) or 'none'} canary_refused={canary_refused} out={out_dir} elapsed_s={report['elapsed_s']}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, required=True, help="the published golden set version directory, by its pinned versions/<version> path")
    parser.add_argument("--candidate", type=Path, required=True, help="the release's render root, one directory per preset")
    parser.add_argument("--annotation", default=None, help="the expected change this candidate carries; none means any detected change is a regression")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-embed", action="store_true", help="skip the embedding metric; a run that skips it is not a pass")
    args = parser.parse_args(argv)
    return 0 if gate(args.golden, args.candidate, args.out, annotation=args.annotation, embed=not args.no_embed)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
