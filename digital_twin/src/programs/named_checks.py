#!/usr/bin/env python
"""Run every separately named check of the release gate on one published release and write one report.

The eight acceptance dimensions judge a package on its own. The named checks judge it as a consumer meets it:
through its target adapter, its telemetry schema, its fault truth, its mission frames and its provenance. Each
check keeps its own name, and every line carries what was expected, what was measured, the threshold and the
status. Headless and CPU-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from dtlib import gaterows
from programs import fault_truth_check, mission_frames_check, provenance_check, target_adapter_check, telemetry_schema_check

CONTRACT_GLOB = "scene_contract*.yaml"
# the release provenance a target's manifest is built from, under the root the checks read
RELEASE_PROVENANCE = "config/targets/{target}/release_provenance.yaml"
NOT_JUDGED = "NOT_JUDGED"


def fault_truth(scenes_dir: Path | None) -> dict[str, Any]:
    """The fault-truth check over every scene of a published anomaly set, or a reported line when the target has none."""
    scenes = sorted({path.parent for path in scenes_dir.rglob(fault_truth_check.ROOT_PATTERN)}) if scenes_dir and scenes_dir.is_dir() else []
    if not scenes:
        named = f"no scene under {scenes_dir}" if scenes_dir else "no anomaly set named for this target"
        return {"check": fault_truth_check.CHECK, "rows": [gaterows.row(fault_truth_check.CHECK, "scenes", "the target's published anomaly scenes", named, "not judged", None)]}
    rows = []
    for scene in scenes:
        rows += [{**line, "check": f"{line['check']}[{scene.name}]"} for line in fault_truth_check.check_scene(scene)["rows"]]
    return {"check": fault_truth_check.CHECK, "scenes": len(scenes), "rows": rows}


def release_provenance(target: str, root: Path) -> dict[str, Any] | None:
    """The target's release provenance under the root, or None when the root carries none."""
    path = root / RELEASE_PROVENANCE.format(target=target)
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_checks(target: str, *, package: Path, root: Path, frame_graph: Path, anomaly_scenes: Path | None = None, published_as: Path | None = None) -> dict[str, Any]:
    """Every named check on one release, each with its own verdict."""
    roots = sorted(package.glob("*.usda"))
    if len(roots) != 1:
        raise FileNotFoundError(f"{package} carries {len(roots)} root layers, not one")
    contracts = sorted(package.glob(CONTRACT_GLOB))
    if len(contracts) != 1:
        raise FileNotFoundError(f"{package} carries {len(contracts)} scene contracts, not one")
    results = [
        target_adapter_check.check_target(target, root=root, contract=contracts[0]),
        telemetry_schema_check.check_schema(root=root),
        fault_truth(anomaly_scenes),
        mission_frames_check.check_release(target, root=root, release_root=roots[0], frame_graph=frame_graph, published_root=published_as / roots[0].name if published_as else None),
        provenance_check.check_package(package, provenance=release_provenance(target, root)),
    ]
    checks = []
    for result in results:
        judged = [line for line in result["rows"] if line["status"] != "REPORTED"]
        status = NOT_JUDGED if not judged else "PASS" if gaterows.passed(result["rows"]) else "FAIL"
        checks.append({"check": result["check"], "status": status, "rows_total": len(result["rows"]), "rows_failing": [line["check"] for line in result["rows"] if line["status"] in ("FAIL", "BLOCKED")], "rows": result["rows"]})
    judged = [check for check in checks if check["status"] != NOT_JUDGED]
    return {"target": target, "package": str(package), "green": bool(judged) and all(check["status"] == "PASS" for check in judged), "checks_total": len(checks), "checks_passing": sum(1 for check in checks if check["status"] == "PASS"), "checks_not_judged": [check["check"] for check in checks if check["status"] == NOT_JUDGED], "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True)
    parser.add_argument("--package", type=Path, required=True, help="the published release directory, by its pinned version path")
    parser.add_argument("--root", type=Path, required=True, help="the package root the contracts, specifications and calibrations are read from")
    parser.add_argument("--frame-graph", type=Path, required=True, help="the published G1-22 frame graph, by its pinned version path")
    parser.add_argument("--anomaly-scenes", type=Path, default=None, help="the target's published anomaly set, by its pinned version path")
    parser.add_argument("--published-as", type=Path, default=None, help="for a staged package, the custody version directory it lands in on approval")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a check fails, for a dry run")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[NAMED CHECKS start] target={args.target} package={args.package} frame_graph={args.frame_graph} anomaly_scenes={args.anomaly_scenes}", flush=True)
    report = run_checks(args.target, package=args.package, root=args.root.resolve(), frame_graph=args.frame_graph, anomaly_scenes=args.anomaly_scenes, published_as=args.published_as)
    for check in report["checks"]:
        print(f"[NAMED CHECKS {check['status']}] check={check['check']} rows={check['rows_total']} failing={check['rows_failing'][:6] or 'none'} failing_count={len(check['rows_failing'])}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[NAMED CHECKS done] status={'MEASURED' if report['green'] else 'FAILED'} green={report['green']} passing={report['checks_passing']}/{report['checks_total']} not_judged={report['checks_not_judged'] or 'none'} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if report["green"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
