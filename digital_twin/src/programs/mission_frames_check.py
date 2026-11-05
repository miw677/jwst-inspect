#!/usr/bin/env python
"""Judge one release on mission frames, as a separately named check of the release gate.

A release sits in the mission through four statements that have to agree: the frames document it ships, the stage
it ships, the calibration that places its asset frame in its body frame, and the published frame graph and mission
contract that name it. Headless and CPU-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from pxr import Usd, UsdGeom

from dtlib import framereference, gaterows

CHECK = "mission_frames"
CONVENTION_HEADING = "## Stage Convention"
CONVENTION_LINE = re.compile(r"^- \*\*(?P<key>[a-z_]+):\*\* (?P<value>.+?)\s*$")
CONTRACT_GLOB = "mission_contract_v*.yaml"
CONTRACT_PREFIX = "mission_contract_v"
STAGE_KEYS = ("up_axis", "meters_per_unit", "default_prim")


def row(name: str, expected: str, measured: str, threshold: str, passed: bool | None, detail: list[str] | None = None, *, blocked: bool = False) -> dict[str, Any]:
    """One line of this check."""
    return gaterows.row(CHECK, name, expected, measured, threshold, passed, detail, blocked=blocked)


def sha256_file(path: Path) -> str:
    """Digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def newest_contract(interface_dir: Path) -> Path:
    """The mission contract with the highest version in an interface directory."""
    found = sorted(interface_dir.glob(CONTRACT_GLOB), key=lambda p: tuple(int(part) for part in p.stem.removeprefix(CONTRACT_PREFIX).split("_")))
    if not found:
        raise FileNotFoundError(f"no {CONTRACT_GLOB} in {interface_dir}")
    return found[-1]


def document_convention(document: Path) -> dict[str, str]:
    """The stage convention a frames document states, as the entries under its convention heading."""
    stated, inside = {}, False
    for line in document.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line.strip() == CONVENTION_HEADING
        elif inside and (match := CONVENTION_LINE.match(line)):
            stated[match["key"]] = match["value"]
    return stated


def stage_convention(root: Path) -> dict[str, str]:
    """The convention the stage itself carries, in the words a frames document uses."""
    stage = Usd.Stage.Open(str(root), Usd.Stage.LoadNone)
    if not stage:
        raise FileNotFoundError(f"cannot open {root}")
    default = stage.GetDefaultPrim()
    return {"up_axis": str(UsdGeom.GetStageUpAxis(stage)), "meters_per_unit": f"{UsdGeom.GetStageMetersPerUnit(stage):g}", "default_prim": default.GetName() if default else "absent"}


def check_release(target: str, *, root: Path, release_root: Path, frame_graph: Path, frames_document: Path | None = None, calibration: Path | None = None, contract: Path | None = None, published_root: Path | None = None) -> dict[str, Any]:
    """Judge one release; `frames_document`, `calibration` and `contract` replace the real ones, for a fixture derived from them; `published_root` is where a staged release root lands on approval."""
    frames_document = frames_document or release_root.parent / "coordinate_frames.md"
    calibration = calibration or root / "data" / "calibration" / f"mission_frames_{target.lower()}.json"
    contract = contract or newest_contract(root / "interface" / "v2")
    rows = []

    if not frames_document.is_file():
        rows.append(row("document_matches_stage", "a frames document beside the release root", "absent", "present", False, [f"no frames document at {frames_document}"]))
    else:
        stated, carried = document_convention(frames_document), stage_convention(release_root)
        differing = [f"{key}: document {stated.get(key)!r}, stage {carried[key]!r}" for key in STAGE_KEYS if stated.get(key) != carried[key]]
        rows.append(row("document_matches_stage", "the frames document states the stage's own " + ", ".join(STAGE_KEYS), f"{len(STAGE_KEYS) - len(differing)} of {len(STAGE_KEYS)} agree", "all agree", not differing, differing))

    release_sha = sha256_file(release_root)
    if not calibration.is_file():
        rows.append(row("calibration_pins_release", "a mission-frame calibration for the target", "absent", "present", False, [f"no calibration at {calibration}"]))
    else:
        pinned = json.loads(calibration.read_text(encoding="utf-8"))
        same = pinned.get("scene_package_sha256") == release_sha
        rows.append(row("calibration_pins_release", "the calibration that places the asset frame was derived from this release root", f"calibration pins {str(pinned.get('scene_package_sha256'))[:16]}, release root is {release_sha[:16]}", "equal", same, [] if same else [f"calibration names {pinned.get('scene_package')}"]))

    expected = {frame.name: frame for frame in framereference.mission_frames(0.0, (target,), {}) if frame.name.startswith(target.upper())}
    if not frame_graph.is_file():
        rows.append(row("graph_places_asset", "the published frame graph", "absent", "present", False, [f"no frame graph at {frame_graph}"]))
    else:
        graph = {frame["name"]: frame for frame in json.loads(frame_graph.read_text(encoding="utf-8")).get("frames", [])}
        problems = [f"{name} is not in the graph" for name in expected if name not in graph]
        problems += [f"{name} hangs from {graph[name].get('parent')!r}, not {frame.parent!r}" for name, frame in expected.items() if name in graph and graph[name].get("parent") != frame.parent]
        problems += [f"{name} does not cite {calibration.name}" for name, frame in expected.items() if name in graph and calibration.name in frame.source and calibration.name not in str(graph[name].get("source"))]
        rows.append(row("graph_places_asset", f"the published frame graph carries {', '.join(expected)} with the parents and calibration the frame reference derives", f"{len(problems)} problems", "0 problems", not problems, problems))

    document = yaml.safe_load(contract.read_text(encoding="utf-8"))
    status = document.get("status")
    rows.append(row("contract_frozen", "the mission contract the release is judged against is frozen", f"{contract.name} status {status!r}, frozen_on {document.get('frozen_on')!r}", "status 'frozen'", status == "frozen" and bool(document.get("frozen_on")), [] if status == "frozen" else [f"{contract.name} is {status!r}; a draft contract cannot certify a release"]))
    entries = {name: entry["source"] for name, entry in (document.get("frames_and_time") or {}).items() if isinstance(entry, dict) and entry.get("source")}
    unresolved = [f"{name}: {source}" for name, source in entries.items() if not (Path(source) if Path(source).is_absolute() else root / source).is_file()]
    rows.append(row("contract_sources", f"{len(entries)} sources the mission contract cites for frames and time resolve", f"{len(entries) - len(unresolved)} resolve, {len(unresolved)} do not", "0 unresolved", not unresolved, unresolved))

    named = ((document.get("mission") or {}).get("targets") or {}).get(target.lower()) or {}
    if not named.get("release"):
        rows.append(row("contract_names_release", "the mission contract names a release for the target", "none named", "named", False))
    else:
        cited = Path(named["release"])
        resolved = (cited if cited.is_absolute() else root / cited).resolve()
        # a staged release is judged before it lands: a contract naming its still empty custody destination names the staged bytes the approval copies there
        destined = published_root is not None and resolved == published_root.resolve() and release_root.resolve() != resolved and not resolved.exists()
        named_sha = release_sha if destined else sha256_file(resolved) if resolved.is_file() else None
        same = named_sha == release_sha
        rows.append(row("contract_names_release", "the release root the mission contract names for the target is, byte for byte, the release root under judgement", f"contract names {str(named_sha)[:16]}{' (the destination of the staged root)' if destined else ''}, release root is {release_sha[:16]}", "equal", same, [] if same else [f"contract {contract.name} mission.targets.{target.lower()}.release = {named['release']}" + ("" if named_sha else ", which does not exist")]))
    return {"check": CHECK, "target": target, "release": str(release_root), "contract": contract.name, "passed": gaterows.passed(rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True)
    parser.add_argument("--root", type=Path, required=True, help="the package root the calibration and contract are read from")
    parser.add_argument("--release-root", type=Path, required=True, help="the root layer of the release under judgement")
    parser.add_argument("--frame-graph", type=Path, required=True, help="the published G1-22 frame graph, by its pinned version path")
    parser.add_argument("--published-root", type=Path, default=None, help="for a staged release root, the custody path it lands at on approval")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a row fails, for a dry run")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[MISSION FRAMES start] target={args.target} release={args.release_root} frame_graph={args.frame_graph}", flush=True)
    result = check_release(args.target, root=args.root, release_root=args.release_root, frame_graph=args.frame_graph, published_root=args.published_root)
    for line in result["rows"]:
        print(f"[MISSION FRAMES {line['status']}] {line['check']} expected={line['expected']} measured={line['measured']} threshold={line['threshold']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[MISSION FRAMES done] status={'MEASURED' if result['passed'] else 'FAILED'} passed={result['passed']} contract={result['contract']} rows={len(result['rows'])} failed={gaterows.failed(result['rows']) or 'none'} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if result["passed"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
