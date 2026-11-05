"""Verify current interface artifacts against the certified chain instead of relying on signatures.

Each review asked a named person to confirm by eye a property the chain already measures on the composed
scene. This reads the interface artifact under review, reads the corroborating criteria out of a certified
chain's acceptance reports, and requires the two to agree. Every number comes from the artifact or from the
run; the configuration names only which artifact, which criteria and which structural fields to require, so
a taxonomy or contract that grows stays verifiable without editing anything. An item whose sources disagree
is a failure, not a warning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from programs.acceptance_matrix import chain_runs_many, read_stage


def measured_fields(text: str) -> dict[str, str]:
    """The key=value pairs a criterion packs into its measured string."""
    fields: dict[str, str] = {}
    for token in str(text).split():
        if "=" in token:
            key, _, value = token.partition("=")
            fields[key] = value
    return fields


def chain_criteria(run_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """Every criterion in a chain keyed by id, carrying its verdict, measured fields and run id."""
    found: dict[str, dict[str, Any]] = {}
    artifact_hashes: dict[str, list[str]] = {}
    for run_dir in run_dirs:
        stage = read_stage(run_dir)
        for record in stage.get("criteria", []):
            found[record["id"]] = {
                "verdict": record.get("verdict", ""),
                "measured": record.get("measured", ""),
                "fields": measured_fields(record.get("measured", "")),
                "run_id": stage.get("run_id", run_dir.name),
                "evidence": record.get("evidence", ""),
            }
        manifest = run_dir / "reports" / "artifact_manifest.csv"
        if manifest.is_file():
            for row in csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()):
                name = Path(str(row.get("path", ""))).name
                digest = str(row.get("sha256", "")).strip()
                if name and digest:
                    artifact_hashes.setdefault(name, [])
                    if digest not in artifact_hashes[name]:
                        artifact_hashes[name].append(digest)
    found["__artifact_hashes__"] = artifact_hashes
    return found


def sha256_file(path: Path) -> str:
    """Hash one current interface artifact."""
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def require_current_chain_bytes(item: dict, criteria: dict[str, dict[str, Any]]) -> list[str]:
    """Require the current artifact bytes to match the certified chain manifest."""
    path = Path(item["_artifact_path"])
    hashes = criteria.get("__artifact_hashes__", {}).get(path.name, [])
    if not hashes:
        return [f"{path.name} has no sha256 in the certified chain manifests"]
    measured = sha256_file(path)
    return [] if measured in hashes else [f"{path.name} sha256 {measured[:12]} does not match the certified chain"]


def _require_pass(ids: list[str], criteria: dict[str, dict[str, Any]]) -> list[str]:
    """Names of corroborating criteria that are absent or not PASS."""
    problems = []
    for name in ids:
        record = criteria.get(name)
        if record is None:
            problems.append(f"{name} absent from the chain")
        elif record["verdict"] != "PASS":
            problems.append(f"{name} is {record['verdict']}")
    return problems


def taxonomy_matches_measurement(item: dict, artifact: Any, criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The taxonomy file's own counts agree with what the chain measured on the composed scene."""
    name = item["corroborated_by"]
    problems = _require_pass([name], criteria)
    if problems:
        return {"passed": False, "problems": problems, "measured": ""}
    fields = criteria[name]["fields"]
    classes = artifact.get("classes") or {}
    zones = artifact.get("zone_classes") or {}
    ids = [int(entry["id"]) for entry in classes.values()]
    pairs = {
        "classes": (len(classes), int(fields.get("classes", -1))),
        "classes_total": (int(artifact.get("classes_total", -1)), int(fields.get("classes", -1))),
        "present_in_hierarchy": (int(artifact.get("classes_present_in_hierarchy", -1)), int(fields.get("present_in_hierarchy", -1))),
        "distinct_ids": (len(set(ids)), int(fields.get("ids", -1))),
        "zone_classes": (len(zones), int(fields.get("zone_classes", -1))),
    }
    for label, (left, right) in pairs.items():
        if left != right:
            problems.append(f"{label}: artifact {left} against {name} {right}")
    if len(set(ids)) != len(ids):
        problems.append("class ids are not unique")
    reserved = int(artifact.get("classes_total", 0)) - int(artifact.get("classes_present_in_hierarchy", 0))
    if reserved < 0:
        problems.append(f"more classes present in the hierarchy than the taxonomy declares: {reserved}")
    summary = " ".join(f"{label}={left}" for label, (left, _) in pairs.items())
    return {"passed": not problems, "problems": problems, "measured": f"{summary} reserved={reserved} agrees_with={name}"}


def zones_match_measurement(item: dict, artifact: Any, criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Every zone declares the fields a safety gate reads, and the count matches the composed scene."""
    name = item["corroborated_by"]
    problems = _require_pass([name], criteria)
    if problems:
        return {"passed": False, "problems": problems, "measured": ""}
    fields = criteria[name]["fields"]
    zones = artifact.get("zone_classes") or {}
    authored = int(fields.get("zones_authored", -1))
    composed = int(fields.get("zones_in_composed_scene", -1))
    if not (len(zones) == authored == composed):
        problems.append(f"zone count: artifact {len(zones)}, authored {authored}, composed {composed}")
    for required in item["required_zone_fields"]:
        missing = sorted(key for key, entry in zones.items() if not str(entry.get(required, "")).strip())
        if missing:
            problems.append(f"zones without {required}: {', '.join(missing)}")
    ids = sorted(int(entry["id"]) for entry in zones.values())
    if ids and ids != list(range(ids[0], ids[0] + len(ids))):
        problems.append(f"zone ids are not a contiguous block: {ids}")
    consumers = sorted({str(entry.get("consumer", "")) for entry in zones.values()})
    return {
        "passed": not problems,
        "problems": problems,
        "measured": f"zones={len(zones)} authored={authored} composed={composed} id_block={ids[0] if ids else 'none'}-{ids[-1] if ids else 'none'} consumers={len(consumers)} agrees_with={name}",
    }


def glare_within_measured_tolerance(item: dict, artifact: Any, criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The luminance ratio the review was asked to eyeball is inside the tolerance the chain scored it against."""
    name = item["corroborated_by"]
    problems = [*_require_pass([name], criteria), *require_current_chain_bytes(item, criteria)]
    if problems:
        return {"passed": False, "problems": problems, "measured": ""}
    fields = criteria[name]["fields"]
    within = fields.get("within_tol", "")
    if within != "True":
        problems.append(f"{name} reports within_tol={within or 'absent'}")
    for required in ("measured_ratio", "expected_ratio", "renders"):
        if required not in fields:
            problems.append(f"{name} does not report {required}")
    ratio = artifact.get("ratio") or {}
    renders = artifact.get("renders") or []
    per_class = artifact.get("per_class") or []
    expected_renders = int(fields.get("renders", -1))
    if len(renders) != expected_renders:
        problems.append(f"render count: artifact {len(renders)} against {name} {expected_renders}")
    if not per_class:
        problems.append("the glare record has no per-class measurements")
    if artifact.get("linear_valid") is not True:
        problems.append(f"linear_valid is {artifact.get('linear_valid')!r}")
    if artifact.get("consistent") is not True or ratio.get("within_tol") is not True:
        problems.append("the glare record does not carry a passing consistency verdict")
    relative_tolerance = float(item["relative_tolerance"])
    for artifact_field, criterion_field in (("measured", "measured_ratio"), ("expected", "expected_ratio")):
        try:
            left = float(ratio[artifact_field])
            right = float(fields[criterion_field])
        except (KeyError, TypeError, ValueError):
            problems.append(f"the glare record has no numeric {artifact_field} ratio")
            continue
        if not math.isclose(left, right, rel_tol=relative_tolerance, abs_tol=relative_tolerance):
            problems.append(f"{artifact_field} ratio: artifact {left} against {name} {right}")
    scene_artifact = Path(item["scene_artifact"])
    scene_hash = sha256_file(scene_artifact) if scene_artifact.is_file() else ""
    recorded = str(artifact.get("scene_sha256") or "")
    if not scene_hash:
        problems.append(f"scene artifact absent: {scene_artifact}")
    elif recorded != scene_hash:
        problems.append(f"scene sha256: glare record {recorded[:12] or 'absent'} against release {scene_hash[:12]}")
    try:
        tonemap_op = int(artifact.get("tonemap_op", -1))
    except (TypeError, ValueError):
        tonemap_op = -1
    if tonemap_op != int(item["tonemap_op"]):
        problems.append(f"tonemap_op is {artifact.get('tonemap_op')!r}")
    return {
        "passed": not problems,
        "problems": problems,
        "measured": f"measured_ratio={fields.get('measured_ratio', 'absent')} expected_ratio={fields.get('expected_ratio', 'absent')} renders={len(renders)}/{expected_renders} per_class={len(per_class)} within_tol={within} record_scene_sha={recorded[:12] or 'absent'} bytes_match={not require_current_chain_bytes(item, criteria)} agrees_with={name}",
    }


def downstream_matches_measurement(item: dict, artifact: Any, criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The current labeled sample and scripted episode record agrees with its certified criterion."""
    name = item["corroborated_by"]
    problems = [*_require_pass([name], criteria), *require_current_chain_bytes(item, criteria)]
    if problems:
        return {"passed": False, "problems": problems, "measured": ""}
    fields = criteria[name]["fields"]
    frame_text = fields.get("frames", "")
    try:
        measured_frames, required_frames = (int(value) for value in frame_text.split("/", maxsplit=1))
    except ValueError:
        problems.append(f"{name} reports frames={frame_text or 'absent'}")
        measured_frames, required_frames = -1, -1
    artifact_frames = int(artifact.get("benchmark_labelled_frames", -1))
    artifact_required = int(artifact.get("frames_required", -1))
    frame_rows = artifact.get("frames") or []
    if (artifact_frames, artifact_required, len(frame_rows)) != (measured_frames, required_frames, measured_frames):
        problems.append(
            f"frames: artifact {artifact_frames}/{artifact_required} with {len(frame_rows)} rows against {name} {measured_frames}/{required_frames}"
        )
    if artifact.get("frames_sufficient") is not True:
        problems.append(f"frames_sufficient is {artifact.get('frames_sufficient')!r}")
    expected_episodes = int(fields.get("episodes", -1))
    artifact_episodes = int(artifact.get("autonomous_scripted_episodes", -1))
    if artifact_episodes != expected_episodes or len(artifact.get("episodes") or []) != expected_episodes:
        problems.append(f"episodes: artifact {artifact_episodes} against {name} {expected_episodes}")
    if artifact.get("all_episodes_pass") is not True or fields.get("episodes_pass") != "True":
        problems.append("the scripted episodes do not carry a passing verdict")
    scene_artifact = Path(item["scene_artifact"])
    scene_hash = sha256_file(scene_artifact) if scene_artifact.is_file() else ""
    recorded = str(artifact.get("scene_sha256") or "")
    if not scene_hash:
        problems.append(f"scene artifact absent: {scene_artifact}")
    elif recorded != scene_hash:
        problems.append(f"scene sha256: downstream record {recorded[:12] or 'absent'} against release {scene_hash[:12]}")
    return {
        "passed": not problems,
        "problems": problems,
        "measured": f"frames={artifact_frames}/{artifact_required} episodes={artifact_episodes} episodes_pass={artifact.get('all_episodes_pass')} record_scene_sha={recorded[:12] or 'absent'} bytes_match={not require_current_chain_bytes(item, criteria)} agrees_with={name}",
    }


def contract_discriminates_and_is_parameterised(item: dict, artifact: Any, criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The contract's checks fail on a broken stage, and its component set is declared rather than hardcoded."""
    names = [name.strip() for name in item["corroborated_by"].split(",")]
    problems = _require_pass(names, criteria)
    if problems:
        return {"passed": False, "problems": problems, "measured": ""}
    merged: dict[str, str] = {}
    for name in names:
        merged.update(criteria[name]["fields"])
    if merged.get("discriminates") != "True":
        problems.append(f"the dry run reports discriminates={merged.get('discriminates', 'absent')}")
    failures = int(merged.get("dry_run_failures", 0))
    if failures <= 0:
        problems.append(f"the dry run against a broken stage produced {failures} failures, so the checks rubber-stamp")
    components = artifact.get("components") or []
    if not components:
        problems.append("the contract declares no component set")
    for required in item["required_component_fields"]:
        missing = [str(entry.get("name", "?")) for entry in components if required not in entry]
        if missing:
            problems.append(f"components without {required}: {', '.join(missing)}")
    frozen = merged.get("contract", "")
    return {
        "passed": not problems,
        "problems": problems,
        "measured": f"checks={merged.get('checks', 'absent')} dry_run_failures={failures} discriminates={merged.get('discriminates', 'absent')} frozen_contract={frozen or 'absent'} components_declared={len(components)} agrees_with={','.join(names)}",
    }


CHECKS = {
    "taxonomy_matches_measurement": taxonomy_matches_measurement,
    "zones_match_measurement": zones_match_measurement,
    "glare_within_measured_tolerance": glare_within_measured_tolerance,
    "downstream_matches_measurement": downstream_matches_measurement,
    "contract_discriminates_and_is_parameterised": contract_discriminates_and_is_parameterised,
}


def load_artifact(path: Path) -> Any:
    """An interface artifact, read by suffix."""
    if not path.is_file():
        raise FileNotFoundError(f"interface artifact absent: {path}")
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text) if path.suffix in (".yaml", ".yml") else json.loads(text)


def verify(spec: dict, team_root: Path, criteria: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every configured item, settled against its artifact and the chain."""
    results = []
    for item in spec["items"]:
        path = team_root / item["artifact"]
        check = CHECKS.get(item["check"])
        if check is None:
            raise KeyError(f"{item['id']} names an unknown check: {item['check']}")
        artifact = load_artifact(path)
        outcome = check({**item, "_artifact_path": str(path)}, artifact, criteria)
        results.append(
            {
                "id": item["id"],
                "subject": item["subject"],
                "plan_task": item["plan_task"],
                "discharges": item["discharges"],
                "artifact": str(path),
                "check": item["check"],
                "corroborated_by": item["corroborated_by"],
                "consumer_group": item["consumer_group"],
                "verdict": "VERIFIED" if outcome["passed"] else "FAILED",
                "measured": outcome["measured"],
                "problems": outcome["problems"],
            }
        )
        state = "VERIFIED" if outcome["passed"] else "FAILED"
        print(f"[INTERFACE step] {item['id']} {state} check={item['check']} {outcome['measured']}", flush=True)
        for problem in outcome["problems"]:
            print(f"[INTERFACE problem] {item['id']} {problem}", flush=True)
    return results


def write_record(results: list[dict[str, Any]], spec: dict, job: str, run_ids: list[str], out: Path) -> Path:
    """Write the verification record atomically so a partial file is never read as a complete one."""
    payload = {
        "schema": spec["schema"],
        "purpose": "verifies current interface bytes and measurements against the certified chain",
        "chain_of_record": job,
        "chain_runs": run_ids,
        "items": results,
        "verified": sum(1 for row in results if row["verdict"] == "VERIFIED"),
        "total": len(results),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    temporary.replace(out)
    if not out.exists() or out.stat().st_size == 0:
        raise OSError(f"verification record write failed or produced an empty file: {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-root", type=Path, default=Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution"))
    parser.add_argument("--job", required=True, help="chain job id, or ordered comma-separated resume job ids whose criteria corroborate the items")
    parser.add_argument("--spec", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    spec_path = args.spec or args.team_root / "config" / "interface_verification.yaml"
    out = args.out or args.team_root / "interface" / "interface_verification_v1.json"
    ledger = args.team_root / "runs" / "ledger.csv"
    print(f"[INTERFACE start] spec={spec_path} job={args.job} ledger={ledger} out={out}", flush=True)

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    jobs = [value.strip() for value in args.job.split(",") if value.strip()]
    run_dirs = chain_runs_many(ledger, jobs)
    if not run_dirs:
        print(f"[INTERFACE done] status=FAILED reason=no_ledger_rows_for_job job={args.job}", flush=True)
        return 2
    criteria = chain_criteria(run_dirs)
    print(f"[INTERFACE step] stages_resolved={len(run_dirs)} criteria_available={len(criteria)} items={len(spec['items'])}", flush=True)

    results = verify(spec, args.team_root, criteria)
    verified = sum(1 for row in results if row["verdict"] == "VERIFIED")
    write_record(results, spec, args.job, [directory.name for directory in run_dirs], out)
    status = "MEASURED" if verified == len(results) else "FAILED"
    print(
        f"[INTERFACE done] status={status} verified={verified}/{len(results)} out={out} "
        f"kib={out.stat().st_size / 1024:,.1f} elapsed_s={time.perf_counter() - started:,.1f}",
        flush=True,
    )
    return 0 if verified == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
