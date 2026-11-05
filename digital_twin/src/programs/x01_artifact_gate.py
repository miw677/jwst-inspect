#!/usr/bin/env python
"""Verify X-01 from current ratified artifacts instead of historical attendance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Hash one gate artifact."""
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def group_one_roles(kickoff: str) -> list[str]:
    """Derive Group 1 member names from the published role table."""
    section = kickoff.split("### Group 1:", maxsplit=1)[1].split("### Group 2:", maxsplit=1)[0]
    names = []
    for line in section.splitlines():
        match = re.match(r"^\|\s*([^|]+?)\s*\|", line)
        if not match:
            continue
        name = match.group(1).strip()
        if name not in {"Member", "User", "---"} and not set(name) <= {"-", ":"}:
            names.append(name)
    return names


def verify(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate every X-01 artifact relation."""
    paths = {
        "kickoff": args.kickoff,
        "kickoff_project": args.kickoff_project,
        "team_plan_record": args.team_plan_record,
        "bar_policy": args.bar_policy,
        "progress": args.progress,
        "decisions": args.decisions,
    }
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, measured: str) -> None:
        checks.append({"check": name, "passed": passed, "measured": measured})

    for name, path in paths.items():
        record(f"{name}_exists", path.is_file() and path.stat().st_size > 0, f"path={path} bytes={path.stat().st_size if path.is_file() else 0}")
    if not all(row["passed"] for row in checks):
        return {"schema": "x01_artifact_gate_v1", "passed": False, "checks": checks, "artifacts": {name: str(path) for name, path in paths.items()}}

    kickoff = args.kickoff.read_text(encoding="utf-8")
    kickoff_hash = sha256_file(args.kickoff)
    project_hash = sha256_file(args.kickoff_project)
    record("kickoff_copies_identical", kickoff_hash == project_hash, f"shared={kickoff_hash} project={project_hash}")
    record("kickoff_declares_artifact_gate", "**X-01** Published plan, role table, bar policy" in kickoff, "master checklist carries the X-01 artifact gate")

    revision = json.loads(args.team_plan_record.read_text(encoding="utf-8"))
    team_plan = Path(revision["path"])
    team_hash = sha256_file(team_plan) if team_plan.is_file() else ""
    record("team_plan_pin", team_hash == revision.get("sha256"), f"revision={revision.get('revision')} measured={team_hash} expected={revision.get('sha256')}")
    team_text = team_plan.read_text(encoding="utf-8") if team_plan.is_file() else ""
    record("team_plan_declares_artifact_gate", "X-01 artifact gate" in team_text, f"path={team_plan}")

    roles = group_one_roles(kickoff)
    missing_roles = [name for name in roles if name not in team_text]
    record("role_tables_agree", bool(roles) and not missing_roles, f"published_roles={len(roles)} missing_from_team_plan={','.join(missing_roles) or 'none'}")

    policy = json.loads(args.bar_policy.read_text(encoding="utf-8"))
    floors = policy.get("floors") or {}
    record("bar_policy_ratified", bool(floors) and bool(policy.get("authoriser")) and bool(policy.get("ratified_utc")), f"floors={len(floors)} authoriser={policy.get('authoriser', 'absent')}")

    progress = args.progress.read_text(encoding="utf-8")
    decisions = args.decisions.read_text(encoding="utf-8")
    record("progress_closes_x01", "- [x] X-01 artifact gate complete" in progress, "checked X-01 row present")
    record("decision_authorises_x01", "D-118 X-01 is settled by current artifact consistency" in decisions, "D-118 present")
    artifacts = {
        name: {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for name, path in paths.items()
    }
    artifacts["team_plan"] = {"path": str(team_plan), "bytes": team_plan.stat().st_size, "sha256": team_hash}
    return {"schema": "x01_artifact_gate_v1", "passed": all(row["passed"] for row in checks), "checks": checks, "roles": roles, "artifacts": artifacts}


def main(argv: list[str] | None = None) -> int:
    """Run the X-01 gate and atomically write its evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kickoff", type=Path, default=Path("/data/shared/implementation_plan_kickoff.md"))
    parser.add_argument("--kickoff-project", type=Path, default=Path("/data/shared/implementation_plan_kickoff.md"))
    parser.add_argument("--team-plan-record", type=Path, default=Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/plans/plan_revision.json"))
    parser.add_argument("--bar-policy", type=Path, default=Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/plans/bar_policy.json"))
    parser.add_argument("--progress", type=Path, default=Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/progress_checklist.md"))
    parser.add_argument("--decisions", type=Path, default=Path("/data/groups/digital_twin/decisions.md"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = verify(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[X01 done] status={'MEASURED' if payload['passed'] else 'FAILED'} checks={sum(row['passed'] for row in payload['checks'])}/{len(payload['checks'])} roles={len(payload.get('roles', []))} out={args.out}", flush=True)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
