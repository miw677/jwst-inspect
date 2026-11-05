"""X-01 closes from mutually consistent current artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from programs import x01_artifact_gate


def fixture(tmp_path: Path) -> argparse.Namespace:
    """Create a complete X-01 artifact set."""
    kickoff = tmp_path / "kickoff.md"
    kickoff.write_text(
        "# Plan\n\n### Group 1: Digital Twin\n\n| Member | Primary | Secondary |\n|---|---|---|\n"
        "| Arthur Perotti | Delivery | Platform |\n| Seema Kavatkar | Validation | Assembly |\n\n"
        "### Group 2: Benchmark\n\n- [ ] **X-01** Published plan, role table, bar policy, group progress checklist, and decision log exist and agree\n",
        encoding="utf-8",
    )
    kickoff_project = tmp_path / "kickoff_project.md"
    kickoff_project.write_bytes(kickoff.read_bytes())
    team_plan = tmp_path / "team_plan.md"
    team_plan.write_text("# Team Plan\n\nX-01 artifact gate\n\nArthur Perotti\nSeema Kavatkar\n", encoding="utf-8")
    record = tmp_path / "plan_revision.json"
    record.write_text(
        json.dumps({"revision": 9, "path": str(team_plan), "sha256": x01_artifact_gate.sha256_file(team_plan)}),
        encoding="utf-8",
    )
    bar_policy = tmp_path / "bar_policy.json"
    bar_policy.write_text(json.dumps({"authoriser": "apmc5", "ratified_utc": "2026-09-05T00:00:00Z", "floors": {"A": {"floor": 1}}}), encoding="utf-8")
    progress = tmp_path / "progress.md"
    progress.write_text("- [x] X-01 artifact gate complete\n", encoding="utf-8")
    decisions = tmp_path / "decisions.md"
    decisions.write_text("- D-118 X-01 is settled by current artifact consistency\n", encoding="utf-8")
    return argparse.Namespace(
        kickoff=kickoff,
        kickoff_project=kickoff_project,
        team_plan_record=record,
        bar_policy=bar_policy,
        progress=progress,
        decisions=decisions,
    )


def test_complete_artifact_set_passes(tmp_path: Path) -> None:
    payload = x01_artifact_gate.verify(fixture(tmp_path))
    assert payload["passed"], payload["checks"]


def test_role_table_disagreement_fails(tmp_path: Path) -> None:
    args = fixture(tmp_path)
    record = json.loads(args.team_plan_record.read_text(encoding="utf-8"))
    team_plan = Path(record["path"])
    team_plan.write_text("# Team Plan\n\nX-01 artifact gate\n\nArthur Perotti\n", encoding="utf-8")
    record["sha256"] = x01_artifact_gate.sha256_file(team_plan)
    args.team_plan_record.write_text(json.dumps(record), encoding="utf-8")
    payload = x01_artifact_gate.verify(args)
    assert not payload["passed"]
    assert not next(row for row in payload["checks"] if row["check"] == "role_tables_agree")["passed"]


def test_team_plan_hash_mismatch_fails(tmp_path: Path) -> None:
    args = fixture(tmp_path)
    record = json.loads(args.team_plan_record.read_text(encoding="utf-8"))
    record["sha256"] = "0" * 64
    args.team_plan_record.write_text(json.dumps(record), encoding="utf-8")
    payload = x01_artifact_gate.verify(args)
    assert not payload["passed"]
    assert not next(row for row in payload["checks"] if row["check"] == "team_plan_pin")["passed"]
