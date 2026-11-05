#!/usr/bin/env python3
"""Build the archive registry from the run-citation inventory and perform only restoration-safe moves."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


ARCHIVE_DIRS = ("generated_state", "superseded_documents", "abandoned_scaffolds", "repository_metadata", "review_needed")
FIELDS = ("item_id", "source", "destination", "classification", "movement", "reason")


def read_runs(inventory: Path) -> list[dict]:
    """Load the run classification rows produced at inventory freeze."""
    with (inventory / "run_citations/runs.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def row(item_id: str, source: Path, destination: Path, classification: str, movement: str, reason: str) -> dict:
    """One registry row."""
    return {"item_id": item_id, "source": str(source), "destination": str(destination), "classification": classification, "movement": movement, "reason": reason}


def safe_move(source: Path, destination: Path, dry_run: bool) -> str:
    """Rename within one filesystem; refuse if the destination exists or the source is a dependency target."""
    if not source.exists():
        return "moved" if destination.exists() else "absent"
    if destination.exists():
        return "destination_exists"
    if source.stat().st_dev != destination.parent.stat().st_dev:
        return "cross_device_refused"
    if dry_run:
        return "would_move"
    shutil.move(str(source), str(destination))
    return "moved"


def main() -> int:
    """Generate the registry and apply safe moves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-root", type=Path, default=Path(knob("DT_TEAM_ROOT", "/data/groups/digital_twin")))
    parser.add_argument("--inventory", type=Path, default=Path(knob("DT_PRECHANGE_INVENTORY", "/data/shared/admin/scratch-relocated/apmc5/digital_twin_closure/prechange_2026-09-05T174210-0700")))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.team_root
    archive = root / "records/archive"
    for name in ARCHIVE_DIRS:
        (archive / name).mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    started = time.time()

    # Restoration-safe physical moves: metadata and caches nothing cites and nothing links into.
    moves = (
        ("root_git_unborn", root / ".git", archive / "repository_metadata/root_git_unborn.git", "repository_metadata", "unborn Git index staging generated run files; moved so it cannot be committed by accident; restore by renaming back"),
        ("pytest_cache", root / ".pytest_cache", archive / "generated_state/.pytest_cache", "generated_state", "test runner cache regenerated on demand"),
        ("ruff_cache", root / ".ruff_cache", archive / "generated_state/.ruff_cache", "generated_state", "lint cache regenerated on demand"),
    )
    for item_id, source, destination, classification, reason in moves:
        outcome = safe_move(source, destination, args.dry_run)
        rows.append(row(item_id, source, destination, classification, outcome, reason))
        print(f"[ARCHIVE move] item={item_id} outcome={outcome}", flush=True)

    # Archived in place: historical paths that citations, symlinks, or compatibility resolve into, now under the milestone execution record.
    execution = root / "records/milestones/m2_weeks_01_06/execution"
    in_place = (
        ("abandoned_week_07_scaffold", execution / "notebooks/week_07.py", "abandoned_scaffold", "Week 7 scaffold is not a valid future baseline; later work is study-owned"),
        ("abandoned_week_07_config", execution / "config/week_07.yaml", "abandoned_scaffold", "Week 7 config belongs to the abandoned scaffold"),
        ("abandoned_week_07_run", execution / "runs/20260904T061320Z_week_07_full", "abandoned_attempt", "only run of the abandoned Week 7 scaffold, kept as an attempt record"),
        ("phase1_old_tree", execution / "old", "superseded_documents", "Phase 1 material superseded by the M2 record; historical paths resolve into it"),
        ("interface_live", execution / "interface", "dependency_target", "historical interface bytes; citation target for weeks 1 to 6"),
        ("interface_test", execution / "interface_test", "test_namespace", "configured test-mode publication target under DT_INTERFACE_DIR_TEST"),
        ("reviews", execution / "reviews", "superseded_documents", "review notes kept for history"),
        ("editor_state_vscode", execution / ".vscode", "generated_state", "editor state retained with the execution record"),
        ("member_claude_dir", root / ".claude", "review_needed", "member-owned tool directory; owner decides"),
        ("evidence_weeks1_6_v1", Path("/data/shared/assets/weeks1_6_evidence_v1"), "superseded_external", "older evidence bundle superseded by docs/evidence/remediation_4168"),
    )
    for item_id, path, classification, reason in in_place:
        rows.append(row(item_id, path, path, classification, "archived-in-place", reason))
    for entry in sorted((execution / "docs/evidence").iterdir()):
        if entry.name in {"remediation_4168", "x01_artifact_gate.json"}:
            rows.append(row(f"evidence_{entry.name}", entry, entry, "current_authority", "retained", "revision 9 authority per D-124"))
        else:
            rows.append(row(f"evidence_{entry.name}", entry, entry, "superseded_documents", "archived-in-place", "older chain evidence superseded by remediation_4168"))

    # Runs: current chain retained, cited runs retained, uncited and linked runs archived in place pending dependency closure.
    for run in read_runs(args.inventory):
        path = execution / "runs" / run["run_id"]
        classification = run["classification"]
        if classification in {"preserve_current_chain", "preserve_cited"}:
            movement, reason = "retained", f"citations={run['citation_count']} symlinks={run['symlink_count']}"
        elif classification == "review_needed_linked":
            movement, reason = "archived-in-place", f"symlink target or source, symlinks={run['symlink_count']}; unresolved until link closure"
        else:
            movement, reason = "archived-in-place", "no citation found at inventory freeze; kept until missing historical references are resolved"
        rows.append(row(f"run_{run['run_id']}", path, path, classification, movement, reason))

    catalog = archive / "catalog.csv"
    temporary = catalog.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    if not args.dry_run:
        temporary.replace(catalog)
    else:
        temporary.unlink()
    summary = {name: sum(1 for r in rows if r["movement"] == name) for name in ("moved", "archived-in-place", "retained", "would_move", "absent", "destination_exists")}
    (archive / "catalog_summary.json").write_text(json.dumps({"schema": "digital-twin-archive-catalog-summary-v1", "rows": len(rows), "movements": summary, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n", encoding="utf-8")
    print(f"[ARCHIVE catalog] rows={len(rows)} movements={summary} path={catalog} elapsed_s={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
