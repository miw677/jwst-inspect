"""Cut plan revision 9 with an artifact-backed X-01 completion gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPLACEMENTS = (
    (
        "X-01 owner task",
        "  - **Arthur (X-01):** seed `decisions.md` and `progress_checklist.md`, create the MLflow experiment tree `digital_twin/*`, document the bar knobs, verify team write access to the publish area [data governance; simulation parametrization].",
        "  - **Arthur (X-01):** seed `decisions.md` and `progress_checklist.md`, publish the role table and bar policy, verify that those artifacts agree, and verify team write access to the publish area [data governance; simulation parametrization].",
    ),
    (
        "X-01 acceptance row",
        "  - [ ] `decisions.md`, `progress_checklist.md`, and `notebooks/README.md` exist in the team tree with first entries.",
        "  - [ ] X-01 artifact gate: the published plan, role table, bar policy, `decisions.md`, and `progress_checklist.md` exist and agree; no historical meeting or attendance record is required.\n  - [ ] `notebooks/README.md` exists in the team tree with its first entry.",
    ),
)


def build(source: Path, destination: Path, date: str) -> str:
    """Apply guarded X-01 replacements and write revision 9."""
    text = source.read_text(encoding="utf-8")
    missing = [label for label, old, _ in REPLACEMENTS if old not in text]
    if missing:
        raise ValueError(f"revision {source.name} lacks targets: {', '.join(missing)}")
    for _, old, new in REPLACEMENTS:
        text = text.replace(old, new)
    old_header = "Group 1 execution master, revision 8, dated 2026-09-05,"
    new_header = f"Group 1 execution master, revision 9, dated {date},"
    if old_header not in text:
        raise ValueError("revision 8 header is not in the expected form")
    text = text.replace(old_header, new_header, 1)
    paragraphs = text.split("\n\n")
    paragraphs[1] += (
        " Revision 9 makes X-01 an artifact gate: the published plan, role table, bar policy, progress checklist and "
        "decision log must exist and agree; a historical meeting or attendance record is not evidence of technical readiness "
        "and is not required."
    )
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text("\n\n".join(paragraphs), encoding="utf-8")
    temporary.replace(destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Build revision 9 and atomically advance its change-control record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=Path("/data/groups/digital_twin/plans"))
    parser.add_argument("--zone", default=os.environ.get("AS_LOG_TZ", "America/Los_Angeles"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    source = args.plans / "digital_twin_plan_rev8.md"
    destination = args.plans / "digital_twin_plan_rev9.md"
    record_path = args.plans / "plan_revision.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    measured = hashlib.sha256(source.read_bytes()).hexdigest()
    if int(record["revision"]) != 8 or measured != record["sha256"]:
        print("[REV done] status=FAILED reason=revision_8_not_at_frozen_record", flush=True)
        return 2
    now = datetime.now(UTC)
    date = now.astimezone(ZoneInfo(args.zone)).strftime("%Y-%m-%d")
    digest = build(source, destination, date)
    updated = {
        "revision": 9,
        "path": str(destination),
        "sha256": digest,
        "frozen_utc": now.isoformat(),
        "git_commit": record.get("git_commit", "not_a_git_worktree"),
        "git_worktree_state": record.get("git_worktree_state", "dirty"),
        "supersedes": {"revision": 8, "sha256": record["sha256"]},
        "change": "replace historical X-01 meeting evidence with current artifact consistency",
        "authoriser": "apmc5",
    }
    temporary = record_path.with_suffix(record_path.suffix + ".tmp")
    temporary.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    temporary.replace(record_path)
    print(
        f"[REV done] status=MEASURED revision=9 sha256={digest[:16]} record={record_path} "
        f"elapsed_s={time.perf_counter() - started:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
