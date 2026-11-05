"""Cut plan revision 8 by moving the revision 7 note out of the document title."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TITLE = "# Group 1 Digital Twin Weekly Implementation Plan"
REVISION_7_NOTE = (
    "Revision 7 makes complete local run artifacts plus Slurm accounting authoritative, makes MLflow an optional "
    "observability mirror, removes private administrator credentials from acceptance, and states explicitly that "
    "Arthur Perotti's runs count because he is Group 1's named delivery owner and member."
)


def build(source: Path, destination: Path, date: str) -> str:
    """Correct the title and advance the immutable plan revision."""
    text = source.read_text(encoding="utf-8")
    malformed_title = f"{TITLE} {REVISION_7_NOTE}"
    if not text.startswith(malformed_title + "\n\n"):
        raise ValueError("revision 7 title is not in the expected form")
    text = text.replace(malformed_title, TITLE, 1)
    old_header = "Group 1 execution master, revision 7, dated 2026-09-04,"
    new_header = f"Group 1 execution master, revision 8, dated {date},"
    if old_header not in text:
        raise ValueError("revision 7 header is not in the expected form")
    text = text.replace(old_header, new_header, 1)
    paragraphs = text.split("\n\n")
    paragraphs[1] += (
        f" {REVISION_7_NOTE} Revision 8 corrects only the placement of that note from the H1 title into this revision "
        "paragraph; no task, acceptance bar, schedule, role, or evidence rule changes."
    )
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text("\n\n".join(paragraphs), encoding="utf-8")
    temporary.replace(destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Build revision 8 and atomically advance its change-control record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=Path("/data/groups/digital_twin/plans"))
    parser.add_argument("--zone", default=os.environ.get("AS_LOG_TZ", "America/Los_Angeles"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    source = args.plans / "digital_twin_plan_rev7.md"
    destination = args.plans / "digital_twin_plan_rev8.md"
    record_path = args.plans / "plan_revision.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    measured = hashlib.sha256(source.read_bytes()).hexdigest()
    if int(record["revision"]) != 7 or measured != record["sha256"]:
        print("[REV done] status=FAILED reason=revision_7_not_at_frozen_record", flush=True)
        return 2
    now = datetime.now(UTC)
    date = now.astimezone(ZoneInfo(args.zone)).strftime("%Y-%m-%d")
    digest = build(source, destination, date)
    updated = {
        "revision": 8,
        "path": str(destination),
        "sha256": digest,
        "frozen_utc": now.isoformat(),
        "git_commit": record.get("git_commit", "not_a_git_worktree"),
        "git_worktree_state": record.get("git_worktree_state", "dirty"),
        "supersedes": {"revision": 7, "sha256": record["sha256"]},
        "change": "formatting-only correction: move the revision 7 note from the H1 into the revision paragraph",
        "authoriser": "apmc5",
    }
    temporary = record_path.with_suffix(record_path.suffix + ".tmp")
    temporary.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    temporary.replace(record_path)
    print(
        f"[REV done] status=MEASURED revision=8 sha256={digest[:16]} record={record_path} "
        f"elapsed_s={time.perf_counter() - started:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
