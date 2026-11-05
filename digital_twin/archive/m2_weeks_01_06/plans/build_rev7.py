"""Cut plan revision 7 with local run evidence authoritative and MLflow optional."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPLACEMENTS = (
    (
        "workspace tracking",
        "scratch for ephemera, MLflow for every run.",
        "scratch for ephemera, complete local run evidence for every run, and optional MLflow mirroring when authenticated.",
    ),
    (
        "release tracking",
        "MLflow mandatory in release mode",
        "complete local run evidence mandatory in release mode and MLflow optional",
    ),
    (
        "experiment loop",
        "3. **Run:** through Slurm for anything on GPU, logged to MLflow (`http://jwst-ws:5000`, experiment `digital_twin/<task-id>`), checkpointed if longer than an hour.",
        "3. **Run:** through Slurm for anything on GPU, with parameters, metrics, artifacts, heartbeats and terminal state preserved locally, checkpointed if longer than an hour, and optionally mirrored to MLflow when authenticated.",
    ),
    (
        "evidence discipline",
        "- **Track every run:** MLflow experiment `digital_twin/<task-id>` with parameters, seed, and artifacts; a render sweep or validation run without tracking is a bug.",
        "- **Track every run locally:** preserve parameters, seed, code and input hashes, metrics, artifacts, heartbeats and terminal Slurm state in the run directory. This local record is authoritative. MLflow is optional observability when authenticated, and a rejected or absent private credential is never an acceptance failure.",
    ),
    (
        "week one goal",
        "- **Goals:** every member moving through the access checklist (complete by August 7); team infrastructure live",
        "- **Goals:** team execution readiness proven by an authorized member's Slurm GPU run with complete local evidence, with Arthur Perotti's runs counting because he is Group 1's named delivery owner and member; team infrastructure live",
    ),
    (
        "week one access row",
        "  - [ ] Every member has SSH, JupyterHub, a Slurm GPU job, and an MLflow run working, or a dated blocker in front of Arthur; members provide their own evidence and the release run scores the row from live accounting on each rerun. Revision 5 tiers this row as evidence rather than as release acceptance: it measures whether six people have finished setting up their accounts, which is a real management item with an owner and a date and is not a property of the asset a release publishes. It is scored on every run, it is reported openly when it is short, and it does not hold a technical gate closed.",
        "  - [ ] Team execution readiness is proven by an authorized Group 1 member's successful Slurm GPU run with complete local evidence. Arthur Perotti's runs count because he is the named delivery owner and a Group 1 member. Individual account setup remains operational guidance, and MLflow is optional.",
    ),
    (
        "throughput task",
        "as a Slurm job logged to MLflow; this number sizes the LOD sweep",
        "as a Slurm job with the throughput stored in its local artifacts; this number sizes the LOD sweep",
    ),
    (
        "m1 owner task",
        "  - **Arthur (M1):** walk every member's access evidence, record M1 in the decision log, agree the week 3 GPU schedule for the LOD sweep [data governance].",
        "  - **Arthur (M1):** preserve one authorized Group 1 Slurm GPU run with complete local evidence, record M1 in the decision log, and agree the week 3 GPU schedule for the LOD sweep [data governance].",
    ),
    (
        "render baseline row",
        "  - [ ] The render baseline run is in MLflow with its sidecar archived.",
        "  - [ ] The render baseline run has its sidecar, parameters, metrics, artifacts and terminal Slurm state archived locally; MLflow mirroring is optional.",
    ),
    (
        "m1 exit row",
        "  - [ ] M1 exit: every member ran a Slurm GPU job and logged an MLflow run; the decision log exists with entries. As with the week 1 access row, revision 5 tiers the per-member half of this as evidence rather than as release acceptance; the decision log's existence stays a release row, because it is an artifact the run produces.",
        "  - [ ] M1 exit: an authorized Group 1 member completed a Slurm GPU run with complete local evidence and the decision log exists with entries. Arthur Perotti's runs count; neither per-member repetition nor MLflow is required.",
    ),
)


def build(source: Path, destination: Path, date: str) -> tuple[str, list[str]]:
    """Apply every guarded replacement and write the next immutable revision."""
    text = source.read_text(encoding="utf-8")
    missing = [label for label, old, _ in REPLACEMENTS if old not in text]
    if missing:
        raise ValueError(f"revision {source.name} lacks targets: {', '.join(missing)}")
    for _, old, new in REPLACEMENTS:
        text = text.replace(old, new)
    old_header = "Group 1 execution master, revision 6, dated 2026-09-04,"
    new_header = f"Group 1 execution master, revision 7, dated {date},"
    if old_header not in text:
        raise ValueError("revision header is not in the expected form")
    text = text.replace(old_header, new_header, 1)
    paragraphs = text.split("\n\n", maxsplit=1)
    paragraphs[0] += (
        " Revision 7 makes complete local run artifacts plus Slurm accounting authoritative, makes MLflow an optional"
        " observability mirror, removes private administrator credentials from acceptance, and states explicitly that"
        " Arthur Perotti's runs count because he is Group 1's named delivery owner and member."
    )
    text = "\n\n".join(paragraphs)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest(), [label for label, _, _ in REPLACEMENTS]


def main(argv: list[str] | None = None) -> int:
    """Build revision 7 and atomically advance the revision record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=Path("/data/groups/digital_twin/plans"))
    parser.add_argument("--zone", default=os.environ.get("AS_LOG_TZ", "America/Los_Angeles"))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    source = args.plans / "digital_twin_plan_rev6.md"
    destination = args.plans / "digital_twin_plan_rev7.md"
    record_path = args.plans / "plan_revision.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if int(record["revision"]) != 6 or hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
        print("[REV done] status=FAILED reason=revision_6_not_at_frozen_record", flush=True)
        return 2
    now = datetime.now(UTC)
    date = now.astimezone(ZoneInfo(args.zone)).strftime("%Y-%m-%d")
    digest, applied = build(source, destination, date)
    for label in applied:
        print(f"[REV step] applied={label}", flush=True)
    updated = {
        "revision": 7,
        "path": str(destination),
        "sha256": digest,
        "frozen_utc": now.isoformat(),
        "git_commit": record.get("git_commit", "not_a_git_worktree"),
        "git_worktree_state": record.get("git_worktree_state", "dirty"),
        "supersedes": {"revision": 6, "sha256": record["sha256"]},
        "change": "local artifacts and Slurm accounting are authoritative; MLflow and per-member repetition are optional; apmc5 runs count for Group 1",
        "authoriser": "apmc5",
    }
    temporary = record_path.with_suffix(record_path.suffix + ".tmp")
    temporary.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    temporary.replace(record_path)
    print(
        f"[REV done] status=MEASURED revision=7 sha256={digest[:16]} record={record_path} "
        f"elapsed_s={time.perf_counter() - started:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
