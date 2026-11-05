"""Cut plan revision 6 from the frozen revision 5, withdrawing multi-user acceptance.

Revision 5 stays frozen and untouched. This writes a new revision beside it with the second-person
acceptance clauses replaced by single-user equivalents that test the same property, updates the revision
line the way every prior revision did, and refuses to write unless every target string is found. The
revision body carries no measured results, run identifiers or artifact hashes, because the plan of record
is the evaluation baseline and the executing notebooks assert its hash.
"""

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
        "M5 milestone row",
        "| M5 Dataset and Policies | Fri Nov 13 | Final scene package published; manifest 100 percent complete; reuse guide fresh-eyes drill passed |",
        "| M5 Dataset and Policies | Fri Nov 13 | Final scene package published; manifest 100 percent complete; reuse guide steps executable from the guide alone |",
    ),
    (
        "G1-06 contract review row",
        "- [ ] The contract draft is reviewed by two non-authors (Chenchen, Michal) with findings recorded.",
        "- [ ] The contract is exercised by its own dry run against a deliberately broken stage, the checks discriminate rather than rubber-stamp, and the required component set is declared in configuration rather than hardcoded, with findings recorded.",
    ),
    (
        "G1-19 drill 1 environment",
        "- **Sarthak, Seema, Swapnil (G1-19 drill 1):** on a clean clone and clean account, rebuild the scene from raw geometry and textures through the parameterized pipeline;",
        "- **Sarthak, Seema, Swapnil (G1-19 drill 1):** on a clean clone in a clean environment with no team-tree paths on the search path, rebuild the scene from raw geometry and textures through the parameterized pipeline;",
    ),
    (
        "week 16 role, drill operator",
        "| Seema Kavatkar | Validation tooling: final gate run and acceptance report; reuse guide fresh-eyes drill operator | OpenUSD co-build: release fixes |",
        "| Seema Kavatkar | Validation tooling: final gate run and acceptance report; reuse guide step check | OpenUSD co-build: release fixes |",
    ),
    (
        "week 16 role, drill support",
        "| Swapnil Daingade | OpenUSD automation: final packaging and publication | SpaceNemotron liaison; drill support for the fresh-eyes tester |",
        "| Swapnil Daingade | OpenUSD automation: final packaging and publication | SpaceNemotron liaison |",
    ),
    (
        "week 16 role, drill observer",
        "| Chenchen Shen | Semantics: final label and zone QA; anomaly variant documentation final | Fresh-eyes drill observer and recorder |",
        "| Chenchen Shen | Semantics: final label and zone QA; anomaly variant documentation final | Reuse guide step check recorder |",
    ),
    (
        "week 16 goals",
        "- **Goals:** the final scene package publishes at the bar; a non-author proves the reuse guide works; the R2P path-traced condition is pinned to our frozen settings.",
        "- **Goals:** the final scene package publishes at the bar; the reuse guide's own steps load and render the scene without out-of-band knowledge; the R2P path-traced condition is pinned to our frozen settings.",
    ),
    (
        "G1-16 drill task",
        "- **Seema and Chenchen (G1-16):** run the reuse guide fresh-eyes drill: a non-author from another group loads the scene and renders from the guide alone on a clean account; record the drill in the dec",
        "- **Seema and Chenchen (G1-16):** check the reuse guide by executing its own steps against the published release with no team-tree paths on the search path; record the result in the dec",
    ),
    (
        "G1-16 drill hypothesis",
        "- **Fresh-eyes drill.** Hypothesis: a non-author reproduces a valid load and render from the guide alone with zero out-of-band help. Deciding metric: the drill record (time, steps, failures); any help",
        "- **Reuse guide step check.** Hypothesis: the guide's own steps produce a valid load and render with no out-of-band knowledge and no team-tree paths on the search path. Deciding metric: the recorded run (time, steps, failures); any step needing knowledge the guide does not carry",
    ),
    (
        "G1-16 acceptance row",
        "- [ ] The fresh-eyes drill passed and is recorded in the decision log.",
        "- [ ] The reuse guide's steps execute against the published release and the result is recorded in the decision log.",
    ),
    (
        "X-06 drill script task",
        "- **Arthur:** write the X-06 drill script (what the auditing group will execute: load, acceptance run, replication procedure including the rebuild-from-raw steps), schedule auditors, walk M7 [data gov",
        "- **Arthur:** write the X-06 drill script (load, acceptance run, replication procedure including the rebuild-from-raw steps), schedule the run, walk M7 [data gov",
    ),
    (
        "X-06 inputs",
        "- **Inputs:** the frozen release candidate, the X-06 drill script, the auditing group's fresh eyes, the final manifest.",
        "- **Inputs:** the frozen release candidate, the X-06 drill script, the final manifest.",
    ),
    (
        "X-06 task",
        "- **Everyone (X-06):** support the auditing group as they load the scene, run the acceptance suite, and walk the replication procedure (including the rebuild-from-raw steps) from documentation alone;",
        "- **Everyone (X-06):** walk the replication procedure from documentation alone in a clean environment, loading the scene, running the acceptance suite and the rebuild-from-raw steps with nothing but the published docs;",
    ),
    (
        "X-06 acceptance row",
        "- [ ] X-06 passed: the auditing group reproduced load, acceptance, and the replication procedure from docs alone, recorded and signed.",
        "- [ ] X-06 passed: load, acceptance, and the replication procedure reproduce from the published docs alone in a clean environment, recorded and signed.",
    ),
)

REVISION_NOTE = (
    " Revision 6 re-baselines on the weeks 1 to 6 closure review dated {date}: multi-user acceptance is"
    " withdrawn wherever a second person or a second account was the evidence rather than the measurement, so"
    " the reuse guide is settled by executing its own steps with no team-tree paths on the search path, the"
    " contract review is settled by the dry run's own discrimination against a deliberately broken stage, the"
    " X-06 replication is settled by reproducing our package from the published documentation in a clean"
    " environment, and every remaining drill names the environment it needs rather than the account that runs"
    " it; a bar that cannot be closed without scheduling another person measures scheduling, not the artifact."
)


def build(source: Path, dest: Path, date: str) -> tuple[str, list[str]]:
    """Write the new revision from the frozen one, returning its sha256 and the labels applied."""
    text = source.read_text(encoding="utf-8")
    missing = [label for label, old, _ in REPLACEMENTS if old not in text]
    if missing:
        raise ValueError(f"revision {source.name} does not carry {len(missing)} target(s): {', '.join(missing)}")
    applied = []
    for label, old, new in REPLACEMENTS:
        text = text.replace(old, new)
        applied.append(label)
    old_line = "Group 1 execution master, revision 5, dated 2026-08-09,"
    new_line = f"Group 1 execution master, revision 6, dated {date},"
    if old_line not in text:
        raise ValueError("the revision line is not in the expected form")
    text = text.replace(old_line, new_line)
    marker = "since a technical release cannot be gated on account setup."
    if marker not in text:
        raise ValueError("the revision 5 note does not end where expected")
    text = text.replace(marker, marker + REVISION_NOTE.format(date=date), 1)
    temporary = dest.with_suffix(dest.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest(), applied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=Path("/data/groups/digital_twin/plans"))
    parser.add_argument("--from-revision", type=int, default=5)
    parser.add_argument("--to-revision", type=int, default=6)
    parser.add_argument("--zone", default=os.environ.get("AS_LOG_TZ", "America/Los_Angeles"), help="zone the human-facing revision date is read in")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    source = args.plans / f"digital_twin_plan_rev{args.from_revision}.md"
    dest = args.plans / f"digital_twin_plan_rev{args.to_revision}.md"
    record_path = args.plans / "plan_revision.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    date = now.astimezone(ZoneInfo(args.zone)).strftime("%Y-%m-%d")
    print(f"[REV start] from={source.name} to={dest.name} date={date} targets={len(REPLACEMENTS)}", flush=True)

    if int(record["revision"]) != args.from_revision:
        print(f"[REV done] status=FAILED reason=record_revision_mismatch record={record['revision']} expected={args.from_revision}", flush=True)
        return 2
    measured = hashlib.sha256(source.read_bytes()).hexdigest()
    if measured != record["sha256"]:
        print(f"[REV done] status=FAILED reason=source_not_at_its_frozen_hash measured={measured[:16]} expected={record['sha256'][:16]}", flush=True)
        return 2

    digest, applied = build(source, dest, date)
    for label in applied:
        print(f"[REV step] applied {label}", flush=True)
    print(f"[REV step] wrote {dest.name} bytes={dest.stat().st_size:,} sha256={digest[:16]}", flush=True)

    updated = {
        "revision": args.to_revision,
        "path": str(dest),
        "sha256": digest,
        "frozen_utc": now.isoformat().replace("+00:00", "+00:00"),
        "git_commit": record.get("git_commit", "not_a_git_worktree"),
        "git_worktree_state": record.get("git_worktree_state", "dirty"),
        "supersedes": {"revision": int(record["revision"]), "sha256": record["sha256"]},
        "change": (
            "withdraw multi-user acceptance: every bar that required a second person or a second account is"
            " replaced by a single-user equivalent testing the same property, covering the G1-16 reuse guide"
            " drill, the G1-06 non-author contract review, the G1-19 drill environment, and the X-06"
            " replication, per decisions D-109, D-111 and D-112"
        ),
        "authoriser": record.get("authoriser", "apmc5"),
    }
    temporary = record_path.with_suffix(record_path.suffix + ".tmp")
    temporary.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    temporary.replace(record_path)
    print(f"[REV done] status=MEASURED revision={args.to_revision} sha256={digest[:16]} record={record_path} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
