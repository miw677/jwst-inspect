"""Withdraw multi-user acceptance from the canonical whole-project plan, per decision D-112.

The canonical plan is root-owned and read-only to every member account, so this cannot run from a member
session. It applies the same replacements already made in the Digital Twin working copies: each bar that
required a second person keeps the property it was testing and drops the second party. Idempotent, refuses
to write unless every target is found, and prints what it changed. Run with --apply to write; the default
reports what would change and touches nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
from pathlib import Path

CANONICAL = Path("/data/shared/project/implementation_plan_kickoff.md")

REPLACEMENTS = (
    (
        "G1-13 reuse guide bar",
        "- **Acceptance bar:** acceptance script green; manifest 100% complete; reuse guide tested by a non-author (fresh-eyes load on a clean account).",
        "- **Acceptance bar:** acceptance script green; manifest 100% complete; reuse guide verified by executing its own steps against the published release with no team-tree paths on the search path. The non-author clean-account drill is withdrawn by D-111.",
    ),
    (
        "G1-16 reuse guide bar",
        "- **Acceptance bar:** a user of another group loads the scene and renders from the guide alone, no help (drill recorded in the decision log).",
        "- **Acceptance bar:** the guide's own steps load the scene and render from the guide alone, executed with no team-tree paths on the search path and no out-of-band knowledge, recorded in the decision log. A user from another group is not required, per D-111.",
    ),
    (
        "G2-14 data card bar",
        "- **Acceptance bar:** a user who did not build the pipeline regenerates the fixed-seed sample from the instructions alone (drill recorded); card reviewed by Group 3.",
        "- **Acceptance bar:** the fixed-seed sample regenerates from the instructions alone, executed in a clean environment with no pipeline-tree paths on the search path, and reproduces byte for byte under the same seeds (drill recorded); the card's claims are checked against the stored artifacts they cite. Neither a second person nor a Group 3 reviewer is required, per D-112.",
    ),
    (
        "G3-13 failure taxonomy bar",
        "- **Acceptance bar:** every taxonomy class has example rollouts (clips plus sidecars) and a quantitative signature; cross-referenced with Group 2's perception failure modes; the report reviewed by a non-author from another group.",
        "- **Acceptance bar:** every taxonomy class has example rollouts (clips plus sidecars) and a quantitative signature, and every claim in the report resolves to the parquet or CSV cell it cites. The cross-reference against Group 2's published failure modes is made against their published artifact rather than in a joint session, and a non-author reviewer is not required, per D-112.",
    ),
    (
        "G1-16 checklist row",
        "- [ ] **G1-16** Reuse guide fresh-eyes drill passed (Seema Kavatkar)",
        "- [ ] **G1-16** Reuse guide steps execute against the published release (Seema Kavatkar). Non-author drill withdrawn by D-111.",
    ),
    (
        "G2-14 checklist row",
        "- [ ] **G2-14** Data card plus quality report plus regeneration drill passed (Crystal Huang)",
        "- [ ] **G2-14** Data card plus quality report plus regeneration drill passed, single-user (Crystal Huang). Second-person and Group 3 review withdrawn by D-112.",
    ),
    (
        "X-06 checklist row",
        "- [ ] **X-06** Reproducibility audit: each group reproduces another group's package from docs alone (delivery owners, Dec 14-17)",
        "- [ ] **X-06** Reproducibility audit: each group reproduces its own package from its published docs alone, in a clean environment (delivery owners, Dec 14-17). Reciprocal cross-group auditing withdrawn by D-112.",
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=CANONICAL)
    parser.add_argument("--apply", action="store_true", help="write the change; without it nothing is written")
    args = parser.parse_args(argv)

    if not args.plan.is_file():
        print(f"[PATCH done] status=FAILED reason=plan_absent path={args.plan}", flush=True)
        return 2
    text = args.plan.read_text(encoding="utf-8")
    before = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"[PATCH start] plan={args.plan} sha256={before[:16]} apply={args.apply} targets={len(REPLACEMENTS)}", flush=True)

    pending, already, missing = [], [], []
    for label, old, new in REPLACEMENTS:
        if old in text:
            pending.append((label, old, new))
        elif new in text:
            already.append(label)
        else:
            missing.append(label)
        state = "pending" if old in text else ("already_applied" if new in text else "NOT_FOUND")
        print(f"[PATCH step] {label}: {state}", flush=True)

    if missing:
        print(f"[PATCH done] status=FAILED reason=targets_not_found count={len(missing)} labels={','.join(missing)}", flush=True)
        return 3
    if not pending:
        print(f"[PATCH done] status=MEASURED reason=already_applied applied=0 already={len(already)} sha256={before[:16]}", flush=True)
        return 0
    if not args.apply:
        print(f"[PATCH done] status=MEASURED reason=dry_run would_apply={len(pending)} already={len(already)} nothing_written", flush=True)
        return 0

    for _, old, new in pending:
        text = text.replace(old, new)
    original = args.plan.stat()
    temporary = args.plan.with_suffix(args.plan.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.chmod(stat.S_IMODE(original.st_mode))
    os.chown(temporary, original.st_uid, original.st_gid)
    print(f"[PATCH step] preserving mode={stat.S_IMODE(original.st_mode):04o} uid={original.st_uid} gid={original.st_gid}", flush=True)
    temporary.replace(args.plan)
    after = hashlib.sha256(args.plan.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    print(f"[PATCH done] status=MEASURED applied={len(pending)} already={len(already)} sha256_before={before[:16]} sha256_after={after[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
