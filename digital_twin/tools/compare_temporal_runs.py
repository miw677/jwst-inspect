#!/usr/bin/env python3
"""Compare every fault command, truth record and truth stream of two sealed temporal fault-episode attempts and judge whether the candidate reproduces the reference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def knob(name: str, default: str) -> str:
    """Read a knob from the environment with its documented default."""
    return os.environ.get(name, default)


SCOPE = {
    "command": knob("DT_TEMPORAL_COMPARE_COMMANDS", "commands/**/fault_command.json"),
    "truth": knob("DT_TEMPORAL_COMPARE_TRUTH", "episodes/**/truth/*.json"),
    "stream": knob("DT_TEMPORAL_COMPARE_STREAMS", "episodes/**/truth/*.parquet"),
}
ALLOWED_FIELDS = tuple(f for f in knob("DT_TEMPORAL_ALLOWED_FIELDS", ".registry_sha256,.events[].registry_sha256,.elapsed_s").split(",") if f)
WORKERS = int(knob("DT_TEMPORAL_COMPARE_WORKERS", "8"))
PROGRESS_EVERY = int(knob("DT_TEMPORAL_COMPARE_PROGRESS_EVERY", "500"))


def field_differences(a, b, path: str = "") -> set[str]:
    """Return the field paths at which two parsed JSON values differ, with list positions folded to []."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: set[str] = set()
        for key in set(a) | set(b):
            if key not in a or key not in b:
                out.add(f"{path}.{key}")
            else:
                out |= field_differences(a[key], b[key], f"{path}.{key}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        out = {f"{path}[]#length"} if len(a) != len(b) else set()
        for x, y in zip(a, b):
            out |= field_differences(x, y, f"{path}[]")
        return out
    return set() if a == b else {path or "."}


def sha256(path: Path) -> str:
    """Return the sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_one(kind: str, rel: str, reference: Path, candidate: Path) -> dict:
    """Compare one relative path between the two output trees."""
    ref, cand = reference / rel, candidate / rel
    row = {"kind": kind, "path": rel, "status": "", "differing_fields": "", "reference_sha256": "", "candidate_sha256": ""}
    if not ref.exists() or not cand.exists():
        row["status"] = "missing_candidate" if ref.exists() else "missing_reference"
        return row
    row["reference_sha256"], row["candidate_sha256"] = sha256(ref), sha256(cand)
    if row["reference_sha256"] == row["candidate_sha256"]:
        row["status"] = "identical"
    elif kind == "stream":
        row["status"] = "differs"
    else:
        fields = sorted(field_differences(json.loads(ref.read_text(encoding="utf-8")), json.loads(cand.read_text(encoding="utf-8"))))
        row["differing_fields"] = ";".join(fields)
        row["status"] = "fields_differ" if fields else "identical_parsed"
    return row


def attempt_identity(root: Path) -> dict:
    """Name an attempt by its id and, when sealed, its seal's manifest digest."""
    seal = root.parent / "seal.json"
    record = json.loads(seal.read_text(encoding="utf-8")) if seal.exists() else {}
    return {"root": str(root), "attempt_id": record.get("attempt_id", root.name), "manifest_sha256": record.get("manifest_sha256")}


def main() -> None:
    """Run the comparison and write its table and verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="attempt root of the run to reproduce")
    parser.add_argument("--candidate", required=True, type=Path, help="attempt root of the rerun")
    parser.add_argument("--out", required=True, type=Path, help="directory for comparison.csv and comparison.json")
    args = parser.parse_args()
    started = time.monotonic()
    reference, candidate = args.reference / "outputs", args.candidate / "outputs"
    for label, tree in (("reference", reference), ("candidate", candidate)):
        if not tree.is_dir():
            raise SystemExit(f"{label} has no outputs folder: {tree}")
    print(f"[COMPARE start] reference={args.reference} candidate={args.candidate} scope={SCOPE} allowed_fields={ALLOWED_FIELDS} workers={WORKERS}", flush=True)
    jobs = []
    for kind, pattern in SCOPE.items():
        paths = sorted({p.relative_to(tree).as_posix() for tree in (reference, candidate) for p in tree.glob(pattern) if p.is_file()})
        print(f"[COMPARE scope] kind={kind} pattern={pattern} paths={len(paths)}", flush=True)
        jobs += [(kind, rel) for rel in paths]
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for index, row in enumerate(pool.map(lambda job: compare_one(job[0], job[1], reference, candidate), jobs), 1):
            rows.append(row)
            if index % PROGRESS_EVERY == 0 or index == len(jobs):
                print(f"[COMPARE progress] {index}/{len(jobs)} compared elapsed={time.monotonic() - started:.1f}s", flush=True)
    census = Counter((r["kind"], r["status"]) for r in rows)
    fields = Counter(f for r in rows for f in r["differing_fields"].split(";") if f)
    outside = sorted(f for f in fields if f not in ALLOWED_FIELDS)
    failures = [r["path"] for r in rows if r["status"] in ("missing_reference", "missing_candidate", "differs")]
    reasons = [f"{len(failures)} paths missing on one side or differing as streams"] if failures else []
    reasons += [f"fields outside the allowed set differ: {outside}"] if outside else []
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"cannot read the tool's commit: {error}")
    summary = {
        "schema": "dt-temporal-run-comparison-v1",
        "reference": attempt_identity(args.reference),
        "candidate": attempt_identity(args.candidate),
        "tool_commit": commit,
        "scope": SCOPE,
        "allowed_fields": list(ALLOWED_FIELDS),
        "paths": len(rows),
        "by_kind_and_status": {f"{kind}:{status}": count for (kind, status), count in sorted(census.items())},
        "differing_fields": dict(sorted(fields.items())),
        "reproduced": not reasons,
        "reasons": reasons,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    table, record = args.out / "comparison.csv", args.out / "comparison.json"
    print(f"[COMPARE write] table={table} record={record}", flush=True)
    with (table.with_suffix(".csv.tmp")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["kind", "path", "status"])
        writer.writeheader()
        writer.writerows(rows)
    table.with_suffix(".csv.tmp").replace(table)
    record.with_suffix(".json.tmp").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    record.with_suffix(".json.tmp").replace(record)
    print(f"[COMPARE done] paths={len(rows)} by_kind_and_status={summary['by_kind_and_status']} differing_fields={summary['differing_fields']} reproduced={summary['reproduced']} reasons={reasons} elapsed={summary['elapsed_s']}s", flush=True)
    if reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
