#!/usr/bin/env python3
"""Build the publication record of every current Group 1 shared version from a consumer load check and the asset index.

Each record names the published path, version, manifest digest, recorded source commit and whether the load check found
it on main, the rebuild entry point and environment, the run record and whether the load check could read it, the load
verdict, and the known limitations: the index's scan defects, the pinned inputs whose sha256 changed, and a run record
the check could not read. The load check must cover exactly the versions the index lists as current; a check taken
before a newer version became current is refused rather than recorded against it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

FIELDS = ("deliverable", "version", "published_path", "manifest_sha256", "recorded_commit", "commit_on_main", "entry_point", "environment",
          "run_record", "run_record_state", "load_verdict", "known_limitations")
READABLE_RECORDS = {"sealed_readable", "sealed_subfolder_readable", "slurm_completed", "git_commit"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--load-csv", type=Path, required=True, help="table written by tools/reproduce_shared_asset.py load")
    parser.add_argument("--current-csv", type=Path, default=Path("/data/shared/assets/CURRENT.csv"), help="the asset index of current versions")
    parser.add_argument("--group", default="digital_twin", help="the group whose current versions are recorded")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    return parser.parse_args(argv)


def read_json(path: Path) -> dict:
    """A JSON file's object, or an empty one when the version carries no such file."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def coverage(load_rows: dict[tuple[str, str], dict], current_rows: list[dict]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Current versions the load check did not check, and checked versions that are no longer current."""
    current = {(r["deliverable"], r["current_version"]) for r in current_rows}
    return sorted(current - set(load_rows)), sorted(set(load_rows) - current)


def record(current: dict, load: dict) -> dict:
    """One publication record from a version's index row, its load-check row and its own publication files."""
    pin = Path(current["pin_path"])
    pub, rep = read_json(pin / "PUBLICATION.json"), read_json(pin / "REPRODUCE.json")
    limits = [current["defects"]] if current.get("defects") else []
    if load.get("inputs_bad"):
        limits.append(f"changed inputs {load['inputs_bad']}")
    if load.get("reproduce") == "present" and load.get("run_record_state") not in READABLE_RECORDS:
        limits.append(f"run record {load.get('run_record_state')}")
    commit_state = load.get("commit_state", "")
    return {
        "deliverable": current["deliverable"],
        "version": current["current_version"],
        "published_path": str(pin),
        "manifest_sha256": pub.get("manifest_sha256", ""),
        "recorded_commit": rep.get("commit", ""),
        "commit_on_main": {"on_main": "true", "unmerged": "false", "absent": "absent"}.get(commit_state, "none"),
        "entry_point": rep.get("entry_point", ""),
        "environment": rep.get("environment", ""),
        "run_record": rep.get("run_record", ""),
        "run_record_state": load.get("run_record_state", ""),
        "load_verdict": load["verdict"],
        "known_limitations": "; ".join(limits) or "none",
    }


def markdown(records: list[dict], load_csv: Path) -> str:
    """The records as one bullet per version, grouped by load verdict."""
    counts = {v: sum(r["load_verdict"] == v for r in records) for v in ("REPRODUCIBLE", "LOADS", "FAILS")}
    lines = ["# Group 1 Shared Asset Publication Records", "",
             f"One record per current Group 1 shared version, from the consumer load check `{load_csv.name}` and each version's `PUBLICATION.json` and `REPRODUCE.json`; the CSV beside this file carries every field, including the full entry point and environment.", "",
             "## Contents", ""]
    sections = [v for v in ("REPRODUCIBLE", "LOADS", "FAILS") if counts[v]]
    lines += [f"- [{i}. {v.title()}](#{i}-{v.lower()})" for i, v in enumerate(sections, 1)] + [""]
    for i, verdict in enumerate(sections, 1):
        lines += [f"## {i}. {verdict.title()}", ""]
        for r in (r for r in records if r["load_verdict"] == verdict):
            where = {"true": "on main", "false": "not on main", "absent": "absent from the checking clone"}.get(r["commit_on_main"], "state unknown")
            commit = f"`{r['recorded_commit'][:12]}` {where}" if r["recorded_commit"] else "none, no reproduction record"
            run = f"`{r['run_record']}` ({r['run_record_state']})" if r["run_record"] else "none"
            lines.append(f"- **{r['deliverable']} {r['version']}:** `{r['published_path']}`, manifest `{r['manifest_sha256'][:16]}`; commit {commit}; run record {run}; limitations: {r['known_limitations']}.")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"[RECORDS start] load_csv={args.load_csv} current_csv={args.current_csv} group={args.group}", flush=True)
    with args.load_csv.open(encoding="utf-8") as handle:
        load_rows = {(r["deliverable"], r["version"]): r for r in csv.DictReader(handle)}
    with args.current_csv.open(encoding="utf-8") as handle:
        current_rows = [r for r in csv.DictReader(handle) if r["group"] == args.group]
    unchecked, stale = coverage(load_rows, current_rows)
    if unchecked or stale:
        print(f"[RECORDS refused] the load check does not match the current versions: not checked {unchecked}; no longer current {stale}; run the load check again", file=sys.stderr)
        return 2
    records = [record(r, load_rows[(r["deliverable"], r["current_version"])]) for r in sorted(current_rows, key=lambda r: r["deliverable"])]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    counts = {v: sum(r["load_verdict"] == v for r in records) for v in ("REPRODUCIBLE", "LOADS", "FAILS")}
    print(f"[RECORDS csv] {args.out_csv} records={len(records)} {counts}", flush=True)
    if args.out_md:
        args.out_md.write_text(markdown(records, args.load_csv), encoding="utf-8")
        print(f"[RECORDS md] {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
