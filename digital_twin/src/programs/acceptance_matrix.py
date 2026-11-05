"""Join a chain's per-stage acceptance verdicts into one matrix, optionally against a comparison chain.

Resolves a chain from the ledger by the job id embedded in its per-stage log names, reads each stage's
acceptance report, and writes one row per criterion carrying the measured value and the artifact that
carries it. A criterion present in the comparison chain also carries its earlier verdict and value, so a
re-certification shows what moved. Historical week chains read identically: a week id is one kind of stage id.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

FIELDS = (
    "criterion_id",
    "stage",
    "criterion",
    "verdict",
    "measured",
    "evidence",
    "run_id",
    "config_hash",
    "before_verdict",
    "before_measured",
    "before_run_id",
    "moved",
)


def ledger_stage(row: dict[str, str]) -> str:
    """The stage id of one ledger row, reading the historical week column when the stage column is absent."""
    return row.get("stage") or row.get("week") or ""


def chain_runs(ledger: Path, job: str) -> list[Path]:
    """Run directories belonging to one chain, in stage order, resolved from the ledger's log column."""
    return chain_runs_many(ledger, [job])


def chain_runs_many(ledger: Path, jobs: list[str]) -> list[Path]:
    """Resolve one run per stage across ordered resume jobs, with later jobs superseding earlier stages."""
    if not ledger.exists():
        raise FileNotFoundError(f"ledger not found: {ledger}")
    found: dict[str, Path] = {}
    rows = list(csv.DictReader(ledger.read_text(encoding="utf-8").splitlines()))
    for job in jobs:
        for row in rows:
            log = row.get("log") or ""
            if log.endswith(f"_{job}.log"):
                directory = Path(row.get("run_dir") or "")
                if directory.is_dir() and row.get("green") == "True":
                    found[ledger_stage(row)] = directory
    return [found[stage] for stage in sorted(found)]


def read_stage(run_dir: Path) -> dict[str, Any]:
    """The acceptance report for one stage, or an empty record when the stage never wrote one."""
    report = run_dir / "reports" / "acceptance.json"
    if not report.exists():
        return {"run_id": run_dir.name, "stage": run_dir.name, "criteria": [], "missing": True}
    payload = json.loads(report.read_text(encoding="utf-8"))
    if "stage" not in payload and "week" in payload:
        payload["stage"] = payload["week"]
    payload["missing"] = False
    return payload


def collect(run_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """Every criterion across a chain, keyed by criterion id."""
    rows: dict[str, dict[str, Any]] = {}
    for run_dir in run_dirs:
        stage = read_stage(run_dir)
        for record in stage.get("criteria", []):
            rows[record["id"]] = {
                "criterion_id": record.get("id", ""),
                "stage": stage.get("stage", run_dir.name),
                "criterion": record.get("criterion", ""),
                "verdict": record.get("verdict", ""),
                "measured": record.get("measured", ""),
                "evidence": record.get("evidence", ""),
                "run_id": stage.get("run_id", run_dir.name),
                "config_hash": (stage.get("config_hash") or "")[:16],
            }
    return rows


def build(current: dict[str, dict[str, Any]], before: dict[str, dict[str, Any]], *, compared: bool = True) -> list[dict[str, Any]]:
    """Merge the current chain against the comparison chain, marking what changed."""
    merged = []
    for key in sorted(current, key=lambda name: (name[:2], name)):
        row = dict(current[key])
        earlier = before.get(key, {})
        row["before_verdict"] = earlier.get("verdict", "")
        row["before_measured"] = earlier.get("measured", "")
        row["before_run_id"] = earlier.get("run_id", "")
        if not compared:
            row["moved"] = "no_baseline_requested"
        elif not earlier:
            row["moved"] = "new"
        elif earlier.get("verdict") != row["verdict"]:
            row["moved"] = f"verdict {earlier.get('verdict')} to {row['verdict']}"
        elif earlier.get("measured") != row["measured"]:
            row["moved"] = "measured value changed"
        else:
            row["moved"] = "identical"
        merged.append(row)
    return merged


def write_matrix(rows: list[dict[str, Any]], out: Path) -> Path:
    """Write the matrix atomically so a partial file is never mistaken for a complete one."""
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out)
    if not out.exists() or out.stat().st_size == 0:
        raise OSError(f"matrix write failed or produced an empty file: {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-root", type=Path, default=Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution"))
    parser.add_argument("--job", required=True, help="chain job id, or ordered comma-separated resume job ids whose weeks are scored")
    parser.add_argument("--compare-job", default="", help="earlier chain job id to compare against")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    ledger = args.team_root / "runs" / "ledger.csv"
    out = args.out or args.team_root / "docs" / "weeks1_6_acceptance_matrix.csv"
    print(f"[MATRIX start] ledger={ledger} job={args.job} compare_job={args.compare_job or 'none'} out={out}", flush=True)

    jobs = [value.strip() for value in args.job.split(",") if value.strip()]
    run_dirs = chain_runs_many(ledger, jobs)
    print(f"[MATRIX step] chain={','.join(jobs)} stages_resolved={len(run_dirs)}", flush=True)
    if not run_dirs:
        print(f"[MATRIX done] status=FAILED reason=no_ledger_rows_for_job job={args.job}", flush=True)
        return 2

    current = collect(run_dirs)
    print(f"[MATRIX step] criteria_current={len(current)} stages={','.join(d.name for d in run_dirs)}", flush=True)

    before: dict[str, dict[str, Any]] = {}
    if args.compare_job:
        compare_dirs = chain_runs(ledger, args.compare_job)
        before = collect(compare_dirs)
        print(f"[MATRIX step] compare={args.compare_job} stages_resolved={len(compare_dirs)} criteria_before={len(before)}", flush=True)

    rows = build(current, before, compared=bool(args.compare_job))
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    moved = sum(1 for row in rows if row["moved"] not in ("identical", "", "no_baseline_requested"))
    no_evidence = sum(1 for row in rows if not row["evidence"])

    write_matrix(rows, out)
    verdicts = " ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    print(f"[MATRIX done] rows={len(rows)} {verdicts} moved={moved} without_evidence_path={no_evidence} out={out} kib={out.stat().st_size / 1024:,.1f} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if counts.get("PASS", 0) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
