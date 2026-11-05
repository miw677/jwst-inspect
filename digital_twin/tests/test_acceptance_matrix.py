"""Acceptance matrices compose ordered resume jobs without relabeling run identity."""

from __future__ import annotations

import csv
from pathlib import Path

from programs import acceptance_matrix

FIELDS = ("week", "started_utc", "ended_utc", "exit_code", "elapsed_s", "run_dir", "green", "log")


def write_ledger(path: Path, rows: list[dict[str, str]]) -> None:
    """Write a minimal chain ledger."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_later_resume_job_supersedes_only_the_weeks_it_completed(tmp_path: Path) -> None:
    rows = []
    for week in range(1, 5):
        run_dir = tmp_path / f"job_a_week_{week:02d}"
        run_dir.mkdir()
        rows.append(
            {
                "week": f"week_{week:02d}",
                "started_utc": "",
                "ended_utc": "",
                "exit_code": "0",
                "elapsed_s": "1",
                "run_dir": str(run_dir),
                "green": "True",
                "log": f"/logs/week_{week:02d}_job_a.log",
            }
        )
    failed = tmp_path / "job_a_week_05"
    failed.mkdir()
    rows.append(
        {
            "week": "week_05",
            "started_utc": "",
            "ended_utc": "",
            "exit_code": "1",
            "elapsed_s": "1",
            "run_dir": str(failed),
            "green": "False",
            "log": "/logs/week_05_job_a.log",
        }
    )
    resumed = []
    for week in (5, 6):
        run_dir = tmp_path / f"job_b_week_{week:02d}"
        run_dir.mkdir()
        resumed.append(run_dir)
        rows.append(
            {
                "week": f"week_{week:02d}",
                "started_utc": "",
                "ended_utc": "",
                "exit_code": "0",
                "elapsed_s": "1",
                "run_dir": str(run_dir),
                "green": "True",
                "log": f"/logs/week_{week:02d}_job_b.log",
            }
        )
    ledger = tmp_path / "ledger.csv"
    write_ledger(ledger, rows)
    selected = acceptance_matrix.chain_runs_many(ledger, ["job_a", "job_b"])
    assert len(selected) == 6
    assert selected[-2:] == resumed
