"""The GPU window ledger apportions each job's slices to the hours it ran, and the sealed week never exceeds the card."""

from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gpu_window_ledger", ROOT / "tools" / "gpu_window_ledger.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

RECORD = Path(os.environ.get("DT_RECORDS_ROOT", "/data/groups/digital_twin/records")) / "runs/render_fidelity_regression/gpu_windows_v1__20260930T154210Z__apmc5__644d2d/attempt/outputs"
START, END = dt.datetime.fromisoformat("2026-09-23T00:00"), dt.datetime.fromisoformat("2026-09-30T00:00")
needs_record = pytest.mark.skipif(not readable.is_dir(RECORD), reason=f"sealed ledger {RECORD} is not readable here")


def sealed_jobs() -> list[dict[str, object]]:
    with (RECORD / "team_card_20260923_20260930_jobs.csv").open(encoding="utf-8") as handle:
        return [{**row, "shards": int(row["shards"]), "elapsed_s": int(row["elapsed_s"])} for row in csv.DictReader(handle)]


@needs_record
def test_the_sealed_week_is_complete_and_never_exceeds_the_card():
    table = tool.occupancy(sealed_jobs(), START, END)
    assert len(table) == 168
    assert max(r["slices_total"] for r in table) <= tool.knobs()["card_slices"]


@needs_record
def test_apportioned_hours_sum_to_the_slice_hours_inside_the_period():
    jobs = sealed_jobs()
    table = tool.occupancy(jobs, START, END)
    apportioned = sum(r["slices_total"] for r in table)
    inside = 0.0
    for job in jobs:
        began, ended = max(tool.parse_time(job["start"]), START), min(tool.parse_time(job["end"]) or END, END)
        inside += job["shards"] * max((ended - began).total_seconds(), 0) / 3600
    assert apportioned == pytest.approx(inside, rel=1e-3)


@needs_record
def test_the_workload_table_rebuilds_from_the_sealed_jobs():
    rebuilt = {(r["account"], r["name"]): r for r in tool.workloads(sealed_jobs())}
    with (RECORD / "team_card_20260923_20260930_workloads.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            assert rebuilt[(row["account"], row["name"])]["slice_hours"] == pytest.approx(float(row["slice_hours"]))
