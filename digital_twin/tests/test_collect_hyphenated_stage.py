"""A notebook titled with hyphens finds the run summary its underscore experiment id wrote, so its proof set records the job that ran it."""

import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("collect_notebook_exports", ROOT / "tools" / "collect_notebook_exports.py")
collect_notebook_exports = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collect_notebook_exports)


def run_summary(attempt: Path, run: str, job: str, mtime: float) -> None:
    reports = attempt / "outputs/runs" / run / "reports"
    reports.mkdir(parents=True)
    (reports / "run_summary.json").write_text(json.dumps({"run_id": run, "slurm_job_id": job}))
    os.utime(reports / "run_summary.json", (mtime, mtime))


def test_hyphenated_stage_reads_the_newest_underscore_run(tmp_path):
    run_summary(tmp_path, "20261019T205909Z_sim_to_real_gap_analysis_full", "23155", 1_000.0)
    run_summary(tmp_path, "20261019T214226Z_sim_to_real_gap_analysis_full", "23168", 2_000.0)
    assert collect_notebook_exports.newest_run_summary(tmp_path, "sim-to-real-gap-analysis")["slurm_job_id"] == "23168"


def test_underscore_stage_is_unchanged_and_other_experiments_are_not_matched(tmp_path):
    run_summary(tmp_path, "20261019T205909Z_sim_to_real_gap_analysis_full", "23155", 1_000.0)
    run_summary(tmp_path, "20261019T214226Z_release_gate_v1_full", "99999", 2_000.0)
    assert collect_notebook_exports.newest_run_summary(tmp_path, "sim_to_real_gap_analysis")["slurm_job_id"] == "23155"
    assert collect_notebook_exports.newest_run_summary(tmp_path, "lookdev-review-v1") == {}
