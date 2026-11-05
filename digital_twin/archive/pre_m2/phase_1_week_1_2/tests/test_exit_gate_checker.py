"""The exit-gate checker is an instrument, so it is tested against a run whose defects are known.

`assets/check_exit_gate.py` decides whether the six defects the phase 1 review found were actually fixed. An
instrument that reports what its author hoped is worse than no instrument, so the tests below point it at run
`20260809T191423Z_full_scientific` -- the run the review was written from, whose faults are documented -- and
require it to find them. A checker that passes that run is broken however green it looks on the next one.

The tests skip rather than fail when that run tree is gone, because it is a large artifact with a retention
policy of its own; the alternative is a suite that fails for the wrong reason after a cleanup.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

P1_ROOT = Path(__file__).resolve().parent.parent
CHECKER = P1_ROOT / "assets" / "check_exit_gate.py"
REVIEWED_RUN = "20260809T191423Z_full_scientific"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_exit_gate", CHECKER)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution because the module defines a dataclass, and dataclasses resolve their
    # annotations through sys.modules at class-creation time.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def reviewed_run_verdict():
    run = P1_ROOT / "runs" / REVIEWED_RUN
    if not run.is_dir():
        pytest.skip(f"the reviewed run {REVIEWED_RUN} is no longer on disk")
    proc = subprocess.run([sys.executable, str(CHECKER), "--run-id", REVIEWED_RUN, "--json"],
                          capture_output=True, text=True, cwd=P1_ROOT)
    assert proc.returncode in (0, 1), f"the checker crashed: {proc.stderr[-2000:]}"
    return json.loads(proc.stdout)


def item(verdict, number):
    return next(entry for entry in verdict["items"] if entry["item"] == number)


def test_the_checker_covers_the_seven_items_the_review_set():
    module = load_checker()
    assert len(module.CHECKS) == 7, "the gate has seven items; a checker with a different number is checking something else"


def test_the_checker_closes_the_gate_on_the_run_the_review_faulted():
    verdict = reviewed_run_verdict()
    assert verdict["open"] is False, "the checker passes the run the review found six defects in, so it is not measuring them"


def test_it_finds_the_device_scoping_defect():
    entry = item(reviewed_run_verdict(), "2")
    assert not entry["ok"], "the reviewed run recorded no UUID-scoped visible device set and the checker must say so"
    assert any("cuda_visible_devices" in f for f in entry["failures"])


def test_it_finds_that_memory_was_never_job_scoped():
    entry = item(reviewed_run_verdict(), "3")
    assert not entry["ok"]
    assert any("job_peak_gpu_mem_gb" in f for f in entry["failures"]), \
        "the whole-device memory column is the defect; the checker must name the column it wanted"


def test_it_finds_the_unchosen_physics_device():
    entry = item(reviewed_run_verdict(), "4")
    assert not entry["ok"]
    assert any("device" in f for f in entry["failures"])


def test_it_finds_every_ungoverned_launch():
    entry = item(reviewed_run_verdict(), "5")
    assert not entry["ok"]
    joined = " ".join(entry["failures"])
    assert "tool_render_baseline" in joined, \
        "the external render path is the launch the review singled out; the checker must catch that one specifically"
    assert "137" in joined, "the capture lane's out-of-memory kill is part of what the error policy has to catch"


def test_it_finds_the_figure_count_contradiction():
    entry = item(reviewed_run_verdict(), "6")
    assert not entry["ok"]
    assert any("33" in f and "28" in f for f in entry["failures"]), \
        "the reviewed run published 33 figures against a 28-row ledger; the checker must report both numbers"


def test_the_memory_budget_is_the_allocation_the_run_recorded(tmp_path):
    """A run is judged against what it held, not against what a slice is worth on the day it is reviewed.

    The card was republished from 16 slices to 32 on 2026-08-10. A checker holding a constant would have
    silently re-scored every earlier run against half the memory it actually ran on, turning a compliant peak
    into an over-budget one on the strength of a site edit made months later.
    """
    module = load_checker()
    run = tmp_path / "runs" / "20260101T000000Z_full_scientific"
    (run / "outputs" / "reports").mkdir(parents=True)
    (run / "outputs" / "reports" / "gpu_allocation.json").write_text(json.dumps(
        {"team_shards_requested": 8, "site_slice_budget_mib": 5861}))
    budget, source = module.shard_budget_gb(run)
    assert 45.0 < budget < 46.5, f"a run that held eight of the old slices was allocated {budget} GB"
    assert "run" in source and "8" in source, source

    (run / "outputs" / "reports" / "gpu_allocation.json").write_text(json.dumps(
        {"team_shards_requested": 8, "site_slice_budget_mib": 2930}))
    budget, _ = module.shard_budget_gb(run)
    assert 22.0 < budget < 23.5, (
        f"the same eight slices under the 32-slice ladder are {budget} GB, and the checker has to say so rather "
        "than score the run against the memory that count used to buy")


def test_the_budget_falls_back_to_the_submission_script_for_a_run_that_recorded_none(tmp_path):
    """Runs from before the allocation record carried these numbers still have to be checkable."""
    module = load_checker()
    run = tmp_path / "runs" / "20260101T000000Z_full_scientific"
    (run / "outputs" / "reports").mkdir(parents=True)
    (tmp_path / "run_full.sbatch").write_text((P1_ROOT / "run_full.sbatch").read_text())
    budget, source = module.shard_budget_gb(run)
    assert budget > 0 and "site file" in source, source


def test_the_checker_names_both_cards_so_neither_is_a_wildcard():
    module = load_checker()
    assert module.MAXQ_UUID != module.ADMIN_UUID
    for uuid in (module.MAXQ_UUID, module.ADMIN_UUID):
        assert uuid.startswith("GPU-") and len(uuid) == 40, f"{uuid} is not a full device UUID"
    assert module.MAXQ_UUID in (P1_ROOT / "run_full.sbatch").read_text(), \
        "the checker and the batch script must agree on which card the run is pinned to"
