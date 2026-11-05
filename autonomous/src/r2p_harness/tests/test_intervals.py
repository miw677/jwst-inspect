"""We test the paired interval arithmetic, the exact event bound and the pairing and exclusion of a real collected attempt."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from r2p_harness import cli, intervals

# the 1-worker v3 ladder attempt of Slurm job 27323: three accepted null pairs, scored by the perception step
LADDER_ATTEMPT = Path("/data/scratch2/<member>/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
# a folder holding the five attempts of one gate pilot (proof run J3), read only; the treatment is the enforced own-stream plan
GATE_PILOT = os.environ.get("R2P_TEST_GATE_PILOT", "")
J3_TREATMENT = "r2p_20261027T182819Z_3034f9fa"


def test_paired_bootstrap_is_seeded_and_brackets_the_mean():
    # the same seed gives the same interval, the interval contains the mean, and constant gaps give a point interval
    values = np.linspace(-0.2, 0.4, 25)
    first = intervals.paired_bootstrap(values, resamples=2000, level=0.95, seed=50)
    assert first == intervals.paired_bootstrap(values, resamples=2000, level=0.95, seed=50)
    estimate, low, high = first
    assert math.isclose(estimate, float(values.mean())) and low < estimate < high
    assert intervals.paired_bootstrap([0.0] * 10, resamples=1000, level=0.95, seed=50) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="at least two finite"):
        intervals.paired_bootstrap([1.0], resamples=1000, level=0.95, seed=50)
    with pytest.raises(ValueError, match="non-finite"):
        intervals.paired_bootstrap([1.0, float("nan")], resamples=1000, level=0.95, seed=50)


def test_percentile_interval_is_flagged_when_the_pair_count_fixes_an_endpoint():
    # three distinct pairs at level 0.95: each extreme pair is drawn alone with probability 3^-3 = 0.037 >= 0.025, so the interval is [min, max]
    gaps = [-0.05859375, -0.00390625, 0.0078125]
    degenerate, note = intervals.percentile_degenerate(gaps, 0.95)
    assert degenerate and "ci_low is the minimum" in note and "ci_high is the maximum" in note
    _estimate, low, high = intervals.paired_bootstrap(gaps, resamples=10000, level=0.95, seed=50)
    assert (low, high) == (min(gaps), max(gaps))
    # four distinct pairs: 4^-4 = 0.0039 < 0.025, and the interval is inside [min, max]
    four = [-0.3, 0.1, 0.5, 0.2]
    assert intervals.percentile_degenerate(four, 0.95) == (False, "")
    _estimate, low, high = intervals.paired_bootstrap(four, resamples=10000, level=0.95, seed=50)
    assert min(four) < low and high < max(four)
    # level 0.90 halves alpha/2 to 0.05, above 3^-3, so three distinct pairs give an interior interval; the any-single-pair form 3 * 3^-3 would flag it
    three = [-0.3, 0.1, 0.5]
    assert intervals.percentile_degenerate(three, 0.90) == (False, "")
    _estimate, low, high = intervals.paired_bootstrap(three, resamples=10000, level=0.90, seed=50)
    assert min(three) < low and high < max(three)
    # ties at one extreme: four of five pairs equal at the minimum are drawn alone with probability 0.8^5 = 0.33, the lone maximum with 5^-5
    tied = [0.0, 0.0, 0.0, 0.0, 1.0]
    degenerate, note = intervals.percentile_degenerate(tied, 0.95)
    assert degenerate and "ci_low" in note and "ci_high" not in note
    _estimate, low, high = intervals.paired_bootstrap(tied, resamples=10000, level=0.95, seed=50)
    assert low == 0.0 and high < 1.0


def test_binomial_upper_matches_the_closed_form_and_the_protocol_example():
    # zero events: 1 - alpha^(1/n); 0 of 100 at 0.95 is about 3 percent (AL 478); more events raise the bound
    assert math.isclose(intervals.binomial_upper(0, 3, 0.95), 1 - 0.05 ** (1 / 3), rel_tol=1e-12)
    assert math.isclose(intervals.binomial_upper(0, 100, 0.95), 1 - 0.05 ** 0.01, rel_tol=1e-12) and 0.029 < intervals.binomial_upper(0, 100, 0.95) < 0.030
    assert intervals.binomial_upper(1, 100, 0.95) > intervals.binomial_upper(0, 100, 0.95) and intervals.binomial_upper(5, 5, 0.95) == 1.0
    with pytest.raises(ValueError):
        intervals.binomial_upper(4, 3, 0.95)


def test_settings_refuse_a_resample_count_below_the_floor(monkeypatch):
    # AL 477 sets at least 1,000 resamples
    monkeypatch.setenv("R2P_BOOTSTRAP_N", "500")
    with pytest.raises(ValueError, match="below the floor"):
        intervals.settings()


def test_a_real_attempt_pairs_its_arms_and_excludes_an_unaccepted_pair(tmp_path, monkeypatch):
    # the three null pairs of job 27323 give zero gaps on every continuous metric; marking one arm unaccepted moves its pair to the exclusion ledger
    if not (LADDER_ATTEMPT / "exports" / intervals.EPISODES_FILE).is_file():
        pytest.skip(f"ladder attempt {LADDER_ATTEMPT} is absent")
    attempt = tmp_path / "attempt"
    shutil.copytree(LADDER_ATTEMPT / "exports", attempt / "exports")
    shutil.copytree(LADDER_ATTEMPT / "perception", attempt / "perception")
    monkeypatch.setenv("R2P_BOOTSTRAP_N", "1000")
    folder = intervals.run(attempt)
    rows = {row["metric"]: row for row in csv.DictReader(open(folder / "intervals.csv"))}
    assert rows["final_coverage"]["n_pairs"] == "3" and float(rows["final_coverage"]["estimate"]) == 0.0
    # no arm reached the target in 2400 steps: all six are censored at their own 2400-step duration_s, so the three pairs enter with gap 0
    primary = rows["time_to_coverage_target_s"]
    assert primary["family"] == "primary" and primary["n_pairs"] == "3" and float(primary["estimate"]) == 0.0
    assert (primary["censored_a"], primary["censored_b"]) == ("3", "3") and "never reached the coverage target" in primary["note"]
    episodes = list(csv.DictReader(open(attempt / "exports" / intervals.EPISODES_FILE, newline="")))
    durations = {float(row["duration_s"]) for row in episodes if row["mode"] in intervals.PAIRED_MODES}
    assert len(durations) == 1 and float(primary["arm_a_mean"]) == pytest.approx(durations.pop(), rel=1e-12) == float(primary["arm_b_mean"])
    # three equal gaps: both ends are the one pair value by construction, and an ungated attempt has no gate rows
    assert rows["final_coverage"]["percentile_degenerate"] == "true" and "ci_low is the minimum pair value" in rows["final_coverage"]["note"]
    sidecar = json.loads((folder / "intervals.json").read_text())
    assert not any(row["family"] == "gate" for row in rows.values()) and sidecar["gate_ledgers"] == {} and sidecar["gate_settings"] == {} and "plan.json" not in sidecar["inputs"]
    assert rows["keepout_violation_count"]["events_a"] == "0" and math.isclose(float(rows["keepout_violation_count"]["rate_upper_a"]), 1 - 0.05 ** (1 / 3))
    assert 0.0 < float(rows["pixel_agreement_mean"]["ci_low"]) <= float(rows["pixel_agreement_mean"]["estimate"]) <= float(rows["pixel_agreement_mean"]["ci_high"]) < 1.0
    manifest = attempt / "exports" / intervals.MANIFEST_FILE
    table = list(csv.DictReader(open(manifest, newline="")))
    victim = table[0]["pair_id"]
    for row in table:
        if row["pair_id"] == victim:
            row["accepted"] = "false"
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    folder = intervals.run(attempt)
    excluded = list(csv.DictReader(open(folder / "exclusions.csv")))
    assert [row["pair_id"] for row in excluded] == [victim]
    assert next(row for row in csv.DictReader(open(folder / "intervals.csv")) if row["metric"] == "final_coverage")["n_pairs"] == "2"


TIME = "time_to_coverage_target_s"
# the columns written before the censored counts were appended (992b6f6); a consumer reading by position keeps them
COLUMNS_BEFORE_CENSORING = ("source", "metric", "family", "unit", "n_pairs", "arm_a_mean", "arm_b_mean", "estimate", "ci_low", "ci_high",
                            "level", "resamples", "seed", "method", "events_a", "events_b", "rate_upper_a", "rate_upper_b", "note", "percentile_degenerate")


WHOLE = {"inspection_target": "whole", "inspection_mode": "total_nbv", "inspection_task_semantics": ""}


def _write_attempt(root: Path, arms: dict, max_steps: int = 8000, target: dict | None = None, manifest_max_steps: dict | None = None) -> Path:
    # one closed-loop pair per key of ARMS {pair_id: {arm: (time, steps, duration_s, termination_reason)}}, every arm accepted with all max_steps saved as verify_arm requires,
    # NaN written as the base writes it; TARGET {(pair_id, arm): columns} overrides the whole-target columns, MANIFEST_MAX_STEPS {pair_id: cell} a pair_manifest max_steps cell
    exports = root / "exports"
    exports.mkdir(parents=True)
    target, manifest_max_steps = target or {}, manifest_max_steps or {}
    with open(exports / intervals.MANIFEST_FILE, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "arm", "mode", "accepted", "episodes", "max_steps", "status_state", "saved_rows"])
        writer.writeheader()
        writer.writerows({"pair_id": pair, "arm": arm, "mode": "closed_loop", "accepted": "true", "episodes": 1, "max_steps": manifest_max_steps.get(pair, max_steps),
                          "status_state": "completed", "saved_rows": max_steps} for pair in arms for arm in arms[pair])
    with open(exports / intervals.EPISODES_FILE, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "arm", "mode", "episode_id", "steps", "duration_s", "termination_reason", TIME, "final_coverage", "unique_coverage_fraction", *WHOLE])
        writer.writeheader()
        for pair, by_arm in arms.items():
            for arm, (time, steps, duration, reason) in by_arm.items():
                writer.writerow({"pair_id": pair, "arm": arm, "mode": "closed_loop", "episode_id": "1", "steps": steps, "duration_s": duration,
                                 "termination_reason": reason, TIME: time, "final_coverage": 0.9, "unique_coverage_fraction": 0.9, **WHOLE, **target.get((pair, arm), {})})
    return root


def _run(root: Path, monkeypatch) -> tuple[dict, dict]:
    for name in ("R2P_BOOTSTRAP_N", "R2P_BOOTSTRAP_LEVEL", "R2P_BOOTSTRAP_SEED"):
        monkeypatch.delenv(name, raising=False)
    folder = intervals.run(root)
    rows = {row["metric"]: row for row in csv.DictReader(open(folder / "intervals.csv", newline=""))}
    return rows, json.loads((folder / "intervals.json").read_text())


def test_a_censored_arm_enters_at_its_planned_mission_end(tmp_path, monkeypatch, capsys):
    # p2's path_traced arm and p3's rasterized arm flew all 8000 steps to the timeout without the target, as every accepted arm does: both are censored at 800 s and their pairs enter
    root = _write_attempt(tmp_path, {
        "p1": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
        "p2": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": ("nan", 8000, 800.0, "timeout")},
        "p3": {"rasterized": ("nan", 8000, 800.0, "timeout"), "path_traced": (650.0, 8000, 800.0, "timeout")},
        "p4": {"rasterized": (700.0, 8000, 800.0, "timeout"), "path_traced": (690.0, 8000, 800.0, "timeout")}})
    rows, sidecar = _run(root, monkeypatch)
    row = rows[TIME]
    assert row["family"] == "primary" and row["n_pairs"] == "4" and (row["censored_a"], row["censored_b"]) == ("1", "1")
    assert float(row["arm_a_mean"]) == (600.0 + 600.0 + 800.0 + 700.0) / 4 and float(row["arm_b_mean"]) == (620.0 + 800.0 + 650.0 + 690.0) / 4
    assert math.isclose(float(row["estimate"]), (20.0 + 200.0 - 150.0 - 10.0) / 4)
    assert float(row["ci_low"]) <= float(row["estimate"]) <= float(row["ci_high"])
    assert row["note"].startswith("1 rasterized and 1 path_traced arms of 4 pairs never reached the coverage target and are censored at the planned mission end (800 s)") and "no fixed direction" in row["note"]
    entry = sidecar["censoring"][TIME]
    assert sidecar["primary"] == TIME and (entry["censored_a"], entry["censored_b"], entry["n_pairs"]) == (1, 1, 4)
    assert [(arm["pair_id"], arm["arm"], arm["planned_end_s"], arm["termination_reason"], arm["censored"], arm["censor_refused"], arm["pair_in_interval"]) for arm in entry["missing_arms"]] == [
        ("p2", "path_traced", 800.0, "timeout", True, None, True), ("p3", "rasterized", 800.0, "timeout", True, None, True)]
    assert (row["ended_early_a"], row["ended_early_b"]) == ("0", "0") and entry["ended_early"] == [] and "ended by the base" not in row["note"]
    printed = capsys.readouterr().out
    assert f"primary={TIME} " in printed and "censored_a=1 censored_b=1 ended_early_a=0 ended_early_b=0 folder=" in printed
    assert f"intervals censored metric={TIME} censored_a=1 censored_b=1 n_pairs=4 missing_arms=2 left_out=0 refused=0 ended_early_a=0 ended_early_b=0" in printed
    # censoring touches the time only: final_coverage has no censored or early-ended counts
    assert rows["final_coverage"]["censored_a"] == rows["final_coverage"]["censored_b"] == rows["final_coverage"]["ended_early_a"] == ""


def test_an_arm_the_base_ended_early_leaves_its_pair_out_and_is_reported_beside_the_primary(tmp_path, monkeypatch, capsys):
    # p3's rasterized arm hit the keep-out zone at step 4000: the base ended its episode, verify_arm rejected it (saved rows 4000 of 8000) and collect exported its partner only,
    # so the pair is left out, never censored, and the primary row, the exclusion ledger and the sidecar name the arm with the termination reason of its receipt
    root = _write_attempt(tmp_path, {
        "p1": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
        "p2": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": ("nan", 8000, 800.0, "timeout")},
        "p3": {"path_traced": (650.0, 8000, 800.0, "timeout")},
        "p4": {"rasterized": (700.0, 8000, 800.0, "timeout"), "path_traced": (690.0, 8000, 800.0, "timeout")}})
    arm_roots = {(pair, arm): tmp_path / "pairs" / pair / arm for pair in ("p1", "p2", "p3", "p4") for arm in (intervals.ARM_A, intervals.ARM_B)}
    receipt_root = arm_roots[("p3", intervals.ARM_A)]
    receipt_root.mkdir(parents=True)
    receipt = {"accepted": False, "reasons": ["saved_rows detected 4000 expected 8000 (episodes 1 x max_steps 8000)"],
               "conditions": {"episode_termination": [{"episode_id": "1", "episode_status": "completed", "termination_reason": "keepout_violation"}]}}
    (receipt_root / "arm_receipt.json").write_text(json.dumps(receipt))
    plan = {"pairs": [{"pair_id": pair, "arms": [{"arm": arm, "arm_root": arm_roots[(pair, arm)].as_posix()} for arm in (intervals.ARM_A, intervals.ARM_B)]} for pair in ("p1", "p2", "p3", "p4")]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    # this plan names the arm roots only, which the plan schema refuses, so the gate reader is told what it finds for an ungated plan
    monkeypatch.setattr(intervals, "gate_mission_values", lambda root: None)
    manifest = tmp_path / "exports" / intervals.MANIFEST_FILE
    with open(manifest, "a", newline="") as fh:
        csv.writer(fh).writerow(["p3", intervals.ARM_A, "closed_loop", "false", 1, 8000, "completed", 4000])
    rows, sidecar = _run(tmp_path, monkeypatch)
    row = rows[TIME]
    assert row["n_pairs"] == "3" and (row["censored_a"], row["censored_b"]) == ("0", "1") and (row["ended_early_a"], row["ended_early_b"]) == ("1", "0")
    assert "1 rasterized and 0 path_traced arms were ended by the base before the planned mission end (termination_reason keepout_violation)" in row["note"]
    assert "their 1 pairs are left out (exclusions.csv), not censored" in row["note"] and "from below" in row["note"]
    excluded = list(csv.DictReader(open(tmp_path / "intervals" / "exclusions.csv", newline="")))
    assert [item["pair_id"] for item in excluded] == ["p3"]
    assert excluded[0]["reason"].endswith("rasterized ended early by the base: saved_rows 4000 of 8000, termination_reason keepout_violation")
    entry = sidecar["censoring"][TIME]
    assert (entry["ended_early_a"], entry["ended_early_b"]) == (1, 0) and [(arm["pair_id"], arm["arm"], arm["saved_rows"], arm["expected_rows"], arm["termination_reasons"]) for arm in entry["ended_early"]] == [
        ("p3", intervals.ARM_A, 4000, 8000, ["keepout_violation"])]
    assert entry["ended_early"][0]["receipt_sha256"] == hashlib.sha256((receipt_root / "arm_receipt.json").read_bytes()).hexdigest()
    assert sidecar["inputs"]["plan.json"] == hashlib.sha256((tmp_path / "plan.json").read_bytes()).hexdigest()
    assert "ended_early_a=1 ended_early_b=0" in capsys.readouterr().out
    # an unaccepted arm that was cut before its end (preemption: state running, termination running) is left out but not reported as ended early
    with open(manifest, newline="") as fh:
        table = list(csv.DictReader(fh))
    for item in table:
        if item["pair_id"] == "p3" and item["arm"] == intervals.ARM_A:
            item.update({"status_state": "running", "saved_rows": 3000})
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    receipt["conditions"]["episode_termination"][0].update({"episode_status": "running", "termination_reason": "running"})
    (receipt_root / "arm_receipt.json").write_text(json.dumps(receipt))
    rows, sidecar = _run(tmp_path, monkeypatch)
    assert rows[TIME]["n_pairs"] == "3" and (rows[TIME]["ended_early_a"], rows[TIME]["ended_early_b"]) == ("0", "0") and sidecar["censoring"][TIME]["ended_early"] == []
    assert [item["reason"] for item in csv.DictReader(open(tmp_path / "intervals" / "exclusions.csv", newline=""))] == [
        "arms accepted {'path_traced': True, 'rasterized': False}; rasterized unaccepted, not ended early by the base, because its flight did not complete (status_state running): "
        "status_state running, saved_rows 3000 of 8000, termination_reason running"]
    assert [(arm["pair_id"], arm["arm"], arm["cause"]) for arm in sidecar["censoring"][TIME]["unaccepted_other"]] == [("p3", intervals.ARM_A, "its flight did not complete (status_state running)")]


def _plan_receipts(root: Path, pairs_ids, receipts: dict, attempt_root: Path | None = None) -> dict:
    # a plan naming every arm root under ATTEMPT_ROOT (default ROOT) with its run_id, and one arm_receipt.json per RECEIPTS {(pair_id, arm): receipt}; returns the arm roots under ROOT
    origin = attempt_root or root
    plan = {"pairs": [{"pair_id": pair, "arms": [{"arm": arm, "run_id": f"{pair}_{arm}", "arm_root": (origin / "pairs" / pair / arm).as_posix()} for arm in (intervals.ARM_A, intervals.ARM_B)]} for pair in pairs_ids]}
    if attempt_root is not None:
        plan["attempt_root"] = attempt_root.as_posix()
    (root / "plan.json").write_text(json.dumps(plan))
    for (pair, arm), receipt in receipts.items():
        (root / "pairs" / pair / arm).mkdir(parents=True, exist_ok=True)
        (root / "pairs" / pair / arm / "arm_receipt.json").write_text(json.dumps(receipt))
    return {(pair, arm): root / "pairs" / pair / arm for pair in pairs_ids for arm in (intervals.ARM_A, intervals.ARM_B)}


def _receipt(reason, state="completed", saved=None):
    # an arm receipt as verify_arm writes it: one episode's termination and the counts it read
    return {"accepted": False, "reasons": ["rejected in this test"], "counts": {"status_state": state, "saved_rows": saved},
            "conditions": {"episode_termination": [{"episode_id": "1", "episode_status": "completed" if state == "completed" else state, "termination_reason": reason}]}}


def _manifest_rows(root: Path, rows) -> None:
    # append unaccepted pair_manifest rows (pair_id, arm, status_state, saved_rows) of one-episode 8000-step closed-loop arms
    with open(root / "exports" / intervals.MANIFEST_FILE, "a", newline="") as fh:
        csv.writer(fh).writerows([pair, arm, "closed_loop", "false", 1, 8000, state, saved] for pair, arm, state, saved in rows)


def test_only_a_short_completed_flight_with_a_base_termination_is_ended_early(tmp_path, monkeypatch):
    # an operator-guarded arm that flew past its planned end (689 of 600 saved rows under recovery_failed in the real guard attempt), a base runtime crash (failed, error)
    # and a stop the recorder wrote (manual_stop) are unaccepted for other reasons: their pairs are left out, but none is counted or noted as ended early by the base
    root = _write_attempt(tmp_path, {
        "p1": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
        "p2": {"path_traced": (640.0, 8000, 800.0, "timeout")},
        "p3": {"path_traced": (650.0, 8000, 800.0, "timeout")},
        "p4": {"rasterized": (700.0, 8000, 800.0, "timeout")},
        "p5": {"rasterized": (710.0, 8000, 800.0, "timeout"), "path_traced": (705.0, 8000, 800.0, "timeout")}})
    _plan_receipts(tmp_path, ("p1", "p2", "p3", "p4", "p5"), {
        ("p2", intervals.ARM_A): _receipt("recovery_failed", saved=8689),
        ("p3", intervals.ARM_A): _receipt("manual_stop", saved=5000),
        ("p4", intervals.ARM_B): _receipt("error", state="failed", saved=3123)})
    monkeypatch.setattr(intervals, "gate_mission_values", lambda root: None)
    _manifest_rows(tmp_path, [("p2", intervals.ARM_A, "completed", 8689), ("p3", intervals.ARM_A, "completed", 5000), ("p4", intervals.ARM_B, "failed", 3123)])
    rows, sidecar = _run(tmp_path, monkeypatch)
    row = rows[TIME]
    assert row["n_pairs"] == "2" and (row["ended_early_a"], row["ended_early_b"]) == ("0", "0") and "ended by the base" not in row["note"]
    entry = sidecar["censoring"][TIME]
    assert entry["ended_early"] == [] and (entry["ended_early_a"], entry["ended_early_b"]) == (0, 0)
    assert [(arm["pair_id"], arm["arm"], arm["cause"], arm["flight"]) for arm in entry["unaccepted_other"]] == [
        ("p2", intervals.ARM_A, "it saved no fewer rows than its planned end", "live"),
        ("p3", intervals.ARM_A, "no termination_reason of a base termination", "live"),
        ("p4", intervals.ARM_B, "its flight did not complete (status_state failed)", "live")]
    reasons = {item["pair_id"]: item["reason"] for item in csv.DictReader(open(tmp_path / "intervals" / "exclusions.csv", newline=""))}
    assert reasons["p2"].endswith("rasterized unaccepted, not ended early by the base, because it saved no fewer rows than its planned end: status_state completed, saved_rows 8689 of 8000, termination_reason recovery_failed")
    assert reasons["p4"].endswith("path_traced unaccepted, not ended early by the base, because its flight did not complete (status_state failed): status_state failed, saved_rows 3123 of 8000, termination_reason error")
    assert all("ended early by the base:" not in reason for reason in reasons.values())
    # a short completed flight with a base termination is ended early; without its receipt's termination it is not claimed
    assert intervals.ended_early_cause("completed", 4000.0, 8000.0, ["propellant_reserve"]) == "" and intervals.ended_early_cause("completed", 4000.0, 8000.0, None).startswith("no arm receipt")
    assert set(intervals.BASE_END_REASONS) == {"keepout_violation", "outside_max_range", "collision", "invalid_state", "recovery_failed", "propellant_reserve"}


def test_an_early_end_that_leaves_no_pair_is_still_reported_beside_the_primary(tmp_path, monkeypatch, capsys):
    # the one pair loses its rasterized arm to a keep-out end: no pair is left, yet every metric the table carries gets its row, and the primary row counts and notes the early end
    root = _write_attempt(tmp_path, {"p1": {"path_traced": (650.0, 8000, 800.0, "timeout")}})
    _plan_receipts(tmp_path, ("p1",), {("p1", intervals.ARM_A): _receipt("keepout_violation", saved=4000)})
    monkeypatch.setattr(intervals, "gate_mission_values", lambda root: None)
    _manifest_rows(tmp_path, [("p1", intervals.ARM_A, "completed", 4000)])
    rows, sidecar = _run(root, monkeypatch)
    row = rows[TIME]
    assert row["n_pairs"] == "0" and row["estimate"] == "" and (row["ended_early_a"], row["ended_early_b"]) == ("1", "0") and (row["censored_a"], row["censored_b"]) == ("0", "0")
    assert "1 rasterized and 0 path_traced arms were ended by the base before the planned mission end (termination_reason keepout_violation)" in row["note"]
    assert "no pair with both arms accepted in a paired mode" in row["note"] and "column absent" not in row["note"]
    assert rows["final_coverage"]["note"].startswith("no pair with both arms accepted") and rows["mirror_coverage_fraction"]["note"] == "column absent from episode_records"
    entry = sidecar["censoring"][TIME]
    assert (entry["n_pairs"], entry["ended_early_a"], entry["ended_early_b"]) == (0, 1, 0) and len(entry["ended_early"]) == 1
    assert "ended_early_a=1 ended_early_b=0 folder=" in capsys.readouterr().out


def test_early_ends_are_read_from_the_analysed_copy_and_from_an_earlier_flight(tmp_path, monkeypatch, capsys):
    # a copied attempt reads its own receipts, re-rooted from the plan's attempt_root, never the original's; when the last re-flight was cut (an abandoned receipt with no
    # termination), the newest retired flight that recorded one is judged, with its own state and rows; an arm root outside the attempt is never read
    original = tmp_path / "original"
    _write_attempt(original, {
        "p1": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
        "p2": {"path_traced": (640.0, 8000, 800.0, "timeout")},
        "p3": {"rasterized": (700.0, 8000, 800.0, "timeout"), "path_traced": (690.0, 8000, 800.0, "timeout")}})
    _plan_receipts(original, ("p1", "p2", "p3"), {("p2", intervals.ARM_A): _receipt("collision", saved=2500)}, attempt_root=original)
    _manifest_rows(original, [("p2", intervals.ARM_A, "completed", 2500)])
    copy = tmp_path / "records_copy"
    shutil.copytree(original, copy)
    shutil.rmtree(original)
    monkeypatch.setattr(intervals, "gate_mission_values", lambda root: None)
    rows, sidecar = _run(copy, monkeypatch)
    arm = sidecar["censoring"][TIME]["ended_early"][0]
    assert (arm["pair_id"], arm["flight"], arm["receipt"], arm["termination_reasons"]) == ("p2", "live", "pairs/p2/rasterized/arm_receipt.json", ["collision"])
    assert arm["receipt_sha256"] == hashlib.sha256((copy / "pairs" / "p2" / "rasterized" / "arm_receipt.json").read_bytes()).hexdigest()
    # cli run retired that flight, flew the arm again and the re-flight was cut: its receipt is abandoned and pair_manifest shows the cut flight
    retired = copy / "retired_arms"
    for batch, reason in (("20261028T010000Z_job11", "outside_max_range"), ("20261028T020000Z_job12", "collision")):
        (retired / batch / "p2_rasterized").mkdir(parents=True)
        (retired / batch / "p2_rasterized" / "arm_receipt.json").write_text(json.dumps(_receipt(reason, saved=2500)))
    (copy / "pairs" / "p2" / "rasterized" / "arm_receipt.json").write_text(json.dumps({"accepted": False, "reasons": ["harness supervision raised"], "counts": None, "conditions": None}))
    manifest = copy / "exports" / intervals.MANIFEST_FILE
    table = list(csv.DictReader(open(manifest, newline="")))
    for item in table:
        if (item["pair_id"], item["arm"]) == ("p2", intervals.ARM_A):
            item.update({"status_state": "running", "saved_rows": 1200})
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    rows, sidecar = _run(copy, monkeypatch)
    arm = sidecar["censoring"][TIME]["ended_early"][0]
    assert (arm["flight"], arm["receipt"], arm["status_state"], arm["saved_rows"], arm["termination_reasons"]) == ("retired", "retired_arms/20261028T020000Z_job12/p2_rasterized/arm_receipt.json", "completed", 2500, ["collision"])
    assert rows[TIME]["ended_early_a"] == "1"
    excluded = next(item["reason"] for item in csv.DictReader(open(copy / "intervals" / "exclusions.csv", newline="")) if item["pair_id"] == "p2")
    assert excluded.endswith("rasterized ended early by the base: saved_rows 2500 of 8000, termination_reason collision (earlier flight retired_arms/20261028T020000Z_job12/p2_rasterized/arm_receipt.json; the last flight recorded no termination)")
    # a plan whose arm roots lie outside both the attempt and its attempt_root is not read: the arm is unaccepted with no termination read
    _plan_receipts(copy, ("p1", "p2", "p3"), {}, attempt_root=tmp_path / "elsewhere")
    plan = json.loads((copy / "plan.json").read_text())
    for pair in plan["pairs"]:
        for item in pair["arms"]:
            item["arm_root"] = (tmp_path / "foreign" / pair["pair_id"] / item["arm"]).as_posix()
    (copy / "plan.json").write_text(json.dumps(plan))
    capsys.readouterr()
    rows, sidecar = _run(copy, monkeypatch)
    assert sidecar["censoring"][TIME]["ended_early"] == [] and sidecar["censoring"][TIME]["unaccepted_other"][0]["cause"] == "no arm receipt records its episode termination"
    assert "intervals early ends notice: p2/rasterized arm_root " in capsys.readouterr().out


def test_a_missing_time_the_base_never_sets_is_not_censored(tmp_path, monkeypatch):
    # metrics.py sets no time for a regional target, nor under segment_total_nbv without fresh-region semantics: such arms stay missing and their pairs are left out with the reason;
    # under segment_total_nbv with fresh_region_visit_v1 the time is defined and a missing one is censored
    segment = {"inspection_mode": "segment_total_nbv", "inspection_task_semantics": ""}
    fresh = {"inspection_mode": "segment_total_nbv", "inspection_task_semantics": "fresh_region_visit_v1"}
    root = _write_attempt(tmp_path, {
        "p1": {"rasterized": ("nan", 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
        "p2": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": ("nan", 8000, 800.0, "timeout")},
        "p3": {"rasterized": ("nan", 8000, 800.0, "timeout"), "path_traced": (650.0, 8000, 800.0, "timeout")},
        "p4": {"rasterized": (700.0, 8000, 800.0, "timeout"), "path_traced": (690.0, 8000, 800.0, "timeout")},
        "p5": {"rasterized": (710.0, 8000, 800.0, "timeout"), "path_traced": (705.0, 8000, 800.0, "timeout")}},
        target={("p1", "rasterized"): {"inspection_target": "mirror"}, ("p2", "path_traced"): segment, ("p3", "rasterized"): fresh})
    rows, sidecar = _run(root, monkeypatch)
    row = rows[TIME]
    assert row["n_pairs"] == "3" and (row["censored_a"], row["censored_b"]) == ("1", "0")
    assert "1 rasterized and 1 path_traced arms with a missing time are not censored, because the base never sets the time for them" in row["note"]
    assert "inspection_target 'mirror' is not 'whole'" in row["note"] and "inspection_mode 'segment_total_nbv' without inspection_task_semantics 'fresh_region_visit_v1'" in row["note"]
    missing = {(arm["pair_id"], arm["arm"]): arm for arm in sidecar["censoring"][TIME]["missing_arms"]}
    assert not missing[("p1", "rasterized")]["censored"] and missing[("p1", "rasterized")]["censor_refused"].startswith("inspection_target 'mirror'")
    assert not missing[("p2", "path_traced")]["censored"] and not missing[("p2", "path_traced")]["pair_in_interval"]
    assert missing[("p3", "rasterized")]["censored"] and missing[("p3", "rasterized")]["censor_refused"] is None and missing[("p3", "rasterized")]["pair_in_interval"]
    # a target column the episode table does not carry leaves the time undefined
    assert intervals.time_refusal({"inspection_mode": "total_nbv"}).startswith("inspection_target absent") and intervals.time_refusal(WHOLE) == ""


def test_a_censored_row_without_an_interval_claims_no_bound(tmp_path, monkeypatch):
    # one pair with a censored arm: the row has no estimate, so its note names the censoring but no bound or direction, and the sidecar puts the pair in no interval
    root = _write_attempt(tmp_path, {"p1": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": ("nan", 8000, 800.0, "timeout")}})
    rows, sidecar = _run(root, monkeypatch)
    row = rows[TIME]
    assert row["n_pairs"] == "1" and row["estimate"] == "" and (row["censored_a"], row["censored_b"]) == ("0", "1")
    assert row["note"].startswith("0 rasterized and 1 path_traced arms of 1 pairs never reached the coverage target and are censored at the planned mission end (800 s); 0 of 1 pairs non-finite")
    assert "bound" not in row["note"] and "from below" not in row["note"]
    assert [arm["pair_in_interval"] for arm in sidecar["censoring"][TIME]["missing_arms"]] == [False]


def test_censoring_in_one_arm_only_bounds_the_estimate_in_one_direction(tmp_path, monkeypatch):
    # censored path_traced arms read at most their true time, so the gap is a lower bound; censored rasterized arms make it an upper bound
    for censored_arm, word in (("path_traced", "from below"), ("rasterized", "from above")):
        arms = {f"p{i}": {"rasterized": (600.0 + i, 8000, 800.0, "timeout"), "path_traced": (610.0 + i, 8000, 800.0, "timeout")} for i in range(3)}
        arms["p0"][censored_arm] = ("nan", 8000, 800.0, "timeout")
        rows, _sidecar = _run(_write_attempt(tmp_path / censored_arm, arms), monkeypatch)
        assert word in rows[TIME]["note"] and rows[TIME]["n_pairs"] == "3"


def test_both_arms_censored_give_a_zero_difference(tmp_path, monkeypatch):
    # neither arm reached the target in any pair: every arm is censored at the same 2400-step end, every gap is exactly 0, and so are the estimate and interval
    duration = 240.0000035762787
    root = _write_attempt(tmp_path, {f"p{i}": {arm: ("nan", 2400, duration, "timeout") for arm in ("rasterized", "path_traced")} for i in range(5)}, max_steps=2400)
    rows, sidecar = _run(root, monkeypatch)
    row = rows[TIME]
    assert (float(row["estimate"]), float(row["ci_low"]), float(row["ci_high"])) == (0.0, 0.0, 0.0) and float(row["arm_a_mean"]) == float(row["arm_b_mean"]) == pytest.approx(duration, rel=1e-12)
    assert row["n_pairs"] == "5" and (row["censored_a"], row["censored_b"]) == ("5", "5") and row["percentile_degenerate"] == "true"
    assert len(sidecar["censoring"][TIME]["missing_arms"]) == 10 and all(arm["censored"] for arm in sidecar["censoring"][TIME]["missing_arms"])


def test_without_censoring_the_time_row_is_the_uncensored_paired_row(tmp_path, monkeypatch):
    # every arm reached the target: the row equals what the paired bootstrap gives with no censoring, and the counts read 0
    times = {"p1": (600.0, 640.0), "p2": (610.0, 605.0), "p3": (700.0, 720.0), "p4": (650.0, 660.0), "p5": (590.0, 600.0)}
    root = _write_attempt(tmp_path, {pair: {"rasterized": (a, 8000, 800.0, "timeout"), "path_traced": (b, 8000, 800.0, "timeout")} for pair, (a, b) in times.items()})
    rows, sidecar = _run(root, monkeypatch)
    conf = intervals.settings()
    a = np.array([times[pair][0] for pair in sorted(times)])
    b = np.array([times[pair][1] for pair in sorted(times)])
    expected = intervals._paired_row({}, a, b, conf, len(times))
    row = rows[TIME]
    assert (row["censored_a"], row["censored_b"]) == ("0", "0") and row["note"] == expected["note"] and row["n_pairs"] == str(expected["n_pairs"])
    for name in ("arm_a_mean", "arm_b_mean", "estimate", "ci_low", "ci_high"):
        assert float(row[name]) == expected[name], name
    assert sidecar["censoring"][TIME]["missing_arms"] == []


def test_a_missing_time_without_a_readable_planned_end_is_left_out(tmp_path, monkeypatch):
    # a defensive path the harness does not produce: an export whose pair_manifest max_steps cell is empty gives p1 no planned end, so its pair is left out and named, never given a guessed end
    root = _write_attempt(tmp_path, {
        "p1": {"rasterized": ("nan", 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
        "p2": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": (640.0, 8000, 800.0, "timeout")},
        "p3": {"rasterized": (610.0, 8000, 800.0, "timeout"), "path_traced": (630.0, 8000, 800.0, "timeout")}}, manifest_max_steps={"p1": ""})
    rows, sidecar = _run(root, monkeypatch)
    row = rows[TIME]
    assert row["n_pairs"] == "2" and (row["censored_a"], row["censored_b"]) == ("0", "0") and row["note"].startswith("1 pairs non-finite and left out")
    assert sidecar["censoring"][TIME]["missing_arms"] == [{"pair_id": "p1", "episode_id": "1", "arm": "rasterized", "censored": False, "planned_end_s": None,
                                                         "steps": "8000", "duration_s": "800.0", "termination_reason": "timeout", "censor_refused": None, "pair_in_interval": False}]
    # the end is the arm's own duration_s for an arm that flew all max_steps, and unknown without a positive step count
    assert math.isnan(intervals.planned_end(8000, 0.0, 0)) and intervals.planned_end(8000, 800.0, 8000) == 800.0
    assert intervals.planned_end(8000, 46.70000069588423, 467) == pytest.approx(800.000011920929, rel=1e-15)


def test_the_primary_outcome_is_the_censored_coverage_time():
    # D-jwei-038 as amended: the time to the coverage target is primary and censored, unique coverage the first secondary, final coverage a secondary, and the metric set is unchanged
    assert intervals.PRIMARY == (TIME,) and intervals.CENSORED == (TIME,)
    assert intervals.SECONDARY[0] == "unique_coverage_fraction" and "final_coverage" in intervals.SECONDARY and TIME not in intervals.SECONDARY
    assert set(intervals.PRIMARY + intervals.SECONDARY) == {"final_coverage", "unique_coverage_fraction", "mirror_coverage_fraction", "sunshield_coverage_fraction", TIME,
                                                           "standoff_mae_m", "standoff_max_error_m", "p95_pointing_error_deg", "camera_aligned_fraction", "max_speed_mps",
                                                           "max_angular_speed_radps", "path_length_m", "translation_effort_ns", "attitude_effort_nms", "min_range_m"}


def test_the_censored_counts_are_appended_after_every_earlier_column(tmp_path, monkeypatch):
    # new columns go at the end, as percentile_degenerate did, so every earlier column keeps its position; the written header is the column tuple
    assert intervals.INTERVAL_COLUMNS[:len(COLUMNS_BEFORE_CENSORING)] == COLUMNS_BEFORE_CENSORING
    assert intervals.INTERVAL_COLUMNS[len(COLUMNS_BEFORE_CENSORING):] == ("censored_a", "censored_b", "ended_early_a", "ended_early_b")
    root = _write_attempt(tmp_path, {f"p{i}": {"rasterized": (600.0 + i, 8000, 800.0, "timeout"), "path_traced": (610.0, 8000, 800.0, "timeout")} for i in range(2)})
    _run(root, monkeypatch)
    with open(root / "intervals" / "intervals.csv", newline="") as fh:
        assert tuple(next(csv.reader(fh))) == intervals.INTERVAL_COLUMNS


def test_cli_registers_the_intervals_command():
    # the subcommand is wired to cmd_intervals
    assert cli.build_parser().parse_args(["intervals", "--attempt", "/x"]).attempt == "/x"


def _gate_treatment() -> Path:
    if not GATE_PILOT:
        pytest.skip("R2P_TEST_GATE_PILOT is unset: no folder of five pilot attempts (proof run J3) is named")
    for plan_path in sorted(Path(GATE_PILOT).glob("*/plan.json")):
        gate = json.loads(plan_path.read_text(encoding="utf-8")).get("gate")
        if isinstance(gate, dict) and gate.get("enforce") and gate.get("streams_knob") == "own":
            return plan_path.parent
    pytest.skip(f"no enforced own-stream attempt under {GATE_PILOT}")


def test_gate_rows_of_a_gated_attempt_read_its_ledgers_only(monkeypatch):
    # read only: the values and rows are computed from the treatment's ledgers and exports, and nothing is written there
    root = _gate_treatment()
    monkeypatch.delenv("R2P_GATE_INSPECT_PHASE", raising=False)
    conf = intervals.settings()
    missions, _exclusions = intervals.mission_rows(root)
    values, digests, gate_settings = intervals.gate_mission_values(root)
    rows, ledgers, row_settings = intervals.gate_rows(root, missions, conf)
    assert gate_settings == row_settings == {"R2P_GATE_INSPECT_PHASE": "inspect"}
    assert [row["metric"] for row in rows] == list(intervals.GATE_METRICS) and all(row["family"] == "gate" and row["source"] == "gate_ledgers" for row in rows)
    assert ledgers == digests and len(digests) == 2 * 2 * len({key[0] for key in missions})
    if root.name == J3_TREATMENT:
        # J5 review findings_spotcheck.out: path_traced minus rasterized per pair 1cf8, 6695, ef28
        gaps = {metric: [values[(pair_id, 1, intervals.ARM_B)][metric] - values[(pair_id, 1, intervals.ARM_A)][metric] for pair_id in sorted({key[0] for key in missions})] for metric in intervals.GATE_METRICS}
        assert gaps["override_steps"] == [357.0, -11.0, 49.0] and gaps["inspect_dwell_fraction"] == pytest.approx([0.2, 0.0, 0.0], abs=1e-12)
        by_metric = {row["metric"]: row for row in rows}
        assert math.isclose(by_metric["override_steps"]["estimate"], 395.0 / 3) and (by_metric["override_steps"]["ci_low"], by_metric["override_steps"]["ci_high"]) == (-11.0, 357.0)
        assert all(row["percentile_degenerate"] for row in rows) and all(row["n_pairs"] == 3 for row in rows)


def _guard_writes(monkeypatch, allowed: Path) -> None:
    # any export write outside ALLOWED fails the test, so the pilot attempts are only read
    target = intervals.export._target

    def guarded(path):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(allowed.resolve()):
            raise AssertionError(f"a write outside {allowed}: {resolved}")
        return target(path)

    monkeypatch.setattr(intervals.export, "_target", guarded)


def test_a_gated_attempt_writes_gate_rows_and_their_inputs(tmp_path, monkeypatch, capsys):
    # read only: the output folder is redirected under tmp_path and every other export write refused
    root = _gate_treatment()
    _guard_writes(monkeypatch, tmp_path)
    for name in ("R2P_GATE_INSPECT_PHASE", "R2P_BOOTSTRAP_N", "R2P_BOOTSTRAP_LEVEL", "R2P_BOOTSTRAP_SEED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(intervals, "INTERVALS_DIR", str(tmp_path / "intervals"))
    folder = intervals.run(root)
    assert folder == tmp_path / "intervals"
    rows = {row["metric"]: row for row in csv.DictReader(open(folder / "intervals.csv"))}
    sidecar = json.loads((folder / "intervals.json").read_text())
    assert {metric for metric, row in rows.items() if row["family"] == "gate"} == set(intervals.GATE_METRICS)
    assert sidecar["gate_settings"] == {"R2P_GATE_INSPECT_PHASE": "inspect"} and len(sidecar["gate_ledgers"]) == 4 * int(rows["override_steps"]["n_pairs"])
    assert sidecar["inputs"]["plan.json"] == hashlib.sha256((root / "plan.json").read_bytes()).hexdigest() and "exports/step_records.csv" in sidecar["inputs"]
    printed = capsys.readouterr().out
    assert all(f"intervals note metric={metric} " in printed for metric, row in rows.items() if row["percentile_degenerate"] == "true")
    if root.name == J3_TREATMENT:
        assert (float(rows["override_steps"]["ci_low"]), float(rows["override_steps"]["ci_high"])) == (-11.0, 357.0) and rows["override_steps"]["percentile_degenerate"] == "true"


def test_an_unreadable_gate_ledger_leaves_its_pairs_out(monkeypatch):
    # one arm whose ledgers cannot be read gives that pair no gate values, so its gate rows count one pair fewer and name it
    root = _gate_treatment()
    from r2p_harness import firewall
    real = firewall.arm_record
    victim = {}

    def arm_record(inputs, pair, arm, own_found):
        record = real(inputs, pair, arm, own_found)
        victim.setdefault("pair_id", pair["pair_id"])
        if pair["pair_id"] == victim["pair_id"] and arm["arm"] == intervals.ARM_B:
            return {**record, "policy": None, "problems": ["unreadable in this test"]}
        return record

    monkeypatch.setattr(firewall, "arm_record", arm_record)
    for name in ("R2P_GATE_INSPECT_PHASE", "R2P_BOOTSTRAP_N", "R2P_BOOTSTRAP_LEVEL", "R2P_BOOTSTRAP_SEED"):
        monkeypatch.delenv(name, raising=False)
    missions, _exclusions = intervals.mission_rows(root)
    values, digests, _settings = intervals.gate_mission_values(root)
    assert not any(key[0] == victim["pair_id"] and key[2] == intervals.ARM_B for key in values)
    rows, _ledgers, _row_settings = intervals.gate_rows(root, missions, intervals.settings())
    pairs_total = len({key[0] for key in missions})
    for row in rows:
        assert row["n_pairs"] == pairs_total - 1 and row["note"].startswith("1 pairs non-finite and left out"), row


def _stop_column(root: Path, cells: dict) -> None:
    # write the pair_manifest stop_on_coverage_target column, {pair_id: cell}, as cli collect writes it for a plan of version 1.5
    path = root / "exports" / intervals.MANIFEST_FILE
    with open(path, newline="") as fh:
        table = list(csv.DictReader(fh))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*table[0], intervals.STOP_COLUMN])
        writer.writeheader()
        writer.writerows({**row, intervals.STOP_COLUMN: cells[row["pair_id"]]} for row in table)


def test_a_stop_on_attempt_where_no_arm_stopped_claims_no_exposure_difference(tmp_path, monkeypatch):
    # every arm of these pairs flew to its timeout, the expected case at G01's 8000 steps (D-jwei-108): under a stop-on plan the primary and every estimate are unchanged, every secondary and safety row
    # says that no mission stopped and makes no exposure claim, and the sidecar settings record the stop
    arms = {"p1": {"rasterized": (600.0, 8000, 800.0, "timeout"), "path_traced": (620.0, 8000, 800.0, "timeout")},
            "p2": {"rasterized": (640.0, 8000, 800.0, "timeout"), "path_traced": (650.0, 8000, 800.0, "timeout")}}
    plain_rows, plain_sidecar = _run(_write_attempt(tmp_path / "plain", arms), monkeypatch)
    assert plain_sidecar["settings"][intervals.STOP_COLUMN] is None and all(intervals.STOP_NOTE not in (row["note"] or "") for row in plain_rows.values())
    off = _write_attempt(tmp_path / "off", arms)
    _stop_column(off, {"p1": "false", "p2": "false"})
    off_rows, off_sidecar = _run(off, monkeypatch)
    assert off_sidecar["settings"][intervals.STOP_COLUMN] is False and off_rows == plain_rows
    on = _write_attempt(tmp_path / "on", arms)
    _stop_column(on, {"p1": "true", "p2": "true"})
    rows, sidecar = _run(on, monkeypatch)
    assert sidecar["settings"][intervals.STOP_COLUMN] is True
    assert rows[TIME] == plain_rows[TIME]
    none_stopped = "under stop_on_coverage_target 0 rasterized and 0 path_traced of 2 paired missions stopped at the coverage target (mission_success), so every arm flew the planned end as without the stop"
    noted = [metric for metric, row in rows.items() if none_stopped in (row["note"] or "")]
    expected = [metric for metric, row in rows.items() if row["family"] in ("secondary", "safety") and row["note"] != "column absent from episode_records"]
    assert noted == expected and "final_coverage" in noted and "keepout_violation_count" not in noted
    assert all(intervals.STOP_NOTE not in (row["note"] or "") for row in rows.values())
    assert rows["final_coverage"]["note"].endswith(none_stopped) and {key: value for key, value in rows["final_coverage"].items() if key != "note"} == {key: value for key, value in plain_rows["final_coverage"].items() if key != "note"}
    mixed = _write_attempt(tmp_path / "mixed", arms)
    _stop_column(mixed, {"p1": "true", "p2": "false"})
    with pytest.raises(ValueError, match=r"pair_manifest stop_on_coverage_target cells detected \['false', 'true'\]"):
        intervals.stop_setting(mixed)


def test_stop_notes_name_the_stopped_missions_per_arm_and_the_effect_only_when_some_stopped():
    # the counting rule on literal episode_records rows: only mission_success counts, per arm; the stop off gives no note, none stopped gives no effect, and the gate metrics carry their own effect
    missions = {("p1", "1"): {intervals.ARM_A: {"termination_reason": "mission_success"}, intervals.ARM_B: {"termination_reason": "timeout"}},
                ("p2", "1"): {intervals.ARM_A: {"termination_reason": "mission_success"}, intervals.ARM_B: {"termination_reason": "mission_success"}},
                ("p3", "1"): {intervals.ARM_A: {"termination_reason": "timeout"}, intervals.ARM_B: {"termination_reason": "timeout"}}}
    assert intervals.stop_counts(missions, None) is None and intervals.stop_counts(missions, False) is None
    stopped = intervals.stop_counts(missions, True)
    assert stopped == {intervals.ARM_A: 2, intervals.ARM_B: 1, "missions": 3}
    head = "under stop_on_coverage_target 2 rasterized and 1 path_traced of 3 paired missions stopped at the coverage target (mission_success)"
    assert intervals.stop_note(stopped, intervals.STOP_NOTE) == f"{head}: {intervals.STOP_NOTE}" and intervals.stop_note(None, intervals.STOP_NOTE) == ""
    assert intervals._stop_noted({"note": "earlier"}, stopped, intervals.STOP_GATE_NOTES["override_steps"])["note"] == f"earlier; {head}: {intervals.STOP_GATE_NOTES['override_steps']}"
    assert intervals._stop_noted({"note": None}, None, intervals.STOP_NOTE) == {"note": None}
    assert set(intervals.STOP_GATE_NOTES) == set(intervals.GATE_METRICS)


def test_a_mission_success_row_without_a_time_is_never_censored_and_its_cause_is_named():
    # a mission_success end is reached only by crossing the target, so a missing time there is an inconsistent record, refused rather than censored; a finite time needs no refusal,
    # and an unaccepted arm that ended at its target is never named as ended early by the base: its cause says the plan did not pin the stop on, or that the end broke the stop rule, or that
    # the end is one verify_arm accepts so another reason rejected it; BASE_END_REASONS is unchanged
    stopped = {**WHOLE, "termination_reason": "mission_success", TIME: "594.0000088512897"}
    assert intervals.time_refusal(stopped) == ""
    assert intervals.time_refusal({**stopped, TIME: "nan"}).startswith("termination_reason 'mission_success' with no time: the base stops there only once the target is reached")
    assert intervals.time_refusal({**WHOLE, "termination_reason": "timeout", TIME: "nan"}) == ""
    cause = intervals.ended_early_cause("completed", 5940.0, 8000.0, ["mission_success"], True, ["frame pairs detected 59 expected 60"])
    assert cause == "its episode ended at the coverage target (mission_success), an end verify_arm accepts under stop_on_coverage_target, so it was unaccepted for another reason its receipt names"
    for stop in (False, None):
        assert intervals.ended_early_cause("completed", 5940.0, 8000.0, ["mission_success"], stop, []) == (
            f"its episode ended at the coverage target (mission_success) although the plan does not pin stop_on_coverage_target on (stop_on_coverage_target {stop}), an end verify_arm refuses")
    broken = "stop_on_coverage_target: episode 1 ended mission_success at steps 5940 with time_to_coverage_target_s '600.0' and duration_s '594.0', expected a finite time no later than the duration"
    assert intervals.ended_early_cause("completed", 5940.0, 8000.0, ["mission_success"], True, ["saved_rows detected 5940 expected 8000", broken]) == (
        f"its mission_success end broke the stop rule verify_arm holds under stop_on_coverage_target ({broken})")
    assert intervals.ended_early_cause("completed", 5000.0, 8000.0, ["mission_success", "collision"], True, []) == ""
    assert "mission_success" not in intervals.BASE_END_REASONS


def test_a_real_stop_on_attempt_enters_every_stopped_arm_at_its_own_time(stop_attempt, tmp_path, monkeypatch):
    # design item 3: on a copy of the collected stop-on attempt's exports, every mission arm that ended mission_success enters the primary at its own finite time, equal to its duration when the
    # stop came at the crossing step, is never censored, and the sidecar records the stop; the secondary and safety rows carry the stop note
    attempt = tmp_path / "attempt"
    shutil.copytree(stop_attempt / "exports", attempt / "exports")
    monkeypatch.setattr(intervals, "gate_mission_values", lambda root: None)
    rows, sidecar = _run(attempt, monkeypatch)
    assert sidecar["settings"][intervals.STOP_COLUMN] is True
    episodes = [row for row in csv.DictReader(open(attempt / "exports" / intervals.EPISODES_FILE, newline="")) if row["mode"] in intervals.PAIRED_MODES]
    stopped = [row for row in episodes if row["termination_reason"] == "mission_success"]
    assert stopped and all(math.isfinite(float(row[TIME])) and float(row[TIME]) <= float(row["duration_s"]) for row in stopped)
    missing = {(arm["pair_id"], arm["arm"]) for arm in sidecar["censoring"][TIME]["missing_arms"]}
    assert not missing & {(row["pair_id"], row["arm"]) for row in stopped}
    counts = {arm: sum(1 for row in stopped if row["arm"] == arm) for arm in (intervals.ARM_A, intervals.ARM_B)}
    assert rows["final_coverage"]["note"].endswith(f"under stop_on_coverage_target {counts[intervals.ARM_A]} rasterized and {counts[intervals.ARM_B]} path_traced of {sidecar['paired_missions']} paired missions "
                                                   f"stopped at the coverage target (mission_success): {intervals.STOP_NOTE}")
    assert intervals.STOP_NOTE not in rows[TIME]["note"]


def test_gate_rows_under_a_stop_note_their_metrics_and_keep_their_values(monkeypatch):
    # read only: the J3 treatment's gate rows built as under a stop-on plan carry each metric's own stop effect after their notes, while every estimate and interval stays the J3 value
    root = _gate_treatment()
    monkeypatch.delenv("R2P_GATE_INSPECT_PHASE", raising=False)
    conf = intervals.settings()
    missions, _exclusions = intervals.mission_rows(root)
    plain, _ledgers, _settings = intervals.gate_rows(root, missions, conf)
    for stopped in (intervals.stop_counts(missions, True), {intervals.ARM_A: 1, intervals.ARM_B: 0, "missions": len(missions)}):
        rows, _ledgers, _settings = intervals.gate_rows(root, missions, conf, stopped)
        for before, after in zip(plain, rows):
            note = intervals.stop_note(stopped, intervals.STOP_GATE_NOTES[after["metric"]])
            assert after == {**before, "note": "; ".join(part for part in (before.get("note"), note) if part)}
            assert (intervals.STOP_GATE_NOTES[after["metric"]] in after["note"]) == bool(stopped[intervals.ARM_A] or stopped[intervals.ARM_B])
