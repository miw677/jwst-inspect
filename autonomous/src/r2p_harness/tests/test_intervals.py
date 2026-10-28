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
LADDER_ATTEMPT = Path("/data/scratch/jwei/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")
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
