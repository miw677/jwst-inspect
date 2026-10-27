"""We test the paired interval arithmetic, the exact event bound and the pairing and exclusion of a real collected attempt."""

from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from r2p_harness import cli, intervals

# the 1-worker v3 ladder attempt of Slurm job 27323: three accepted null pairs, scored by the perception step
LADDER_ATTEMPT = Path("/data/scratch/jwei/jwst_output/r2p_harness/_g309_v3_ladder/r2p_20261027T142010Z_f76e19c7")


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
