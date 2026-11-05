"""The span of the ephemeris tables the run actually loads, and the epoch it asks them about.

Every use of a Horizons table in this notebook is a nearest-row lookup, and a nearest-row lookup always
answers. That is the whole hazard: a table that does not reach the epoch returns an end row and looks exactly
like a table that does. The fast run's row cap turned five years of state vectors into sixteen months of them
and the lighting direction came back from the wrong quadrant of Earth's orbit with no complaint from anything
except a cross-check one cell later. The numbers below are recorded from the frozen corpus, so these tests fail
if the tables are re-exported over a shorter horizon or if a cap comes back.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nbsource

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "ephemeris_prefix_epoch.json").read_text())


def table(body, which):
    """The recorded span of one table rebuilt at its tabulated cadence, which is what a lookup sees."""
    span = FIXTURE["tables"][body][which]
    step = FIXTURE["cadence_hours"] / 24.0
    jd = np.arange(span["first_jd"], span["last_jd"] + step / 2.0, step)
    assert abs(len(jd) - span["rows"]) <= 1, "the recorded endpoints and cadence do not reproduce the recorded row count"
    return pd.DataFrame({"datetime_jd": jd})


@pytest.fixture
def offset():
    """The notebook's own measure of how far an epoch sits from the nearest tabulated row."""
    return nbsource.load_function("epoch_offset_hours")


def test_the_prefix_the_row_cap_kept_is_a_shorter_mission_rather_than_a_coarser_one():
    """2000 of 7301 rows is not a thinner sampling of the mission, it is the first sixteen months of it."""
    for body, rec in FIXTURE["tables"].items():
        assert rec["prefix"]["first"] == rec["whole"]["first"], f"the {body} prefix should start where the file does"
        assert rec["prefix"]["last"] != rec["whole"]["last"], f"the {body} prefix should stop early, or there was no cap to speak of"
        assert rec["prefix"]["offset_hours"] > 20_000, (
            f"the {body} prefix ends {rec['prefix']['offset_hours']:.0f}h from the hero epoch; the defect was that this "
            "distance is years, and a fixture that no longer shows it cannot pin the defect")
        assert rec["whole"]["offset_hours"] <= FIXTURE["cadence_hours"], (
            f"the whole {body} table does not reach the hero epoch either, so the corpus itself no longer covers "
            f"{FIXTURE['hero_epoch']} and the notebook's coverage bar is about to fail for a different reason")


def test_the_direction_the_prefix_gives_is_the_one_the_run_reported():
    """1.13 in the largest component, between two unit vectors: a different part of the orbit, not noise."""
    sun = FIXTURE["tables"]["sun"]
    for which in ("whole", "prefix"):
        norm = float(np.linalg.norm(sun[which]["direction_to_body"]))
        assert abs(norm - 1.0) < 1e-9, f"the {which} direction is not a unit vector, so the disagreement is a normalisation artefact"
    assert sun["disagreement"] == pytest.approx(1.13, abs=0.005), (
        f"the recorded disagreement is {sun['disagreement']:.4f} against the 1.13e+00 the failing run printed")
    # Both readers were correct about the row they read. Only the span they read differed.
    assert sun["whole"]["nearest_row"] != sun["prefix"]["nearest_row"]


def test_the_notebooks_measure_passes_the_whole_table_and_calls_out_the_prefix(offset):
    """The bar has to separate these two tables, since telling them apart is the only thing it is for."""
    for body in FIXTURE["tables"]:
        whole = offset(table(body, "whole"), FIXTURE["hero_epoch_jd"])
        prefix = offset(table(body, "prefix"), FIXTURE["hero_epoch_jd"])
        assert whole <= FIXTURE["cadence_hours"], f"the whole {body} table is rejected at {whole:.1f}h"
        assert prefix > FIXTURE["cadence_hours"], f"the {body} prefix passes at {prefix:.1f}h, which is the run that failed"
        assert prefix == pytest.approx(FIXTURE["tables"][body]["prefix"]["offset_hours"], abs=FIXTURE["cadence_hours"]), (
            "the measure disagrees with the offset recorded from the real file")


def test_the_measure_reads_the_nearest_row_rather_than_an_end_of_the_table(offset):
    """An epoch inside the span is near some row wherever it sits, and row order is not the question."""
    span = table("sun", "whole")
    middle = float(span["datetime_jd"].iloc[len(span) // 2])
    assert offset(span, middle) == pytest.approx(0.0, abs=1e-6)
    assert offset(span.iloc[::-1].reset_index(drop=True), middle) == pytest.approx(0.0, abs=1e-6), (
        "the measure depends on row order, so it is reading an end of the table rather than the nearest row")
    # Half a step off a tabulated row is half a step of offset, whichever side it falls.
    assert offset(span, middle + FIXTURE["cadence_hours"] / 48.0) == pytest.approx(FIXTURE["cadence_hours"] / 2.0, abs=1e-3)


def test_the_coverage_bar_runs_before_anything_is_derived_from_the_tables():
    """A bar after the derivation reports on numbers that have already been used."""
    index, source = nbsource.cell_containing("epoch_offset_hours")
    bar = source.index("assert _off_h <= EPH_STEP_HOURS")
    for derived in ("sun_vec = ", "cross = dmerge(", "epoch_idx = int("):
        assert bar < source.index(derived), f"cell {index} derives {derived.strip()} before it checks the tables reach the epoch"


def test_no_read_of_the_ephemeris_caps_its_rows():
    """The cap bought 8ms and cost three years, and the honest thinnings all need the row it drops."""
    with pytest.raises(AssertionError):
        nbsource.knob_call("EPH_ROWS_LIMIT")
    capped = []
    for index, source in nbsource.code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dread_csv"):
                continue
            if any(kw.arg in ("nrows", "skiprows") for kw in node.keywords):
                capped.append(f"cell {index}: {ast.unparse(node)[:90]}")
    assert not capped, ("a dispatcher read takes a row bound; on a time series that selects a time span rather than a "
                        "sample of one: " + "; ".join(capped))
