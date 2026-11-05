"""What the render baseline may compare between a cold-cache launch and a warm-cache one.

The bar those launches face is that a resident renderer does not care which shader cache its process started
from, so their steady series must agree or one of them was still warming. The bar is sound and is not what these
tests are about. They are about the statistic it compares, because the first time it was reached with a working
path tracer it failed on two series that were both healthy, and the reason was that it compared medians of a
distribution that does not have one to compare.

The evidence is `fixtures/steady_frame_times_60.json`: sixty consecutive frames from one resident renderer, on
this build and this workstation, recorded by `assets/render_aov_diag.sh`. They do not scatter about a centre.
They sit on three rungs about 0.060s apart with empty space between, so the population median falls in a gap
where no frame lands and a sample median goes to whichever rung the occupancy happened to favour. More frames do
not fix that, which is what makes this worth a test rather than a larger sample: the failure is in the choice of
estimator, and a future edit that reaches for the obvious one would put it straight back.

So the premise is pinned first (the frames really are on rungs), then the consequence (a median cannot be
estimated here at any sample size the run would pay for, while the floor can), then that the notebook's bar
compares the floor and gives it enough frames to rest on.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import nbsource

FIXTURE = Path(__file__).parent / "fixtures" / "steady_frame_times_60.json"
TOLERANCE = nbsource.knob_default("RENDER_COLD_WARM_AGREE_TOL")
FLOOR_Q = nbsource.knob_default("RENDER_STEADY_FLOOR_Q")


@pytest.fixture(scope="module")
def measured():
    """The sixty measured frame times, in the order they were rendered."""
    return np.array([f["frame_s"] for f in json.loads(FIXTURE.read_text())["frames"]], dtype=float)


def relative_gap(a, b):
    """The notebook's comparison: how far apart two estimates are as a fraction of the cheaper one."""
    return abs(a - b) / max(min(a, b), 1e-9)


def failure_rate(sample, estimator, size, trials=400, seed=11):
    """How often two independent samples of one healthy series are called a disagreement by this estimator."""
    draw = np.random.default_rng(seed)
    gaps = [relative_gap(estimator(draw.choice(sample, size, replace=True)),
                         estimator(draw.choice(sample, size, replace=True))) for _ in range(trials)]
    return float(np.mean(np.asarray(gaps) > TOLERANCE))


def test_the_measured_frame_times_sit_on_rungs_rather_than_about_a_centre(measured):
    """The premise everything else here rests on, checked with the notebook's own reduction.

    Three costs, roughly 0.111s, 0.171s and 0.231s, separated by a step far larger than the jitter within any
    of them. If a future build renders this scene at one cost, this test fails and the whole argument for a
    floor should be re-read rather than patched.
    """
    rungs = nbsource.load_function("frame_time_rungs", {"np": np})(measured)
    assert len(rungs) >= 2, f"the frames landed on one cost {rungs}, so a centre would describe them and the floor argument does not apply"
    steps = np.diff([r["s"] for r in rungs])
    assert steps.min() > 0.25 * rungs[0]["s"], f"the rungs {rungs} are closer together than the within-rung jitter, so they are not rungs"
    assert sum(r["frames"] for r in rungs) == measured.size, "the reduction lost or duplicated frames"
    assert min(r["frames"] for r in rungs) >= 1 and rungs[0]["frames"] >= 5, \
        f"the bottom rung holds {rungs[0]['frames']} frame(s), too few for a floor quantile to sit inside it"


def test_no_frame_lands_near_the_median_of_the_measured_series(measured):
    """Why the median cannot be estimated: it sits where the distribution has no mass.

    A sample median is stable when the density at the median is high, because a frame either side of it pins it
    down. Here the middle of the series falls in the empty space between the bottom two rungs, so nothing pins
    it and it moves by the width of the gap depending on which way the occupancy fell.
    """
    middle = float(np.median(measured))
    near = measured[np.abs(measured - middle) <= 0.10 * middle]
    assert near.size <= 2, \
        f"{near.size} of {measured.size} frames sit within ten percent of the median {middle:.4f}s, so the median has support here and the case for the floor should be re-argued"


@pytest.mark.parametrize("size", [16, 32, 64])
def test_a_median_calls_one_healthy_series_a_disagreement_however_many_frames_it_is_given(measured, size):
    """The defect itself, on the frames that produced it.

    Resampling the measured series and comparing two draws of it is asking the bar the question it asks a
    healthy run: these two launches reached the same renderer, does the statistic say so. A median says no far
    more often than not, and buying four times the frames does not move it, which is exactly the failure the
    render baseline hit at 0.110s against 0.165s.
    """
    rate = failure_rate(measured, lambda x: float(np.median(x)), size)
    assert rate > 0.25, \
        f"a {size}-frame median disagreed with itself only {rate:.0%} of the time on this fixture; if the distribution has changed, re-derive the statistic rather than relaxing this test"


@pytest.mark.parametrize("size", [16, 32, 64])
def test_the_floor_the_notebook_compares_holds_still_on_the_same_frames(measured, size):
    """And the remedy, measured the same way: the bottom rung is a cost two samples of one series share."""
    floor = lambda x: float(np.percentile(x, FLOOR_Q * 100))  # noqa: E731 - the notebook's own expression, inline for comparison
    rate = failure_rate(measured, floor, size)
    assert rate <= 0.02, \
        f"the p{FLOOR_Q * 100:.0f} floor of {size} frames disagreed with itself {rate:.0%} of the time, above the tolerance the bar assumes it has"


def test_the_floor_separates_a_still_warming_series_from_a_resident_one(measured):
    """A bar that never fails is not a bar. A launch still compiling shaders pays for it on every frame.

    Fifteen percent is well under the gap the failing run showed and still has to be caught, or the floor would
    have bought stability by giving up the thing the comparison exists for.
    """
    draw = np.random.default_rng(5)
    floor = lambda x: float(np.percentile(x, FLOOR_Q * 100))  # noqa: E731
    caught = np.mean([relative_gap(floor(draw.choice(measured, 32, replace=True)),
                                   floor(draw.choice(measured, 32, replace=True) * 1.15)) > TOLERANCE
                      for _ in range(400)])
    assert caught > 0.95, f"a fifteen percent slower series went unnoticed {1 - caught:.0%} of the time"


def test_the_agreement_bar_decides_on_the_floor_and_reports_the_median_beside_it():
    """Static, because the decision is a few lines in a cell rather than a function a test can call."""
    _, cell = nbsource.cell_containing("agreement_rows = []")
    decision = cell.split("agreement_rows = []", 1)[1].split("cold_warm_agree", 1)[0]
    assert "RENDER_STEADY_FLOOR_Q" in decision, "the agreement no longer reads the floor quantile"
    assert '"relative_difference": round(rel, 4)' in decision and "floor[cold_kind]" in decision, \
        "the difference the bar tests is not computed from the floors"
    assert "np.median(series[" in decision, \
        "the median is no longer reported next to the floor, and a reader cannot see what the series cost on average"
    assert "frame_time_rungs(series[" in decision, \
        "the rung occupancy is not recorded, so a failure cannot say whether the cheap frame or its frequency changed"


def test_the_floor_rests_on_more_than_one_frame_at_every_ratified_sample_size():
    """A quantile below which only one frame falls is that frame's cost, and inherits whatever it did.

    The run asserts this on the frames it actually collected; this checks the ratified knobs could not fail it
    by construction, in either mode, so the failure cannot first appear in a full-tier run at three in the
    morning.
    """
    frames = nbsource.knob_default("LATENCY_PERSISTENT_FRAMES")
    call = ast.parse(frames, mode="eval").body
    assert isinstance(call, ast.Call) and call.func.id == "moded", f"expected a moded default, read {frames!r}"
    for mode, count in zip(("full_scientific", "test"), [a.value for a in call.args]):
        assert count * FLOOR_Q >= 2, \
            f"in {mode} the probe times {count} frames and the p{FLOOR_Q * 100:.0f} floor would rest on {count * FLOOR_Q:.1f} of them"
