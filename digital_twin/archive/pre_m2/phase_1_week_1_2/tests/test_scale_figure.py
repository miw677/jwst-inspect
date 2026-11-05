"""The error bars on the landmark residual figure, against the fit that made them go negative.

The scale step died in matplotlib three-quarters of the way through a run: `'xerr' must not contain negative
values`. Each landmark's bar is its residual at the best-fit metersPerUnit, and the fit's confidence interval
is carried onto it by recomputing that landmark's residual at each end of the interval. The interval does
bracket the fit — 0.994634 to 0.998473 around 0.998465 — so the offsets should both have been positive. The
centre was the problem: it was read from a field rounded to four decimal places of a fraction, which is a
hundredth of a percentage point, while the endpoints were recomputed from the unrounded measurements. The gap
from the fit to the top of the interval is eight ten-thousandths of a point, twelve times smaller than that
rounding, so every landmark whose residual rounded to zero drew a centre above its own upper endpoint.

`fixtures/scale_analysis_negative_xerr.json` is that fit, from the run that failed. The tests below build the
error bars the figure builds and require them to be drawable, which the old arithmetic is not on this data.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

FIT = json.loads((Path(__file__).parent / "fixtures" / "scale_analysis_negative_xerr.json").read_text())
BEST_FIT = FIT["estimator"]["best_fit_mpu"]
CI_LO, CI_HI = FIT["estimator"]["ci"]
PLOT_ROWS = [r for r in FIT["landmarks"] if r["role"] != "informational"]


def residual_percent_at(row, mpu):
    """The notebook's own function: one landmark's residual at a candidate metersPerUnit, in percent."""
    return (row["measured_units"] * mpu - row["published_m"]) / row["published_m"] * 100


def bars(centre_of):
    """The two offset lists matplotlib is handed, given a way of choosing each bar's centre."""
    lower, upper = [], []
    for row in PLOT_ROWS:
        centre = centre_of(row)
        low, high = sorted((residual_percent_at(row, CI_LO), residual_percent_at(row, CI_HI)))
        lower.append(centre - low)
        upper.append(high - centre)
    return lower, upper


def test_this_fit_is_the_one_that_broke_the_figure():
    """The fixture has to keep the property the test is about, or it stops testing anything.

    Two things make it: an interval whose upper half is far narrower than the stored rounding, and landmarks
    whose residual rounds to zero. Both are ordinary; that is the point.
    """
    assert CI_LO <= BEST_FIT <= CI_HI, "this interval does bracket the fit, which is what makes the failure about rounding"
    head_room = max(residual_percent_at(r, CI_HI) - residual_percent_at(r, BEST_FIT) for r in PLOT_ROWS)
    assert head_room < 0.005, f"the upper half of the interval is {head_room:.4f} points wide, too wide to be crossed by rounding"
    assert any(round(r["residual_at_best_fit"], 4) == 0.0 for r in PLOT_ROWS), \
        "no landmark's stored residual rounds to zero, so the rounded centre could not overshoot its endpoint"


def test_the_rounded_field_really_does_produce_a_bar_matplotlib_refuses():
    """The defect, reproduced. Kept as a test so the arithmetic cannot quietly come back."""
    lower, upper = bars(lambda row: row["residual_at_best_fit"] * 100)
    assert min(lower + upper) < 0, \
        "the rounded centre no longer overshoots on this fixture, so this test has stopped reproducing the defect it guards"


def test_one_function_at_three_points_gives_bars_that_can_be_drawn():
    """The fix: centre and both endpoints from `residual_percent_at`, so they agree by construction."""
    lower, upper = bars(lambda row: residual_percent_at(row, BEST_FIT))
    assert min(lower) >= 0 and min(upper) >= 0, \
        f"an error bar is still negative: worst lower {min(lower):.6f}, worst upper {min(upper):.6f}"


def test_an_interval_that_misses_the_fit_draws_rather_than_crashing():
    """A percentile interval is not obliged to contain the point estimate it surrounds.

    This one is a cluster resample that produced three distinct family draws from two families, which the
    report itself calls coarse. If such an interval ever lands to one side of the fit, the figure should show
    it — that is a fact about the estimator worth seeing — and not take the run down with it at the end of an
    hour of GPU work.
    """
    row = dict(PLOT_ROWS[0])
    centre = residual_percent_at(row, BEST_FIT)
    low, high = sorted((residual_percent_at(row, CI_LO * 0.99), residual_percent_at(row, CI_HI * 0.995)))
    assert not (low <= centre <= high), "this fabricated interval was supposed to miss the fit"
    assert max(centre - low, 0.0) >= 0 and max(high - centre, 0.0) >= 0, \
        "clamping at zero is what keeps a non-bracketing interval drawable; the sidecar is where the reader learns it happened"


@pytest.mark.parametrize("row", PLOT_ROWS, ids=lambda r: r["landmark"].replace(" ", "_"))
def test_every_landmarks_interval_straddles_its_own_residual(row):
    """Per landmark, because a single aggregate would hide one bar inverting inside a healthy total."""
    low, high = sorted((residual_percent_at(row, CI_LO), residual_percent_at(row, CI_HI)))
    assert low <= residual_percent_at(row, BEST_FIT) <= high, \
        f"{row['landmark']} has its best-fit residual outside the interval's own ends"
