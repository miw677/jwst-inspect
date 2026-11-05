"""A replayed child's timeline, and the canvas bar that keeps a plotting error a plotting error.

One failure produced both of these. The dry gate replayed the latency probe, the host stamped the step's start
at the moment of the replay while the milestones inside the record were the donor's from two hours earlier, and
the waterfall built from the pair had every segment negative. Matplotlib then grew the saved canvas to
45,303,997 pixels wide trying to fit a total label written thousands of seconds off the axis, and failed inside
Agg with a message about image size.
"""
from __future__ import annotations

import datetime as dt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import nbsource

# The record the dry gate replayed, and the moment it replayed it.
DONOR_LAUNCH = {"label": "latency_scene_check_model_a_cold_launch", "started_utc": "2026-08-09T00:11:04+00:00", "wall_s": 214.8}
REPLAYED_AT = dt.datetime.fromisoformat("2026-08-09T02:00:12+00:00").timestamp()


def child_clock(t_submit, dry, record):
    """The notebook's helper, lifted so the arithmetic is checked rather than the source text."""
    if not dry:
        return t_submit, 0.0
    return dt.datetime.fromisoformat(record["started_utc"]).timestamp(), float(record.get("wall_s") or 0.0)


def test_the_host_clock_and_the_donors_milestones_are_two_clocks():
    """The defect as a number: stamping the start at the replay puts it 1.8 hours after the child's own start."""
    donor_start = dt.datetime.fromisoformat(DONOR_LAUNCH["started_utc"]).timestamp()
    assert REPLAYED_AT - donor_start > 6000, "the replay and the donor launch are not far enough apart to show the defect"
    # A waterfall segment measured from the wrong start is negative by that whole gap.
    assert donor_start - REPLAYED_AT < 0


def test_a_replayed_child_is_timed_by_the_record_it_was_replayed_from():
    started, wall = child_clock(REPLAYED_AT, True, DONOR_LAUNCH)
    assert started == dt.datetime.fromisoformat(DONOR_LAUNCH["started_utc"]).timestamp()
    assert wall == pytest.approx(DONOR_LAUNCH["wall_s"])
    # And the milestones of that record now sit after their own step start rather than hours before it.
    assert started + wall > started


def test_a_real_child_is_still_timed_by_the_host():
    """The replay path must not change what a measurement is; outside a dry run the bracket is the measurement."""
    _, cell = nbsource.cell_containing("def child_clock(t_submit):")
    body = cell[cell.index("def child_clock(t_submit):"):]
    body = body[:body.index("def run_streamed")]
    assert "if not DRY_RUN:\n        return t_submit, time.time() - t_submit" in body, \
        "a real child no longer reports the host's own measurement of it"
    assert body.index("if not DRY_RUN") < body.index("dry_replay"), \
        "the real path is not the first thing the helper decides, so a bug in the replay path can reach a real run"


def test_the_probe_and_the_tool_launch_both_go_through_it():
    for marker in ('t_submit, probe_wall_s = child_clock(t_submit)', 'child_clock(t0)[1]'):
        _, cell = nbsource.cell_containing(marker)
        assert marker in cell
    for index, source in nbsource.code_cells():
        assert '"wall_s": time.time() - t_submit' not in source, \
            f"cell {index} still times a child by bracketing it, which a replay makes zero"


def test_a_waterfall_that_runs_backwards_is_named_and_not_drawn():
    _, cell = nbsource.cell_containing("_backwards = [w for w in waterfall_rows")
    assert cell.index("_backwards = [w for w in waterfall_rows") < cell.index("ax_w.set_xlim"), \
        "the check runs after the axis it exists to protect has already been scaled"
    assert "are not the same clock" in cell, "the message does not say what a negative segment means"
    assert "_wall_max > 0" in cell, "a launch set that reports no elapsed time still scales the axis"


def test_a_figure_cannot_answer_bad_data_with_a_bigger_canvas():
    """The bar, exercised on a figure carrying exactly the defect: a label placed far outside its axes."""
    _, cell = nbsource.cell_containing("def save_fig(fig, name")
    assert "get_tightbbox" in cell and "FIG_TIGHT_BBOX_MAX" in cell, "no bar on how far artists may reach past the canvas"

    limit = 4.0
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(0, 1.0)
    ax.set_xlim(0, 0.003)
    ax.text(-7000.0, 0, "214s total")  # the run's own label, at the run's own position
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    overrun = max(tight.width / 8.0, tight.height / 4.0)
    assert overrun > limit, f"the reproduction does not overrun its canvas ({overrun:.1f}x), so the bar is untested"
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(0, 1.0)
    ax.set_xlim(0, 1.55)
    ax.text(1.01, 0, "214s total")
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    assert max(tight.width / 8.0, tight.height / 4.0) <= limit, \
        "a correctly drawn waterfall trips the bar, so the threshold is too tight for legends and tick labels"
    plt.close(fig)


def test_the_threshold_is_a_registered_knob():
    _, cell = nbsource.cell_containing('FIG_TIGHT_BBOX_MAX = knob(')
    declaration = cell.split("FIG_TIGHT_BBOX_MAX = knob(")[1][:1200]
    assert "source_note=" in declaration, "the threshold is a bare number rather than a documented bar"
    assert "45303997" in declaration, "the note does not carry the measurement that set the threshold"
