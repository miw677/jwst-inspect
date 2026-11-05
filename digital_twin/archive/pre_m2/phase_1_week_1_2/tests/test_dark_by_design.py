"""One experiment in this notebook is allowed to render nothing, and only that one.

The attribution factorial crosses the shipped lighting rig against the notebook's own. The shipped rig is the
subject of the darkness finding, so eight of its sixteen cells are meant to come out dark. The priming loop
used first light as its signal that a render product is awake and asserted on it, so the measurement arrived as
a crash inside the child: eight real-time frames, brightest 0.0, on
factorial_shipped_rig__identity_recorded_colour_absent.
"""
from __future__ import annotations

import nbsource

# The cell that stopped the run, from job 2650.
THE_CELL_THAT_STOPPED_THE_RUN = "factorial_shipped_rig__identity_recorded_colour_absent"
FRAMES_IT_TRIED = 8
BRIGHTEST_PER_FRAME = [0.0] * 8


def capture_script():
    return nbsource.cell_containing("def prime_for_path_tracing(annotator, restore, label, may_be_dark=False):")[1]


def test_only_a_job_that_declared_itself_dark_is_allowed_to_be():
    cell = capture_script()
    assert "may_be_dark=float(job.get(\"min_lit_fraction\", min_lit_fraction)) <= 0.0" in cell, \
        "the allowance is decided by something other than the job's own declaration"
    assert "or may_be_dark" in cell, "the bar is unconditional again, so the darkness experiment cannot report darkness"


def test_the_bar_is_unchanged_for_every_other_job():
    """A job with any sunlit bar at all keeps the assertion exactly as it was."""
    cell = capture_script()
    failure = cell[cell.index("carried no light after"):cell.index("path-tracer defect priming exists for")]
    assert "lighting or asset-loading failure" in failure, "the failure no longer says what a dark frame means"
    assert "restore()" in cell


def test_a_dark_job_is_still_primed_and_says_how():
    cell = capture_script()
    assert 'for _attempt in range(int(CFG["prime_max_steps"]))' in cell, \
        "the loop no longer steps the allowance, so a dark product would never be primed at all"
    assert '"reached_first_light": lit' in cell, \
        "the record does not say whether the product was primed by first light or by count"
    assert "primed by count rather than by first light" in cell, \
        "a dark priming pass reads identically to a lit one in the transcript"


def test_the_arithmetic_of_the_declaration_matches_the_factorial_job():
    """The factorial is the only job with a zero bar, so it is the only job this reaches."""
    _index, jobs_cell = nbsource.cell_containing('"min_lit_fraction": 0.0')
    assert jobs_cell.count('"min_lit_fraction": 0.0') == 1, \
        "a second job declares itself dark, which would exempt it from the priming bar too"
    assert "factorial" in jobs_cell[max(0, jobs_cell.index('"min_lit_fraction": 0.0') - 700):jobs_cell.index('"min_lit_fraction": 0.0')], \
        "the one zero bar is not the factorial's"


def test_the_other_two_priming_loops_are_untouched():
    """The probe and the sweep render this notebook's own scenes, where a dark frame is still a failure."""
    for marker in ("def prime_for_path_tracing(annotator, product_generation):",
                   "def prime_for_path_tracing(annotator, restore, label):"):
        _index, cell = nbsource.cell_containing(marker)
        body = cell[cell.index(marker):]
        assert "or may_be_dark" not in body[:body.index("restore()") if "restore()" in body else len(body)], \
            f"the allowance leaked into {marker.split('(')[0]}, where nothing declares itself dark"
