"""The registry of pipeline steps, checked against the notebook that has to agree with it.

A step that reports itself finished under a name PIPELINE_STEPS does not hold stops the run, by design: the
progress bar cannot make room for a step it does not know about, and a step missing from the list is a step
missing from every count of the pipeline. The design is right and the list was wrong, so the bar fired on a
step that had been producing its figure for weeks, forty-six steps and twenty-five minutes of GPU time in.

The list is derivable from the notebook, so it is derived here rather than reviewed by eye.
"""
from __future__ import annotations

import ast
import re

import nbsource

# The two that were missing, and the run that found the first of them the expensive way.
JOB_2648 = {"stopped_at": "exposure_evidence", "step_number": 47, "of": 63, "gpu_minutes": 25,
            "also_missing": "document_lint", "would_have_stopped_at": 66}


def registry():
    _index, cell = nbsource.cell_containing("PIPELINE_STEPS = [")
    body = cell[cell.index("PIPELINE_STEPS = ") + len("PIPELINE_STEPS = "):]
    return ast.literal_eval(body[:body.index("]") + 1])


def reported_steps():
    """Every name passed to step_done, in the order the notebook's cells reach them."""
    seen, order = set(), []
    for _index, source in nbsource.code_cells():
        for match in re.finditer(r'step_done\(\s*"([a-z0-9_]+)"', source):
            name = match.group(1)
            if name not in seen:
                seen.add(name)
                order.append(name)
    return order


def test_every_step_that_reports_itself_is_registered():
    missing = [name for name in reported_steps() if name not in registry()]
    assert not missing, (
        "step_done is called with " + ", ".join(missing) + ", which PIPELINE_STEPS does not list. The run stops "
        "at the first of them on the assertion inside step_done, however far in that is: this is how job "
        f"{JOB_2648['stopped_at']} was reached at step {JOB_2648['step_number']}")


def test_the_registry_lists_nothing_that_never_runs():
    """A name in the list and nowhere else inflates the bar's total and is never reached."""
    orphans = [name for name in registry() if name not in reported_steps()]
    assert not orphans, "PIPELINE_STEPS holds " + ", ".join(orphans) + ", which no cell ever reports"


def test_the_registry_is_in_the_order_the_steps_run():
    """Checked against the run log, not only against itself: cell order is the order the log records.

    Nothing dispatches on this order, which is why four pairs of it could be stale without any run noticing. It
    is the reader's map of the pipeline and the order the acceptance tables are read in, so it is kept true.
    """
    assert registry() == reported_steps(), (
        "PIPELINE_STEPS is in a different order from the cells that report the steps. First disagreement: "
        + next((f"the list has {a} where the notebook reaches {b}" for a, b in zip(registry(), reported_steps()) if a != b),
               "the two have different lengths"))


def test_the_bars_total_is_the_number_of_steps_that_will_update_it():
    _index, cell = nbsource.cell_containing("PIPELINE_STEPS = [")
    assert "tqdm(total=len(PIPELINE_STEPS)" in cell, \
        "the progress bar's total is written out rather than taken from the registry, so the two can disagree"
    assert len(registry()) == len(reported_steps()) == 65, \
        f"the pipeline is {len(reported_steps())} steps and the registry holds {len(registry())}"


def test_the_failure_says_what_to_do_about_it():
    _index, cell = nbsource.cell_containing("unknown pipeline step")
    assert "which tests/test_pipeline_registry.py rederives" in cell, \
        "the assertion names no way of finding this before a run does"
