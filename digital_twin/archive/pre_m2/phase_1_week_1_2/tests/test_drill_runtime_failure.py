"""A container the runtime refused is not a measurement of checkpoints, and the drill has to say which failed.

Run 20260811T023420Z ended at 1h22m, sixteen steps in, reporting `drill tamper case code_hash_change relaunch
failed (exit 1)`. The drill asks whether a changed code hash invalidates every checkpoint. What actually
happened is that pyxis could not extract the container image: 913 `set_attributes` failures under
`~/.local/share/enroot/pyxis_2880.16/`, `failed to create container filesystem`, then
`spank_pyxis.so: task_init() failed`. The process never started, so nothing was learned about checkpoints, and
four hours of rendering was discarded over a busy filesystem. The same image launched cleanly by hand a minute
later.

The fixture below is the real tail of that failure, so what is under test is the text this actually has to
recognise rather than a plausible imitation of it.
"""
from __future__ import annotations

import re

import nbsource

# The last lines of capture lane 0 in run 20260811T023420Z, verbatim.
RUNTIME_REFUSAL = [
    "slurmstepd-NVIDIA-AI-Workstation: error: pyxis:     created 3 hardlinks",
    "slurmstepd-NVIDIA-AI-Workstation: error: spank: required plugin spank_pyxis.so: task_init() failed with rc=-1",
    "slurmstepd-NVIDIA-AI-Workstation: error: Failed to invoke spank plugin stack",
    "srun: error: NVIDIA-AI-Workstation: task 0: Exited with exit code 1",
]

# A drill failing at the thing it exists to test: the container ran and the checkpoint logic disagreed.
DRILL_FAILURE = [
    "capture resume_drill frame 1/5 in 2.8s (attempt 1)",
    "capture job resume_drill done in 25.8s (3 frames from checkpoints)",
    "AssertionError: sidecar reports 3 resumed frames against a changed code hash",
]


def refusal_detector():
    """The notebook's own `container_never_started`, compiled out of the cell that maintains it."""
    _index, cell = nbsource.cell_containing("drill tamper case")
    start = cell.index("    RUNTIME_REFUSALS = (")
    end = cell.index("    def drill_relaunch(", start)
    scope = {}
    exec(compile("\n".join(line[4:] for line in cell[start:end].split("\n")), "<drill>", "exec"), scope)
    return scope["container_never_started"]


def test_the_failure_that_ended_the_run_is_recognised_as_a_runtime_refusal():
    assert refusal_detector()(RUNTIME_REFUSAL), \
        "the exact output that ended run 20260811T023420Z is still read as a statement about checkpoints"


def test_a_real_drill_failure_is_not_mistaken_for_a_runtime_refusal():
    """The retry must not paper over the defect the drill exists to find, which would be worse than the flake."""
    assert not refusal_detector()(DRILL_FAILURE), \
        "a checkpoint failure would be retried and possibly passed on the second attempt, which is the one "\
        "outcome worse than the run stopping"


def test_an_empty_tail_is_not_a_runtime_refusal():
    assert not refusal_detector()([])


def test_the_retry_happens_once_and_a_second_refusal_stops_the_run():
    """Twice is a condition of the workstation, not a coincidence, and it must not be retried around forever."""
    _index, cell = nbsource.cell_containing("drill tamper case")
    body = cell[cell.index("    def drill_relaunch("):cell.index("    drill_states = sorted(")
                if "    drill_states = sorted(" in cell[cell.index("    def drill_relaunch("):] else None]
    body = cell[cell.index("    def drill_relaunch("):]
    body = body[:body.index("\n    drill_states")] if "\n    drill_states" in body else body
    assert body.count("run_capture_lane(0, [job_spec]") == 2, \
        f"the relaunch is attempted {body.count('run_capture_lane(0, [job_spec]')} time(s), not twice"
    assert "refused the launch twice" in body, "a second refusal does not stop the run with its own reason"


def test_the_retry_is_recorded_rather_than_silently_swallowed():
    """A flake nobody counts is a flake nobody fixes, and this one names site configuration that can be changed."""
    _index, cell = nbsource.cell_containing("drill tamper case")
    assert "drill_runtime_retries = []" in cell, "the retries have nowhere to be recorded"
    assert '"container_runtime_retries": drill_runtime_retries,' in cell, \
        "the drill record does not carry whether the runtime refused a launch"
    assert re.search(r"drill_runtime_retries\.append", cell), "nothing is ever appended to the record"
    assert "ENROOT_DATA_PATH" in cell, \
        "the warning does not name the site setting that would stop this, so nobody reading it can act"


def test_the_retry_is_declared_before_the_first_case_can_append_to_it():
    _index, cell = nbsource.cell_containing("drill tamper case")
    assert cell.index("drill_runtime_retries = []") < cell.index("drill_runtime_retries.append"), \
        "the list is appended to above the line that creates it, which is a NameError on the first refusal"
