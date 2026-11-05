"""The Nsight capture window is sized by the launch it bounds, not by a number written for one profile.

The full run died at exit 137 with the report written and the probe's record absent: the target was killed at the
300 second window edge having reached the application's own extension, which the assertion itself says is a window
too short rather than a target that stopped. This run's unprofiled cache-warm launch of the same stage cost 253
seconds, so the window held eighteen percent of headroom before Nsight traced anything.

The reduced profile renders 32 frames at 16 samples into a quarter of the pixels inside a 150 second window and is
nowhere near its edge, which is why a loop conducted in test mode never met this.
"""
from __future__ import annotations

import nbsource


def nsys_cell():
    return nbsource.cell_containing("inner = f'/opt/nsys-host/target-linux-x64/nsys profile")[1]


def test_the_window_is_derived_from_the_measured_launch():
    cell = nsys_cell()
    assert 'warm_record_path = DIR_REPORTS / f"latency_{stage_list[0]}_cache_warm_launch.json"' in cell, \
        "the window is not read off the launch this run already made without the profiler"
    assert "unprofiled_s = ((_warm_ms[\"file_write_completes\"] - _warm_ms[\"container_ready\"])" in cell, \
        "the span has to run from the container to the first written frame"
    assert 'sum(float(f.get("frame_s", 0.0)) for f in warm_record["frames"])' in cell, \
        "the timed frames after the first one are most of the launch and have to be in the span"
    assert "--duration={nsys_window_s}" in cell, \
        "the profiler is still given the ratified constant rather than the derived window"


def test_the_ratified_value_is_the_floor_and_not_the_window():
    cell = nsys_cell()
    assert "nsys_window_s = int(max(float(NSYS_DURATION_S), round(unprofiled_s * NSYS_PROFILING_ALLOWANCE)))" in cell, \
        "a derived window must never come out shorter than the one already known to work"


def test_the_window_stays_inside_the_time_the_step_waits():
    cell = nsys_cell()
    assert "assert nsys_window_s < NSYS_TIMEOUT_S" in cell, \
        "a window longer than the step's own timeout means the host gives up on the profiler before the profiler gives up on the target"


def test_the_allowance_is_a_ratified_knob_that_says_it_is_an_allowance():
    allowance = nbsource.knob_default("NSYS_PROFILING_ALLOWANCE")
    assert allowance > 1, f"an allowance of {allowance} expects the profiler to cost nothing"
    _index, node = nbsource.knob_call("NSYS_PROFILING_ALLOWANCE")
    note = next(kw.value.value for kw in node.keywords if kw.arg == "source_note")
    assert "allowance rather than a measurement" in note, \
        "the note has to say this is not measured, because the run that would have measured it is the one that was killed"
    assert "253" in note and "300" in note, "the note has to carry the lower bound the killed run established"


def test_the_derivation_holds_for_the_launch_that_failed():
    """The arithmetic, against the numbers run 20260812T114102Z recorded."""
    to_first_frame_s, timed_frames_s = 114.6, 138.7
    allowance = float(nbsource.knob_default("NSYS_PROFILING_ALLOWANCE"))
    floor_s = nbsource.knob_default("NSYS_DURATION_S")
    floor = float(floor_s["full"] if isinstance(floor_s, dict) else str(floor_s).split(",")[0].split("(")[-1])
    window = max(floor, round((to_first_frame_s + timed_frames_s) * allowance))
    assert window > 300, \
        f"the derived window is {window}s, which is no more than the 300s window that killed this launch"
    assert window > (to_first_frame_s + timed_frames_s) * 1.2, \
        "the window has to clear the lower bound on profiling overhead the killed run established"


def test_the_record_names_the_window_that_actually_ran():
    cell = nsys_cell()
    assert '"window_s": nsys_window_s, "window_floor_s": NSYS_DURATION_S' in cell, \
        "the record still names the ratified constant, so a reader cannot tell what window the capture had"
    assert '"unprofiled_launch_s": round(unprofiled_s, 1)' in cell, \
        "the record should carry what the window was sized from, or the next person has to derive it again"


def test_the_failure_message_names_the_derived_window():
    cell = nsys_cell()
    assert "killed at the {nsys_window_s}s window edge, sized from a {unprofiled_s:.0f}s unprofiled launch" in cell, \
        "the message that reports a killed target still quotes the constant, which is the number that was wrong"
