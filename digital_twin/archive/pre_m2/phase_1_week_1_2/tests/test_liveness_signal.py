"""The run log has to carry the liveness beat, because the watchdog decides on the run log alone.

Job 2628 was cancelled at 736s of silence with the heartbeat thread alive and printing every thirty seconds.
The beat went to the cell output; the watchdog reads `runs/<id>/outputs/logs/run_*.log`. Both were behaving
exactly as written, which is why nothing had caught it: the gap was between two components, not inside either.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import nbsource

WATCH = Path(__file__).resolve().parents[1] / "assets" / "watch_run.sh"

# Job 2628, resuming 20260809T000248Z_test on eight slices of the team card.
CANCELLED_RUN = {"job": 2628, "silence_s": 736, "stall_window_s": 720, "last_step": "doctor (34/63)",
                 "waiting_on": "tool_render_baseline_scene_check_model_a_tool_launch", "heartbeat_s": 30.0}
# The same tool launch, in the four runs that recorded it.
TOOL_LAUNCHES_S = [44.02, 46.02, 46.48, 46.42]


def test_the_run_was_alive_and_the_watchdog_could_not_tell():
    """Twenty-four beats were printed during the silence the watchdog cancelled the job for."""
    beats = CANCELLED_RUN["silence_s"] / CANCELLED_RUN["heartbeat_s"]
    assert beats > 20, "the reconstruction does not have the heartbeat firing often enough to show the defect"
    assert CANCELLED_RUN["silence_s"] > CANCELLED_RUN["stall_window_s"], "the job was cancelled inside its window"


def test_the_beat_goes_through_the_logger():
    _, cell = nbsource.cell_containing("def _heartbeat(stop, label, t0):")
    body = cell[cell.index("def _heartbeat(stop, label, t0):"):cell.index("def _pre_run_cell")]
    assert 'logger.info(f".. still running:' in body, "the beat still only reaches the cell output"
    assert "if not LIVE_ECHO:" in body, "with the echo on the beat would be printed twice, or with it off not at all"
    assert body.index("logger.info") < body.index('_NARR["last_emit_t"] = time.time()'), \
        "the quiet timer is reset before the beat is emitted"


def test_the_beat_does_not_count_itself_as_traffic():
    """The echo handler counts every record, so the beat has to clear the counter after it travels through."""
    _, cell = nbsource.cell_containing("def _heartbeat(stop, label, t0):")
    body = cell[cell.index("def _heartbeat(stop, label, t0):"):cell.index("def _pre_run_cell")]
    assert body.rindex('_NARR["records_since_beat"] = 0') > body.index("logger.info"), \
        "the counter is cleared before the beat is logged, so the next beat reports the previous beat as traffic"


def test_a_logged_beat_reaches_a_file_handler(tmp_path):
    """The mechanism itself, on a logger shaped like the notebook's: the beat lands in the file."""
    log_path = tmp_path / "run_test.log"
    logger = logging.getLogger("dt_p1_liveness_test")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    before = time.time()
    logger.info(".. still running: checkpointed step render_baseline | elapsed 5m12s | phase render | 0 log record(s) since last beat")
    handler.flush()
    text = log_path.read_text()
    assert ".. still running:" in text
    # The watchdog measures the file's age, which is the only thing it can see. The comparison carries a
    # tolerance because a file's mtime and time.time() are not the same clock to the microsecond: this fired
    # once on a write 39 microseconds "before" the timestamp taken before it.
    assert log_path.stat().st_mtime >= before - 1.0
    logger.removeHandler(handler)
    handler.close()


def test_the_stall_window_leaves_room_for_many_beats():
    """A window shorter than a few beats would cancel on one slow beat rather than on a stopped run."""
    window = int(re.search(r'STALL_S="\$\{TESTLOOP_STALL_S:-(\d+)\}"', WATCH.parent.joinpath("testloop.sh").read_text()).group(1))
    beat = nbsource.knob_default("HEARTBEAT_S")
    assert window / beat >= 10, (
        f"the stall window is {window}s and the beat is {beat}s, so fewer than ten beats fit inside it and a "
        "single delayed beat reads as a stopped run")


def test_the_tool_render_is_deadlined_from_its_own_measurement():
    deadline = nbsource.knob_default("TOOL_RENDER_TIMEOUT_S")
    slowest = max(TOOL_LAUNCHES_S)
    assert deadline >= slowest * 4, f"a {deadline}s deadline is too close to the {slowest}s this launch actually takes"
    assert deadline < nbsource.knob_default("RENDER_MAX_WALL_S"), \
        "the tool launch still carries the ceiling meant for a full probe launch, so a hang holds the whole run"
    _, cell = nbsource.cell_containing("run_render_job(CHECK_STAGES[tool_stage]")
    assert "TOOL_RENDER_TIMEOUT_S)" in cell, "the call site did not move to the new deadline"


def test_the_deadline_fits_inside_the_wall_ceiling_with_the_rest_of_the_run():
    """A deadline longer than the job cannot fire, which makes it a decoration rather than a deadline."""
    ceiling = int(re.search(r'WALL_S="\$\{TESTLOOP_WALL_S:-(\d+)\}"', WATCH.parent.joinpath("testloop.sh").read_text()).group(1))
    assert nbsource.knob_default("TOOL_RENDER_TIMEOUT_S") < ceiling / 4, (
        f"one hung tool launch could hold more than a quarter of the {ceiling}s a test run is given")
