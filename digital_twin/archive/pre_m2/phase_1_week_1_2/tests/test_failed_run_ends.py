"""A run that has failed stops sampling, writes down what it measured, and lets go of its tree.

The compute sampler wakes every second, enumerates the compute processes on the card, classifies each against the
job's cgroup, reads the host counters and appends a row to a list nothing trims. Its only stop was in the run's
last cell, which a failed run never reaches, so the run that died in the sample-count benchmark at 05:13 on
2026-08-11 was still sampling hours later with no GPU work to account for.

The property that matters most here is that none of this can raise. An exception inside an exception hook replaces
the traceback the reader came for with one about the hook.
"""
from __future__ import annotations

import json
import threading

import pytest

import nbsource


class FakeRows(list):
    """A frame-like object that records where it was written."""

    written = None

    def to_csv(self, path, index=False):
        FakeRows.written = str(path)


class FakeSampler:
    """A sampler with the parts end_run_background touches."""

    def __init__(self, rows=None, raises=False):
        self.rows = rows if rows is not None else [{"t": 1}, {"t": 2}]
        self._stop = threading.Event()
        self._raises = raises
        self.stopped = False

    def stop(self):
        self.stopped = True
        self._stop.set()
        if self._raises:
            raise RuntimeError("NVML went away")
        return FakeRows(self.rows)


@pytest.fixture
def teardown(tmp_path):
    """end_run_background as the notebook defines it, against samplers and a tree a test controls."""
    import os
    import socket
    import getpass
    import time

    logged = []

    class Logger:
        @staticmethod
        def error(message):
            logged.append(message)

        @staticmethod
        def info(message):
            logged.append(message)

    heartbeat = tmp_path / "RUNNING.json"
    env = {
        "json": json, "os": os, "socket": socket, "getpass": getpass, "time": time,
        "DIR_REPORTS": tmp_path, "RUN_ID": "TESTRUN", "RESUMING": False,
        "STABLE_CONFIG_HASH": "abc", "RUN_HEARTBEAT_PATH": heartbeat,
        "_heartbeat_stop": threading.Event(), "logger": Logger(),
        "dt": __import__("datetime"),
        # The once-per-session guard, fresh for each test so the repeated-call case can be exercised.
        "_RUN_ENDED": {"done": False},
    }
    # The namespace load_functions returns is the one the functions read their globals from; it is a copy of the
    # env passed in, so a sampler assigned to the original dict afterwards would be invisible to them.
    namespace = nbsource.load_functions(["write_heartbeat", "end_run_background"], env)
    return namespace, namespace, heartbeat, logged


def test_the_sampler_is_stopped_and_what_it_measured_is_written(teardown):
    fns, env, _, _ = teardown
    sampler = FakeSampler()
    env["TEL"] = sampler
    ended = fns["end_run_background"]("AssertionError: blocked benchmark failed")
    assert sampler.stopped, \
        "the sampler wakes every second to enumerate the processes on the card, and a failed run has nothing left to attribute"
    assert ended["TEL"] == 2 and ended["TEL_written"].endswith("tel_samples_at_failure.csv"), \
        f"a failed run still spent what it spent, so its samples have to be written down, got {ended}"
    assert sampler.rows == [], "the buffer has to be released, or an idle kernel keeps holding the run's working set"


def test_the_claim_on_the_tree_is_released(teardown):
    """A run that recorded its end is not writing to the tree, so the next attempt need not wait it out."""
    fns, env, heartbeat, _ = teardown
    env["TEL"] = FakeSampler()
    fns["end_run_background"]("AssertionError: something")
    held = json.loads(heartbeat.read_text())
    assert held["ended"] is True and "AssertionError" in held["ended_reason"], \
        f"the heartbeat has to say the run stopped and why, got {held}"
    assert env["_heartbeat_stop"].is_set(), "the heartbeat thread has to stop, or it keeps restating a claim nothing holds"


def test_an_ended_heartbeat_frees_the_tree_immediately(tmp_path):
    """Ageing it out would make every crash cost the next attempt a staleness window for a process that is gone."""
    import time
    from pathlib import Path
    env = {"json": json, "time": time, "Path": Path, "RUN_HEARTBEAT_NAME": "RUNNING.json"}
    fns = nbsource.load_functions(["run_heartbeat_age_s", "continuation_candidates"], env)
    run = tmp_path / "20260811T000000Z_full_scientific"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "step_ckpt_config.yaml").write_text("cfg")
    (run / "checkpoints" / "step_tex_convert.json").write_text(json.dumps({"status": "done", "step": "tex_convert"}))
    (run / "RUNNING.json").write_text(json.dumps({"heartbeat_epoch": time.time(), "ended": True}))
    assert fns["run_heartbeat_age_s"](run) is None, \
        "a heartbeat written one second ago still frees the tree when the run it belongs to said it had stopped"
    verdicts = fns["continuation_candidates"](tmp_path, "cfg", 900.0)
    assert verdicts[0]["verdict"] == "continuable", \
        f"the run should be continuable the moment it says it ended, got {verdicts[0]}"


def test_a_live_heartbeat_still_holds_the_tree(tmp_path):
    import time
    from pathlib import Path
    env = {"json": json, "time": time, "Path": Path, "RUN_HEARTBEAT_NAME": "RUNNING.json"}
    fns = nbsource.load_functions(["run_heartbeat_age_s"], env)
    run = tmp_path / "live"
    run.mkdir()
    (run / "RUNNING.json").write_text(json.dumps({"heartbeat_epoch": time.time()}))
    age = fns["run_heartbeat_age_s"](run)
    assert age is not None and age < 5, \
        "a running attempt still has to hold its tree, or two writers commit checkpoints over each other"


def test_the_teardown_runs_once(teardown):
    """Repeated errors in one session must not stop an already stopped sampler or rewrite the record."""
    fns, env, _, _ = teardown
    env["TEL"] = FakeSampler()
    first = fns["end_run_background"]("first")
    second = fns["end_run_background"]("second")
    assert first and second == {}, "the second call has nothing left to do and must say so rather than repeat the work"


def test_a_sampler_that_raises_does_not_take_the_hook_with_it(teardown):
    """An exception in an exception hook replaces the traceback the reader came for."""
    fns, env, heartbeat, _ = teardown
    env["TEL"] = FakeSampler(raises=True)
    ended = fns["end_run_background"]("AssertionError: something")
    assert "TEL_error" in ended and "NVML" in ended["TEL_error"], \
        f"the failure has to be recorded rather than propagated, got {ended}"
    assert json.loads(heartbeat.read_text())["ended"] is True, \
        "a sampler that would not stop must not prevent the claim on the tree from being released"


def test_a_run_with_no_samplers_yet_still_ends_cleanly(teardown):
    """The hook can fire before the samplers exist, and it has to survive that."""
    fns, _, heartbeat, _ = teardown
    ended = fns["end_run_background"]("ImportError: early failure")
    assert ended["claim"] == "released" and json.loads(heartbeat.read_text())["ended"] is True


def test_the_hook_ends_the_run_and_says_what_to_do_next():
    _, source = nbsource.cell_containing("def _on_cell_exception(")
    assert "if RUN_END_ON_ERROR:" in source, \
        "ending the run has to be the ratified default and has to be switchable for someone debugging by hand"
    assert "end_run_background(" in source and source.index("end_run_background(") < source.index("shell.showtraceback"), \
        "the teardown has to happen before the traceback is shown, so the reader sees the state the run is in beside the error"
    for phrase in ("run ended", "restart the kernel", "continues it", "DT_P1_RUN_END_ON_ERROR=0"):
        assert phrase in source, f"the message does not tell the reader {phrase!r}"


def test_ending_on_error_is_a_ratified_knob():
    assert nbsource.knob_default("RUN_END_ON_ERROR") is True, \
        "the pipeline is sequential, so nothing downstream of a failed step can be trusted and the run should not keep sampling for it"
    _, node = nbsource.knob_call("RUN_END_ON_ERROR")
    note = next((kw.value.value for kw in node.keywords if kw.arg == "source_note"), "")
    assert "05:13" in note, \
        "the default cites the run that was still sampling the host hours after it died, which is why it is the default"


def test_the_checkpoint_layer_is_not_required_for_the_hook_to_work():
    """An exception can fire before the checkpoint layer exists, and a NameError there would hide the real error."""
    _, source = nbsource.cell_containing("def _on_cell_exception(")
    assert 'globals().get("DIR_CKPT")' in source, \
        "the hook reads the checkpoint directory defensively, because it can fire before that directory is defined"
