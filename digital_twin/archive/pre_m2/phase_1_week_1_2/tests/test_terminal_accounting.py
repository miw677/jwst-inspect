"""The terminal accounting job, against a real sacct payload.

Nothing in a normal run exercises this script: it runs as a dependent job after the parent has left the queue,
in its own allocation, writing to its own log that nobody opens while the run looks healthy. That is how it sat
broken. sacct's JSON reports a job's state as {"current": [...]} and its steps' states as a bare [...], and
reading a step as if it were a job raised AttributeError before a single byte of the record was written, so the
only symptom was a missing artifact. The fixture here is the genuine `sacct --json` payload of job 2548, the
failed run that exposed it, not a hand-written approximation of what Slurm emits.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sacct_job_2548_failed.json"


@pytest.fixture(scope="module")
def accounting():
    spec = importlib.util.spec_from_file_location("slurm_terminal_accounting", ASSETS / "slurm_terminal_accounting.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def payload():
    return json.loads(FIXTURE.read_text())


def test_the_fixture_still_carries_the_two_shapes_that_broke_this(payload):
    """If Slurm ever unifies the shapes, this test is the thing that says the fixture went stale."""
    job = payload["jobs"][0]
    assert isinstance(job["state"], dict) and isinstance(job["state"]["current"], list), \
        "the job state in the fixture is no longer a dict carrying a list; re-capture it against the live sacct"
    assert any(isinstance(step["state"], list) for step in job["steps"]), \
        "no step in the fixture carries a bare list state, which is the shape that broke the parser"


@pytest.mark.parametrize("node,expected", [
    ({"current": ["FAILED"], "reason": "None"}, ["FAILED"]),   # how a job reports it
    (["COMPLETED"], ["COMPLETED"]),                            # how its steps report it
    ("TIMEOUT", ["TIMEOUT"]),                                  # how older data parsers report it
    ({"current": "CANCELLED"}, ["CANCELLED"]),
    ({"current": []}, []),
    (None, []),
])
def test_a_state_is_read_whichever_shape_it_arrives_in(accounting, node, expected):
    assert accounting.state_list(node) == expected


def test_a_bare_list_state_no_longer_raises_on_the_dict_accessor(accounting):
    """The exact call that failed: a step's state read through the same helper as the job's."""
    assert accounting.state_list(["FAILED"]) == ["FAILED"]


def test_every_step_of_a_real_failed_job_is_accounted(accounting, payload, tmp_path):
    job = payload["jobs"][0]
    states = accounting.state_list(job["state"])
    rows = accounting.step_rows(job)

    assert states == ["FAILED"]
    assert len(rows) == len(job["steps"]) and all(row["state"] for row in rows), \
        "a step came back with no state at all, which is the silent version of the bug"

    record = accounting.reduce_record(
        job, states, steps_of=accounting.step_rows, table=_table(""), meta=payload.get("meta", {}),
        args=_args(tmp_path), run_root=tmp_path / "runs" / "TESTRUN", bundles=tmp_path / "bundles",
        waited_s=0.0, lines=[])

    assert record["terminal"] is True and record["clean_exit"] is False
    assert record["exit_code"] == 1
    assert [entry["step"] for entry in record["non_clean_steps"]] == ["batch"], \
        f"the failing batch step was not identified as non-clean: {record['non_clean_steps']}"
    assert len(record["step_states"]) == len(rows), \
        (f"{len(rows)} steps collapsed into {len(record['step_states'])} keys; a run launches dozens of srun "
         "steps that sacct all names 'bash', and keying by name alone drops all but the last")
    assert record["max_step_rss_bytes"] > 0, "no step reported memory, so the record cannot show what the run used"


def test_a_payload_the_reduction_cannot_read_still_lands_a_record(accounting, payload, tmp_path, monkeypatch):
    """A shape this script cannot parse must produce a record saying so, not silence.

    The absence of the artifact is what let the parser stay broken for a day: promote.sh refuses on a record it
    cannot find, but nobody reads a refusal that never gets as far as a release attempt.
    """
    broken = json.loads(json.dumps(payload))
    broken["jobs"][0]["time"] = "not a mapping"
    monkeypatch.setattr(accounting, "sacct_json", lambda _job_id: broken)
    monkeypatch.setattr(accounting.subprocess, "run", lambda *a, **k: _table("raw sacct table"))
    monkeypatch.setattr(sys, "argv", ["slurm_terminal_accounting.py", "--job-id", "2548", "--run-id", "TESTRUN",
                                      "--p1-root", str(tmp_path), "--timeout-s", "0"])

    assert accounting.main() == 1, "a record it could not build must not report success"
    written = json.loads((tmp_path / "bundles" / "phase1_TESTRUN.slurm_accounting.json").read_text())
    assert written["parse_error"]["error"], "the record does not say what went wrong"
    assert written["clean_exit"] is False and written["terminal"] is False
    assert written["sacct_table"] == "raw sacct table", \
        "the raw table is the fallback a reviewer reads by hand, so it has to survive the failure"


class _table:  # stands in for one completed subprocess
    def __init__(self, stdout):
        self.stdout = stdout
        self.returncode = 0


class _args:  # the parsed command line reduce_record reads
    def __init__(self, tmp_path):
        self.run_id = "TESTRUN"
        self.job_id = "2548"
        self.p1_root = str(tmp_path)
