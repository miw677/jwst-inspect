"""The decision log holds one line per decision however many attempts a run takes.

The first resume this run tree performed left every experiment entry in the log twice, because the log survives an
attempt and the step that writes it re-executes.
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

NB = pathlib.Path(__file__).resolve().parents[1] / "phase1_weeks1_2.ipynb"

E1 = "- 2026-08-13 E1 G1-01 conversion probe: measured 8/8; decision advance because it converts."
E2 = "- 2026-08-13 E2 G1-06 validator discrimination: measured 3 failing; decision iterate because it does not."
E1_LATER = "- 2026-08-14 E1 G1-01 conversion probe: measured 9/9; decision advance because it still converts."
HEADER = ["# Digital Twin Decisions (Phase 1)", "", "One line per decision with its evidence.", ""]


@pytest.fixture
def log(tmp_path):
    """append_decisions and decision_key, loaded from the notebook against a real file."""
    source = "".join(next(
        "".join(c["source"]) for c in json.loads(NB.read_text())["cells"]
        if c["cell_type"] == "code" and "def append_decisions(lines):" in "".join(c["source"])))
    start = source.index("def decision_key(")
    end = source.index("\ntoday = utc_now()")
    path = tmp_path / "decisions.md"
    path.write_text("\n".join(HEADER) + "\n")
    env = {"RUN_ROOT": tmp_path,
           "atomic_write_text": lambda p, text, **kw: pathlib.Path(p).write_text(text)}
    exec(compile(source[start:end], "<decisions>", "exec"), env)
    env["path"] = path
    return env


def entries(path, token):
    return [line for line in path.read_text().splitlines() if token in line]


def test_a_first_write_records_each_decision_once(log):
    log["append_decisions"]([E1, E2])
    assert len(entries(log["path"], "E1 G1-01")) == 1
    assert len(entries(log["path"], "E2 G1-06")) == 1


def test_a_second_attempt_does_not_repeat_the_decisions_it_re_measures(log):
    log["append_decisions"]([E1, E2])
    log["append_decisions"]([E1, E2])
    assert len(entries(log["path"], "E1 G1-01")) == 1, "a resume re-executes the step and must not append a second copy"
    assert len(entries(log["path"], "E2 G1-06")) == 1


def test_a_re_measured_decision_replaces_the_line_rather_than_joining_it(log):
    log["append_decisions"]([E1])
    log["append_decisions"]([E1_LATER])
    held = entries(log["path"], "E1 G1-01")
    assert len(held) == 1 and "9/9" in held[0], "the newest measurement is the one the log carries"


def test_a_log_an_earlier_attempt_duplicated_repairs_itself(log):
    log["path"].write_text("\n".join(HEADER + [E1, E2, E1, E2]) + "\n")
    log["append_decisions"]([E1, E2])
    assert len(entries(log["path"], "E1 G1-01")) == 1, "the duplicates a previous attempt left must collapse"
    assert len(entries(log["path"], "E2 G1-06")) == 1


def test_the_header_and_unrelated_lines_survive(log):
    log["path"].write_text("\n".join(HEADER + ["- 2026-08-01 D-002 Owner decision: something else entirely."]) + "\n")
    log["append_decisions"]([E1])
    text = log["path"].read_text()
    assert "# Digital Twin Decisions (Phase 1)" in text
    assert len(entries(log["path"], "D-002")) == 1, "a decision this write does not carry is left exactly as it was"


def test_the_key_ignores_the_day_the_line_was_written(log):
    assert log["decision_key"](E1) == log["decision_key"](E1_LATER), (
        "a resume on the following day would otherwise write a second line for the same decision")


def test_two_decisions_in_one_write_cannot_share_a_key(log):
    with pytest.raises(AssertionError):
        log["append_decisions"]([E1, E1_LATER])


def test_the_notebook_no_longer_appends_blindly():
    source = NB.read_text()
    assert 'current + "\\n".join(lines)' not in source, (
        "the blind append is what left one copy of every decision per attempt")
    assert re.search(r"def append_decisions\(lines\):", source), "the writer is still the one the run calls"
