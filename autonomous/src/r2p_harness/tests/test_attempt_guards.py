"""We test the guards a collect in a later job relies on: the sealed collect-time knobs, the attempt lock and the cut-short-after-run acceptance of clean_headless_export, on files we write under a temporary folder, starting no job."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from r2p_harness import cli, validate

SEALED = {"R2P_DIVERGENCE_TOLERANCE": 0.0, "R2P_REPLAY_SOURCE_ARM": "rasterized", "R2P_IMAGE_STATS": True, "R2P_SATURATION_LEVEL": 250}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """We clear every knob these guards read so each test starts from the documented defaults."""
    for name in (*cli.SEALED_COLLECT_KNOBS, cli.ATTEMPT_LOCK_KNOB, cli.COLLECT_CACHE_KNOB, validate.CUT_SHORT_AFTER_RUN_JOB_KNOB, validate.CUT_SHORT_AFTER_RUN_NOTICE_KNOB):
        monkeypatch.delenv(name, raising=False)


def _plan(**overrides) -> dict:
    """We return a plan carrying the four sealed collect-time knobs, with OVERRIDES applied."""
    return {"attempt_id": "r2p_test", "knob_snapshot": {**SEALED, **overrides}}


def test_sealed_defaults_equal_the_readers_inline_defaults():
    # the table the guard compares with is the readers' own defaults, so a planned default leaves the environment untouched
    assert cli.collect_knob_values() == cli.SEALED_COLLECT_DEFAULTS == SEALED


def test_sealed_knobs_at_the_defaults_change_nothing(capsys):
    # a plan sealed at the defaults, read from a shell that sets none, applies nothing and prints nothing, so collect reads and prints its knobs exactly as before
    with cli.sealed_collect_knobs(_plan(), "collect") as applied:
        assert applied == {}
        assert not any(name in os.environ for name in cli.SEALED_COLLECT_KNOBS)
    assert capsys.readouterr().out == ""


def test_sealed_knobs_take_a_non_default_planned_value_and_say_so(capsys):
    # a plan sealed at another saturation level collects at that level even from a shell that never set it, and the line names both values
    with cli.sealed_collect_knobs(_plan(R2P_SATURATION_LEVEL=200), "collect"):
        assert cli.collect_knob_values()["R2P_SATURATION_LEVEL"] == 200
    out = capsys.readouterr().out
    assert "collect sealed knobs attempt_id=r2p_test" in out and "'planned': 200" in out and "'default': 250" in out
    assert "R2P_SATURATION_LEVEL" not in os.environ


def test_sealed_knobs_refuse_an_environment_that_sets_another_value(monkeypatch):
    # README section 3: a collect from a shell with another value is refused before anything is written, naming both
    monkeypatch.setenv("R2P_SATURATION_LEVEL", "240")
    with pytest.raises(ValueError, match="R2P_SATURATION_LEVEL: the environment sets '240' but plan.json sealed 250"):
        with cli.sealed_collect_knobs(_plan(), "collect"):
            pass
    assert os.environ["R2P_SATURATION_LEVEL"] == "240"


def test_sealed_knobs_accept_an_equal_environment_and_leave_an_unsealed_knob_alone(monkeypatch):
    # an environment that spells the planned value passes, and a plan that never sealed a knob leaves it to the environment
    monkeypatch.setenv("R2P_IMAGE_STATS", "1")
    monkeypatch.setenv("R2P_DIVERGENCE_TOLERANCE", "0.5")
    plan = _plan()
    plan["knob_snapshot"].pop("R2P_DIVERGENCE_TOLERANCE")
    with cli.sealed_collect_knobs(plan, "validate") as applied:
        assert "R2P_IMAGE_STATS" not in applied and "R2P_DIVERGENCE_TOLERANCE" not in applied
        assert cli.collect_knob_values()["R2P_DIVERGENCE_TOLERANCE"] == 0.5


def test_guarded_refuses_a_conflicting_knob_without_running_the_body(tmp_path, monkeypatch, capsys):
    # the body never runs when a guard refuses, and the refusal is one line with exit 3
    monkeypatch.setenv("R2P_REPLAY_SOURCE_ARM", "path_traced")
    ran = []
    assert cli.guarded(tmp_path, _plan(), "collect", lambda root, plan: ran.append(root) or cli.EXIT_OK, lock=True) == cli.EXIT_REFUSED
    assert ran == [] and "collect refuses attempt=" in capsys.readouterr().out


def test_attempt_lock_is_off_by_default(tmp_path):
    # with the documented default 0 nothing is locked, so two holders coexist exactly as before the knob
    with cli.attempt_lock(tmp_path, "collect") as first, cli.attempt_lock(tmp_path, "receipt") as second:
        assert first is None and second is None
    assert list(tmp_path.iterdir()) == []


def test_attempt_lock_refuses_a_second_holder_and_names_the_first(tmp_path, monkeypatch, capsys):
    # with R2P_ATTEMPT_LOCK=1 a flock on the directory itself, so no file is written; a second open of the directory is refused at once, naming this process from /proc/locks
    monkeypatch.setenv(cli.ATTEMPT_LOCK_KNOB, "1")
    with cli.attempt_lock(tmp_path, "collect") as held:
        assert held == tmp_path
        with pytest.raises(cli.AttemptLocked, match=rf"pid={os.getpid()} "):
            with cli.attempt_lock(tmp_path, "receipt"):
                pass
        assert cli.guarded(tmp_path, _plan(), "receipt", lambda root, plan: cli.EXIT_OK, lock=True) == cli.EXIT_REFUSED
        # validate takes no lock, so it reads beside a running collect as before
        assert cli.guarded(tmp_path, _plan(), "validate", lambda root, plan: cli.EXIT_OK, lock=False) == cli.EXIT_OK
    with cli.attempt_lock(tmp_path, "receipt") as again:
        assert again == tmp_path
    assert list(tmp_path.iterdir()) == []
    assert "collect attempt lock held path=" in capsys.readouterr().out


def _cut_short_attempt(tmp_path: Path, **summary_overrides) -> SimpleNamespace:
    """We write the job files of an attempt whose two planned arms run accepted before its job was cancelled and return the inputs cut_short_after_run reads."""
    job = tmp_path / validate.JOB_DIR
    job.mkdir()
    (job / validate.JOB_IDENTITY_FILE).write_text(json.dumps({"job_id": "27570"}), encoding="utf-8")
    summary = {"slurm_job_id": "27570", "arms_total": 2, "arms_accepted": 2, "arms_failed": 0, "interrupted": None, "ecc": {"problems": []}, "ended_utc": "2026-10-28T19:59:22Z"}
    summary.update(summary_overrides)
    (job / validate.RUN_SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "notice.txt").write_text("jwst-idle-reclaim cancelled job 27570 (g3-09-r01-i5) for jwei at 2026-10-28 13:59:03 PDT.\n", encoding="utf-8")
    return SimpleNamespace(root=tmp_path, plan={"pairs": [{"arms": [{"arm": "rasterized"}, {"arm": "path_traced"}]}]})


# the accounting of job 27570 as sacct printed it, End in the workstation's local zone
ROWS = [{"JobID": "27570", "State": "CANCELLED by 0", "End": "2026-10-28T13:59:03"}, {"JobID": "27570.batch", "State": "CANCELLED", "End": "2026-10-28T13:59:04"}]


def test_cut_short_acceptance_is_off_by_default(tmp_path):
    # with the knob unset the accounting problems stand and the details are unchanged
    inputs = _cut_short_attempt(tmp_path)
    problems = validate.sacct_problems(ROWS)
    assert validate.cut_short_after_run(inputs, ROWS, problems, receipt_problems=0) == (problems, "", [])


def test_cut_short_acceptance_takes_the_job_when_every_condition_holds(tmp_path, monkeypatch):
    # the run ended an hour before the scheduler ended the job, every planned arm accepted, no interruption or ECC problem, and the notice names the job
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    inputs = _cut_short_attempt(tmp_path)
    monkeypatch.setenv(validate.CUT_SHORT_AFTER_RUN_JOB_KNOB, "27570")
    monkeypatch.setenv(validate.CUT_SHORT_AFTER_RUN_NOTICE_KNOB, (tmp_path / "notice.txt").as_posix())
    problems, note, evidence = validate.cut_short_after_run(inputs, ROWS, validate.sacct_problems(ROWS), receipt_problems=0)
    assert problems == [] and "R2P_CUT_SHORT_AFTER_RUN_JOB=27570 accepted the cut-short accounting" in note and "2 of 2 planned arms accepted" in note
    assert evidence == [(tmp_path / validate.JOB_DIR / validate.RUN_SUMMARY_FILE).as_posix(), (tmp_path / "notice.txt").as_posix()]


@pytest.mark.parametrize(("change", "reason"), [
    ({"summary": {"arms_accepted": 1}}, "arms_accepted=1, expected 2"),
    ({"summary": {"interrupted": "KeyboardInterrupt: "}}, "interrupted='KeyboardInterrupt: '"),
    ({"summary": {"ecc": {"problems": ["uncorrected rose"]}}}, "ecc_problems=['uncorrected rose']"),
    ({"summary": {"ended_utc": "2026-10-28T21:00:00Z"}}, "at or after the scheduler ended job 27570"),
    ({"job": "27391"}, "names latest job '27570', not '27391'"),
    ({"notice": "jwst-idle-reclaim cancelled job 275701 for jwei\n"}, "does not name job 27570"),
    ({"receipt_problems": 1}, "1 arm receipt problem(s) stand"),
    ({"rows": [{"JobID": "27570", "State": "FAILED", "End": "2026-10-28T13:59:03"}]}, "neither COMPLETED nor cut short"),
])
def test_cut_short_acceptance_refuses_when_a_condition_fails(tmp_path, monkeypatch, change, reason):
    # any failed condition keeps every accounting problem and the details say why the acceptance did not apply
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    inputs = _cut_short_attempt(tmp_path, **change.get("summary", {}))
    if "notice" in change:
        (tmp_path / "notice.txt").write_text(change["notice"], encoding="utf-8")
    monkeypatch.setenv(validate.CUT_SHORT_AFTER_RUN_JOB_KNOB, change.get("job", "27570"))
    monkeypatch.setenv(validate.CUT_SHORT_AFTER_RUN_NOTICE_KNOB, (tmp_path / "notice.txt").as_posix())
    rows = change.get("rows", ROWS)
    accounting = validate.sacct_problems(rows)
    problems, note, evidence = validate.cut_short_after_run(inputs, rows, accounting, receipt_problems=change.get("receipt_problems", 0))
    assert problems == accounting and evidence == [] and "not applied" in note and reason in note, note
