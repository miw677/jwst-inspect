"""The promotion gate the notebook generates, run against synthetic release records.

promote.sh is the last thing between a run tree and `releases/candidate`, and it is written as an f-string
inside a notebook cell, which means nothing in a normal run ever executes its refusal paths: a real run either
promotes or does not, and the branch that catches a killed batch job is exercised only by a killed batch job.
These tests lift the embedded checker out of the notebook, feed it release gates and accounting records the
tests construct, and assert on what it refuses. The checker is the notebook's own text, not a copy.
"""
from __future__ import annotations

import hashlib
import json
import sys

import pytest

import nbsource

GATE_SCHEMA_VERSION = nbsource.knob_default("GATE_SCHEMA_VERSION")


@pytest.fixture(scope="module")
def checker():
    """The python program promote.sh runs, rendered out of the notebook's f-string with a test identity."""
    source = nbsource.block('promote_sh = f"""', 'promote_sh = f"""', '\natomic_write_text(RUN_ROOT / "promote.sh"')
    namespace = {
        "RUN_ROOT": "/tmp/run_root", "P1_ROOT": "/tmp/p1_root", "RUN_ID": "TESTRUN",
        "GATE_SCHEMA_VERSION": GATE_SCHEMA_VERSION,
    }
    exec(compile(source, "<notebook promote_sh>", "exec"), namespace)
    script = namespace["promote_sh"]
    body = script.split("<<'PYCHECK'\n", 1)[1].split("\nPYCHECK", 1)[0]
    return compile(body, "<promote.sh PYCHECK>", "exec")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def release(tmp_path):
    """A world in which a run is genuinely promotable: open gate, every state holding, verified bundle."""
    p1_root = tmp_path / "p1"
    bundles = p1_root / "bundles"
    bundles.mkdir(parents=True)
    bundle = bundles / "phase1_TESTRUN.tar.gz"
    bundle.write_bytes(b"bundle bytes")
    bundle_sha = sha256_bytes(b"bundle bytes")
    (bundles / "phase1_TESTRUN.tar.gz.sha256").write_text(f"{bundle_sha}  phase1_TESTRUN.tar.gz\n")
    gate = {
        "gate_version": GATE_SCHEMA_VERSION, "run_id": "TESTRUN", "release_ready": True, "release_ready_reason": "",
        "required_states": [{"state": "m1", "required": "m1_pass", "measured": "m1_pass", "holds": True}],
        "release_rows": {"total": 3, "by_status": {"pass": 3, "fail": 0, "pending": 0, "deferred": 0}, "blocking": []},
        "hash_chain": {"plan_sha256": "a", "config_sha256": "b", "notebook_src_sha256": "c",
                       "input_manifest_sha256": "d", "bundle_sha256": bundle_sha, "final_manifest_sha256": "e"},
        "terminal_accounting": {"required": True, "parent_job_id": "4242", "accounting_job_id": "4243",
                                "path": str(bundles / "phase1_TESTRUN.slurm_accounting.json")},
    }
    accounting = {
        "schema": "slurm_terminal_accounting_v1", "run_id": "TESTRUN", "parent_job_id": "4242",
        "state": ["COMPLETED"], "terminal": True, "clean_exit": True, "exit_code": 0, "derived_exit_code": 0,
        "signal": "", "non_clean_steps": [], "bundle": {"sha256": bundle_sha},
    }
    return {"p1_root": p1_root, "bundles": bundles, "gate": gate, "accounting": accounting, "bundle_sha": bundle_sha}


def run_check(checker, release, monkeypatch, capsys, gate=None, accounting="default"):
    """Run the embedded checker over one release world and return (exit_code, stdout)."""
    bundles = release["bundles"]
    gate_path = bundles / "phase1_TESTRUN.release_gate.json"
    gate_path.write_text(json.dumps(gate if gate is not None else release["gate"]))
    acct_path = bundles / "phase1_TESTRUN.slurm_accounting.json"
    if accounting == "default":
        accounting = release["accounting"]
    if accounting is None:
        acct_path.unlink(missing_ok=True)
    else:
        acct_path.write_text(json.dumps(accounting))
    monkeypatch.setattr(sys, "argv", ["promote", str(gate_path), "TESTRUN", str(release["p1_root"])])
    code = 0
    try:
        exec(checker, {"__name__": "__main__"})
    except SystemExit as exit_signal:
        code = exit_signal.code
    return code, capsys.readouterr().out


def test_a_clean_run_with_terminal_accounting_is_promotable(checker, release, monkeypatch, capsys):
    """The gate must actually open, or every refusal below would pass for the wrong reason."""
    code, out = run_check(checker, release, monkeypatch, capsys)
    assert code == 0, out
    assert "gate open for run TESTRUN" in out


def test_a_dry_execution_can_never_be_promoted(checker, release, monkeypatch, capsys):
    """A dry run replays a donor's container children instead of running them.

    Everything else about its tree looks like a run: the same artifacts, the same reports, the same gate. What
    makes it unpromotable is that no number in it was measured on this host, so the tree carries a marker and
    the gate refuses on the marker alone, regardless of how healthy the rest of the record reads.
    """
    marker = release["p1_root"] / "runs" / "TESTRUN" / "DRY_RUN.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"dry_run": True, "donor_run_id": "20260808T172725Z_test"}))

    code, out = run_check(checker, release, monkeypatch, capsys)

    assert code == 3, out
    assert "dry execution" in out and "20260808T172725Z_test" in out, \
        f"the refusal must say it was a dry run and name the donor it replayed: {out}"


def test_a_batch_run_without_terminal_accounting_is_refused(checker, release, monkeypatch, capsys):
    """This is the hole the record exists to close: the parent wrote a healthy report, then died.

    The packaging report is written minutes before the parent process ends, so a job the time limit or the
    out-of-memory handler kills after packaging leaves behind a verified bundle, an open gate, and no evidence
    at all that the job it came from finished. Without the terminal record there is nothing to check.
    """
    code, out = run_check(checker, release, monkeypatch, capsys, accounting=None)
    assert code == 3
    assert "terminal Slurm accounting missing" in out


@pytest.mark.parametrize("state,exit_code,clean,expect", [
    (["TIMEOUT"], 0, False, "ended TIMEOUT"),
    (["OUT_OF_MEMORY"], 137, False, "ended OUT_OF_MEMORY"),
    (["FAILED"], 1, False, "ended FAILED"),
    (["CANCELLED"], None, False, "ended CANCELLED"),
])
def test_a_parent_that_did_not_exit_cleanly_is_refused(checker, release, monkeypatch, capsys, state, exit_code, clean, expect):
    """Every way a scheduler can end a job is a refusal, named by the state it ended in."""
    accounting = {**release["accounting"], "state": state, "exit_code": exit_code, "clean_exit": clean}
    code, out = run_check(checker, release, monkeypatch, capsys, accounting=accounting)
    assert code == 3
    assert expect in out


def test_a_non_terminal_record_is_refused(checker, release, monkeypatch, capsys):
    """The accounting job gave up waiting, so the record is a timeout rather than an exit."""
    accounting = {**release["accounting"], "state": ["RUNNING"], "terminal": False, "clean_exit": False}
    code, out = run_check(checker, release, monkeypatch, capsys, accounting=accounting)
    assert code == 3
    assert "is not terminal" in out


def test_accounting_for_another_job_or_run_is_refused(checker, release, monkeypatch, capsys):
    """A record copied from a neighbouring run would otherwise satisfy the check by existing."""
    code, out = run_check(checker, release, monkeypatch, capsys, accounting={**release["accounting"], "parent_job_id": "9999"})
    assert code == 3 and "not this run's job" in out
    code, out = run_check(checker, release, monkeypatch, capsys, accounting={**release["accounting"], "run_id": "OTHERRUN"})
    assert code == 3 and "not this run's job" in out


def test_accounting_that_hashed_a_different_bundle_is_refused(checker, release, monkeypatch, capsys):
    """The record binds to the release by digest, so a rebuilt bundle must not inherit an old attestation."""
    accounting = {**release["accounting"], "bundle": {"sha256": sha256_bytes(b"a different bundle")}}
    code, out = run_check(checker, release, monkeypatch, capsys, accounting=accounting)
    assert code == 3
    assert "hashed a different bundle" in out


def test_an_interactive_run_needs_no_accounting_record(checker, release, monkeypatch, capsys):
    """No scheduler, no scheduler kill: the requirement applies to batch parents and says so."""
    gate = {**release["gate"], "terminal_accounting": {"required": False, "parent_job_id": "", "accounting_job_id": ""}}
    code, out = run_check(checker, release, monkeypatch, capsys, gate=gate, accounting=None)
    assert code == 0, out


def test_the_pre_existing_refusals_still_hold(checker, release, monkeypatch, capsys):
    """The accounting check is an addition, so the gate's original authority must be intact beside it."""
    closed = {**release["gate"], "release_ready": False, "release_ready_reason": "packaging has not run"}
    code, out = run_check(checker, release, monkeypatch, capsys, gate=closed)
    assert code == 3 and "gate is closed" in out

    failing = json.loads(json.dumps(release["gate"]))
    failing["release_rows"]["by_status"]["fail"] = 1
    failing["release_rows"]["blocking"] = [{"id": "W2-C", "status": "fail"}]
    code, out = run_check(checker, release, monkeypatch, capsys, gate=failing)
    assert code == 3 and "release-tier row(s) are fail" in out

    open_state = json.loads(json.dumps(release["gate"]))
    open_state["required_states"][0].update({"measured": "m1_fail", "holds": False})
    code, out = run_check(checker, release, monkeypatch, capsys, gate=open_state)
    assert code == 3 and "state m1 measured m1_fail" in out

    broken_chain = json.loads(json.dumps(release["gate"]))
    broken_chain["hash_chain"]["final_manifest_sha256"] = None
    code, out = run_check(checker, release, monkeypatch, capsys, gate=broken_chain)
    assert code == 3 and "hash chain incomplete" in out

    wrong_digest = json.loads(json.dumps(release["gate"]))
    wrong_digest["hash_chain"]["bundle_sha256"] = sha256_bytes(b"not the bundle")
    code, out = run_check(checker, release, monkeypatch, capsys, gate=wrong_digest)
    assert code == 3 and "does not match the gate" in out


def test_the_shell_wrapper_refuses_before_python_when_the_gate_is_absent(checker):
    """The gate file itself is checked by the shell, which is the only guard that runs when nothing exists."""
    source = nbsource.block('promote_sh = f"""', 'promote_sh = f"""', '\natomic_write_text(RUN_ROOT / "promote.sh"')
    namespace = {"RUN_ROOT": "/tmp/run_root", "P1_ROOT": "/tmp/p1_root", "RUN_ID": "TESTRUN", "GATE_SCHEMA_VERSION": GATE_SCHEMA_VERSION}
    exec(compile(source, "<notebook promote_sh>", "exec"), namespace)
    script = namespace["promote_sh"]
    assert "set -euo pipefail" in script
    assert '[ -r "$GATE" ]' in script and "exit 2" in script
    assert script.index('[ -r "$GATE" ]') < script.index("<<'PYCHECK'")
    assert "cp -a" in script and script.index("PYCHECK\n") < script.index("cp -a"), "the tree must not be copied before the gate has been checked"
