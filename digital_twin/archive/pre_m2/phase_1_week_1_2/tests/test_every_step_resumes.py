"""Every step that can carry a checkpoint carries one, and the ones that cannot say why.

An unguarded step re-executes on every continuation, so a run resumed to finish one fixed defect used to replay
most of itself. What is guarded is now decided by whether a checkpoint is possible rather than by whether the step
was expensive enough to be worth the work at the time.
"""
from __future__ import annotations

import ast
import json
import pickle

import pytest

import nbsource

# Named here rather than imported so the reasons live with the assertions that hold to them.
FUNCTION_LEAKERS = {"env_report", "manifest_audit", "tex_inventory", "contract_draft",
                    "semantics_layer", "check_stages", "experiment_loop"}
INTERLEAVED = {"mdl_pair"}
LABELS_ONLY = {"config", "harness", "containment_audit", "frame_transform", "close_out"}


def pipeline_steps():
    _, source = nbsource.cell_containing("PIPELINE_STEPS = [")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PIPELINE_STEPS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("the step order is not a literal list")


def contract():
    _, source = nbsource.cell_containing("STEP_CKPT_PROVIDES = {")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "STEP_CKPT_PROVIDES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("the checkpoint contract is not a literal dict")


def guarded_steps():
    raw = json.loads(nbsource.NB_PATH.read_text())["cells"]
    steps = {}
    for cell in raw:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if source.startswith("%%step_checkpoint"):
            head = source.split("\n", 1)[0].split()
            steps.setdefault(head[1], []).append(head[2] if len(head) > 2 else "only")
    return steps


def test_every_step_is_guarded_unless_it_cannot_be():
    steps, guarded = pipeline_steps(), guarded_steps()
    unguarded = [s for s in steps if s not in guarded]
    unexplained = sorted(set(unguarded) - FUNCTION_LEAKERS - INTERLEAVED - LABELS_ONLY)
    assert not unexplained, (
        f"{len(unexplained)} step(s) re-execute on every continuation with no reason recorded: {unexplained}. "
        "Either guard them or record why they cannot be")


def test_most_of_the_pipeline_is_resumable():
    steps, guarded = pipeline_steps(), guarded_steps()
    assert len(guarded) >= 50, \
        f"only {len(guarded)} of {len(steps)} steps are guarded; a continuation would still replay the rest"


def test_every_guarded_region_has_coherent_roles():
    """The first fragment decides hit or miss for the whole region and the last one commits it."""
    for step, roles in guarded_steps().items():
        if len(roles) == 1:
            assert roles == ["only"], f"step {step} has one fragment with role {roles[0]!r}, which commits nothing"
        else:
            assert roles[0] == "first" and roles[-1] == "last" and all(r == "middle" for r in roles[1:-1]), \
                f"step {step} has roles {roles}: the region would either never commit or commit more than once"


def test_every_guarded_step_has_a_contract_entry():
    guarded, promised = guarded_steps(), contract()
    missing = sorted(set(guarded) - set(promised))
    assert not missing, \
        f"{missing} are guarded with no entry in STEP_CKPT_PROVIDES, so a hit would restore nothing and the next cell would raise NameError"


def test_no_contract_entry_describes_an_unguarded_step():
    guarded, promised = guarded_steps(), contract()
    stray = sorted(set(promised) - set(guarded))
    assert not stray, f"{stray} promise variables but no cell guards them, so nothing ever commits them"


def test_the_contract_carries_no_figure_handles():
    """A pickled matplotlib artist is checkpoint weight for something the drawing cell rebuilds anyway."""
    offenders = {step: [n for n in names if n in {"fig", "ax", "axes", "im", "grid"}]
                 for step, names in contract().items()}
    offenders = {s: n for s, n in offenders.items() if n}
    assert not offenders, f"figure handles in the contract: {offenders}"


def test_a_step_whose_values_will_not_pickle_records_why_instead_of_failing():
    """Nothing that derived the contract could know whether a value serialises, so the commit has to find out."""
    _, source = nbsource.cell_containing("def step_ckpt_commit(name):")
    assert "pickle.dumps(" in source and "except Exception as failure:" in source, \
        "the commit has to try the serialisation before it writes anything, or a step holding a USD handle fails at the end of a long step"
    assert '"status": "unresumable"' in source, \
        "a step that cannot be carried has to record that, or its reason is only in a log line nobody reads"
    assert "return" in source.split("except Exception as failure:")[1].split("pkl =")[0], \
        "after recording it cannot fall through and write a checkpoint anyway"


def test_an_unresumable_record_does_not_validate():
    """Its status is not done, which is what the validator already keys on."""
    _, source = nbsource.cell_containing("def step_ckpt_valid(name):")
    assert 'state.get("status") != "done"' in source, \
        "the unresumable record has to fail validation through the status it carries, so the step re-executes"


@pytest.fixture
def commit():
    """step_ckpt_commit and its picklability probe, against a namespace a test controls."""
    import hashlib
    import os
    import time
    from pathlib import Path
    import tempfile

    written = {}
    logged = []

    class Shell:
        pass

    shell = Shell()
    shell.user_ns = {}

    class Logger:
        @staticmethod
        def warning(message):
            logged.append(message)

        @staticmethod
        def info(message):
            logged.append(message)

    root = Path(tempfile.mkdtemp())

    def atomic_write_text(path, text, register=True, **_):
        Path(path).write_text(text)
        written[Path(path).name] = text

    env = {
        "json": json, "pickle": pickle, "os": os, "time": time, "Path": Path, "hashlib": hashlib,
        "DIR_CKPT": root, "STEP_CKPT_HASH": "hash_A", "RUN_ID": "TESTRUN",
        "STEP_CKPT_PROVIDES": {"holds": ["value"]},
        "STEP_CODE_KEYS": {"holds": "code_A"}, "STEP_CODE_DETAIL": {"holds": {}},
        "_STEP_CKPT_T0": {}, "get_ipython": lambda: shell, "logger": Logger(),
        "atomic_write_text": atomic_write_text, "utc_now": lambda: "2026-08-11T00:00:00+00:00",
        "sha256_file": lambda p: "sha",
    }
    fns = nbsource.load_functions(["_picklable", "step_ckpt_path", "step_ckpt_commit"], env)
    return fns, env, shell, root, logged


def test_a_serialisable_step_commits(commit):
    fns, _, shell, root, _ = commit
    shell.user_ns["value"] = {"frames": 20, "wall_s": 1.5}
    fns["step_ckpt_commit"]("holds")
    state = json.loads((root / "step_holds.json").read_text())
    assert state["status"] == "done" and (root / "step_holds.pkl").exists()


def test_a_step_holding_an_unserialisable_value_names_it(commit):
    """A USD stage handle, an open session and a compiled kernel are names like any other to the analysis."""
    fns, _, shell, root, logged = commit

    class OpenHandle:
        def __reduce__(self):
            raise TypeError("cannot pickle 'OpenHandle' object")

    shell.user_ns["value"] = OpenHandle()
    fns["step_ckpt_commit"]("holds")
    state = json.loads((root / "step_holds.json").read_text())
    assert state["status"] == "unresumable", "a step that cannot serialise must not leave a checkpoint that validates"
    assert "value" in state["reason"] and "OpenHandle" in state["reason"], \
        f"the reason has to name the value and its type so the fix is obvious, got {state['reason']!r}"
    assert not (root / "step_holds.pkl").exists(), "no pickle should be left behind"
    assert any("re-execute" in message for message in logged), \
        "the run has to say the step will re-execute, which is what it did before it was guarded"


def test_the_probe_answers_for_one_value_at_a_time(commit):
    fns, _, _, _, _ = commit
    assert fns["_picklable"]({"a": 1}) is True
    assert fns["_picklable"](lambda x: x) is False, "a lambda cannot be pickled, which is how the culprit is found"
