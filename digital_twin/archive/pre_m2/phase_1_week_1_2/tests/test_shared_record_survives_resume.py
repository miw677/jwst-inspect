"""A step that writes into a shared accumulator declares it, and a resume fills that record rather than replacing it.

The defect these cover let a resume skip `run_manifest`, restore everything it bound, and leave `RESULTS` without
the key it had written by subscript, which the run summary reads two sections later.
"""
from __future__ import annotations

import ast
import json
import pathlib
import pickle
import re

import pytest

NB = pathlib.Path(__file__).resolve().parents[1] / "phase1_weeks1_2.ipynb"

# Dicts that steps accumulate into by subscript rather than rebinding. A step writing into one of these is
# contributing to run state that outlives its own region, so a resume has to carry it.
SHARED_ACCUMULATORS = ("RESULTS",)


def code_cells():
    cells = json.loads(NB.read_text())["cells"]
    return [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]


def step_of_each_cell():
    """cell index -> the step whose region it belongs to, following the first/middle/last markers."""
    owner, current = {}, None
    for i, src in code_cells():
        m = re.match(r"%%step_checkpoint\s+(\S+)", src)
        if m:
            current = m.group(1)
        owner[i] = current
    return owner


def provides_table():
    for _, src in code_cells():
        if "STEP_CKPT_PROVIDES = {" in src:
            start = src.index("STEP_CKPT_PROVIDES = {") + len("STEP_CKPT_PROVIDES = ")
            return ast.literal_eval(src[start:src.index("\n}\n", start) + 2])
    raise AssertionError("the notebook no longer defines STEP_CKPT_PROVIDES")


def checkpoint_layer():
    for _, src in code_cells():
        if "def step_ckpt_begin(" in src:
            return src
    raise AssertionError("the notebook no longer defines step_ckpt_begin")


def test_every_step_that_writes_into_a_shared_record_declares_it():
    owner, provides, missing = step_of_each_cell(), provides_table(), []
    for i, src in code_cells():
        for accumulator in SHARED_ACCUMULATORS:
            if not re.search(rf"{accumulator}\[[\"']\w+[\"']\]\s*=", src):
                continue
            step = owner.get(i)
            assert step is not None, f"cell {i} writes into {accumulator} outside any step"
            if accumulator not in provides.get(step, []):
                missing.append(f"step {step} (cell {i}) writes into {accumulator} and does not provide it")
    assert not missing, (
        "a subscript assignment binds no name, so the provides derivation cannot see it and a resume restores the "
        "step without what it contributed:\n  " + "\n  ".join(missing))


@pytest.mark.parametrize("step", ["run_manifest", "release_gate"])
def test_the_two_steps_the_resume_caught_declare_the_record(step):
    assert "RESULTS" in provides_table()[step], (
        f"{step} writes RESULTS by subscript, and a resume that skipped it left the record short")


def test_a_restored_dict_fills_what_is_missing_and_yields_on_what_is_not(tmp_path):
    """The restore's merge rule, exercised on the shape that failed: an older snapshot against a live record."""
    layer = checkpoint_layer()
    body = re.search(r"    if provides:\n(?:.*\n)*?.*?else _restored_value\)\n", layer)
    assert body, "the restore no longer merges dicts; an older snapshot would replace this attempt's record"

    live = {"RESULTS": {"base": "this attempt", "resume_drill": {"resumed_frames": 7}}}
    snapshot = {"RESULTS": {"base": "an earlier attempt", "deliverables": {"registry_rows": 11}}}
    (tmp_path / "step_x.pkl").write_bytes(pickle.dumps(snapshot))

    for name, value in pickle.loads((tmp_path / "step_x.pkl").read_bytes()).items():
        held = live.get(name)
        live[name] = {**value, **held} if isinstance(value, dict) and isinstance(held, dict) else value

    assert live["RESULTS"]["deliverables"] == {"registry_rows": 11}, "the restore has to fill the key the step contributed"
    assert live["RESULTS"]["base"] == "this attempt", "a value measured in this attempt outranks a restored one"
    assert live["RESULTS"]["resume_drill"] == {"resumed_frames": 7}, "the restore must not drop keys it never held"


def test_the_run_summary_still_reads_the_keys_this_guards():
    """If the summary stops reading these, the guard above is protecting nothing and should be re-aimed."""
    read = "\n".join(src for _, src in code_cells())
    for key in ("deliverables", "release_gate"):
        assert re.search(rf"RESULTS\[[\"']{key}[\"']\]", read), (
            f"nothing reads RESULTS[{key!r}] any more, so the provides entry that carries it is now unmotivated")
