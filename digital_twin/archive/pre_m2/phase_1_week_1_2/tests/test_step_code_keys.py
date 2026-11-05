"""A step checkpoint answers to the code that produced it, so a fixed defect re-runs what it changed.

The configuration hash answers for the knobs and cannot see a code change: a defect fixed in a container script
moves no knob, so the checkpoint that committed the wrong result still validated. These tests drive the key
computation with real notebook cells and check the three properties that make it usable: a change inside a step's
cone re-keys it, a change outside does not, and prose is not code.
"""
from __future__ import annotations

import hashlib
import json

import pytest

import nbsource


@pytest.fixture(scope="module")
def keying():
    """The key functions as the notebook defines them."""
    import ast
    import re
    env = {"ast": ast, "hashlib": hashlib, "json": json, "re": re}
    return nbsource.load_functions(
        ["executable_content", "step_regions", "module_definitions", "names_read", "container_scripts",
         "code_closure", "step_code_keys"],
        env)


ORDER = ["build", "measure", "report"]
PROVIDES = {"build": ["stage_path"], "measure": ["timings"]}


def cells(script="SCRIPT = 'render(1)'", build_body="stage_path = author(SCRIPT)", measure_body="timings = run(stage_path)"):
    """A miniature notebook: one script constant, one helper, and three guarded steps."""
    return [
        "def author(text):\n    return text.upper()\n",
        "def run(path):\n    return len(path)\n",
        script + "\n",
        f"%%step_checkpoint build only\n{build_body}\n",
        f"%%step_checkpoint measure only\n{measure_body}\n",
        "%%step_checkpoint report only\nprint('done')\n",
    ]


def keys_for(keying, **kwargs):
    keys, detail = keying["step_code_keys"](cells(**kwargs), PROVIDES, ORDER, "manifest-sha")
    return keys, detail


def test_a_key_is_produced_for_every_guarded_step(keying):
    keys, _ = keys_for(keying)
    assert set(keys) == {"build", "measure", "report"}
    assert all(len(k) == 64 for k in keys.values())


def test_a_fix_in_a_step_re_keys_that_step_and_leaves_the_others(keying):
    before, _ = keys_for(keying)
    after, _ = keys_for(keying, build_body="stage_path = author(SCRIPT) + '/fixed'")
    assert after["build"] != before["build"], "the step whose code changed has to re-execute"
    assert after["report"] == before["report"], \
        "a step that neither reads the changed code nor consumes the changed step must not be re-run: that is the whole saving"


def test_a_fix_in_a_container_script_re_keys_the_step_that_runs_it(keying):
    """SWEEP_SCRIPT is a string constant in a cell no guarded region contains, and w92 fixed a defect in it."""
    before, _ = keys_for(keying)
    after, _ = keys_for(keying, script="SCRIPT = 'render(2)'")
    assert after["build"] != before["build"], \
        "the benchmark's script is not in its guarded cells, so keying only on those would leave a fixed defect's wrong result committed"
    assert after["report"] == before["report"], "the reporting step does not read that script"


def test_a_change_upstream_re_keys_what_consumes_it(keying):
    """A step's committed variables were computed from the values its upstream step provided."""
    before, detail = keys_for(keying)
    after, _ = keys_for(keying, build_body="stage_path = author(SCRIPT) + '/fixed'")
    assert after["measure"] != before["measure"], \
        "measure's timings were computed from build's stage_path, so a build that changed makes those timings stale"
    assert detail["measure"]["depends_on_steps"] == ["build"], \
        f"the dependency has to be recorded so a surprising re-run can be read rather than guessed at, got {detail['measure']}"


def test_prose_is_not_code(keying):
    """Correcting a comment or a docstring must not re-run a step: STABLE_CONFIG_HASH learned this the hard way."""
    before, _ = keys_for(keying)
    after, _ = keys_for(keying, build_body="# explain the intent here\nstage_path = author(SCRIPT)  # trailing note")
    assert after == before, "a comment change re-ran a step, which is how hashing knob notes re-executed a probe a resume was meant to skip"


def test_reformatting_is_not_a_code_change(keying):
    before, _ = keys_for(keying)
    after, _ = keys_for(keying, build_body="stage_path = author(\n    SCRIPT,\n)")
    assert after == before, "the key is over executable content, so line breaks and spacing cannot invalidate committed work"


def test_a_docstring_correction_is_not_a_code_change(keying):
    before, _ = keys_for(keying, script="def helper():\n    \"\"\"One sentence.\"\"\"\n    return 1\nSCRIPT = 'x'")
    after, _ = keys_for(keying, script="def helper():\n    \"\"\"A better sentence.\"\"\"\n    return 1\nSCRIPT = 'x'")
    assert after == before, "docstrings are prose about why, and prose cannot change a measurement"


def test_the_input_manifest_is_part_of_every_key(keying):
    """A raw asset whose bytes changed used to satisfy every checkpoint, because the config records paths."""
    a, _ = keying["step_code_keys"](cells(), PROVIDES, ORDER, "manifest-one")
    b, _ = keying["step_code_keys"](cells(), PROVIDES, ORDER, "manifest-two")
    assert all(a[step] != b[step] for step in a), \
        "an input that changed under an unchanged configuration has to invalidate the steps that read it"


def test_a_helper_a_step_calls_is_inside_its_cone(keying):
    before, detail = keys_for(keying)
    changed = cells()
    changed[0] = "def author(text):\n    return text.lower()\n"
    after, _ = keying["step_code_keys"](changed, PROVIDES, ORDER, "manifest-sha")
    assert after["build"] != before["build"], "a step that calls a helper depends on that helper"
    assert "author" in detail["build"]["depends_on_names"]


def test_the_closure_is_transitive(keying):
    """A helper's own helper is still the step's dependency, however deep."""
    base = cells()
    base[0] = "def author(text):\n    return decorate(text)\n"
    base.append("def decorate(text):\n    return '<' + text + '>'\n")
    keys, detail = keying["step_code_keys"](base, PROVIDES, ORDER, "m")
    assert "decorate" in detail["build"]["depends_on_names"], \
        f"the closure stopped at the first hop, so a defect one level down would leave a committed result in place: {detail['build']}"
    deeper = list(base)
    deeper[-1] = "def decorate(text):\n    return '[' + text + ']'\n"
    assert keying["step_code_keys"](deeper, PROVIDES, ORDER, "m")[0]["build"] != keys["build"]


def raw_code_sources():
    """Cell sources exactly as the notebook reads its own file, magic lines included.

    nbsource strips cell magics, and the magic line is what names the step a guarded cell belongs to.
    """
    payload = json.loads(nbsource.NB_PATH.read_text())["cells"]
    return [("".join(c["source"]) if isinstance(c["source"], list) else c["source"])
            for c in payload if c["cell_type"] == "code"]


def test_the_real_notebook_keys_every_guarded_step_to_a_narrow_cone(keying):
    """On the notebook itself: every guarded step is keyed, and no step's cone is the whole notebook."""
    sources = raw_code_sources()
    guarded = set(keying["step_regions"](sources))
    assert len(guarded) >= 20, f"only {len(guarded)} guarded step(s) found, so this test is not reading the notebook's regions"
    keys, detail = keying["step_code_keys"](sources, _provides_from_notebook(), _pipeline_steps_from_notebook(), "manifest")
    assert set(keys) == guarded, \
        f"steps guarded but unkeyed: {sorted(guarded - set(keys))}; keyed but unguarded: {sorted(set(keys) - guarded)}"
    defined = len(keying["module_definitions"](sources))
    widest = max(detail.items(), key=lambda kv: len(kv[1]["depends_on_names"]))
    assert len(widest[1]["depends_on_names"]) < defined, \
        f"step {widest[0]} depends on all {defined} module-level names in the notebook, so nothing could ever be skipped"


def test_a_real_step_is_keyed_to_the_container_script_it_runs(keying):
    """The case that motivated this: w92 fixed a defect inside SWEEP_SCRIPT, which no guarded cell contains."""
    sources = raw_code_sources()
    _, detail = keying["step_code_keys"](sources, _provides_from_notebook(), _pipeline_steps_from_notebook(), "manifest")
    assert "SWEEP_SCRIPT" in detail["render_sweep"]["depends_on_names"], \
        "the benchmark's script has to be inside the benchmark's cone, or a fix to it leaves the committed result in place"
    assert "KIT_APP_SCRIPT" in detail["render_baseline"]["depends_on_names"], \
        "every contained launch goes through kit_app, so a change to it has to re-run the steps that launch"


def test_fixing_one_real_script_does_not_re_key_the_whole_notebook(keying):
    """The saving is real only if a targeted fix leaves most steps alone."""
    sources = raw_code_sources()
    provides, order = _provides_from_notebook(), _pipeline_steps_from_notebook()
    before, _ = keying["step_code_keys"](sources, provides, order, "manifest")
    patched = [src.replace('rt_subframes = int(spec["rt_subframes"])', 'rt_subframes = max(1, int(spec["rt_subframes"]))')
               if "SWEEP_SCRIPT = " in src else src for src in sources]
    assert patched != sources, "the edit this test relies on did not apply, so it proves nothing"
    after, _ = keying["step_code_keys"](patched, provides, order, "manifest")
    moved = {step for step in before if before[step] != after[step]}
    assert "render_sweep" in moved, "the step whose script was edited has to re-run"
    assert len(moved) < len(before) / 2, \
        f"editing one container script re-keyed {len(moved)} of {len(before)} steps, which is close enough to everything that continuing a run would save little"


def _provides_from_notebook():
    import ast
    _, source = nbsource.cell_containing("STEP_CKPT_PROVIDES = {")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "STEP_CKPT_PROVIDES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("the checkpoint contract is not a literal, so no test can read what each step provides")


def _pipeline_steps_from_notebook():
    import ast
    _, source = nbsource.cell_containing("PIPELINE_STEPS = [")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PIPELINE_STEPS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("the step order is not a literal")


def test_the_committed_state_records_the_key_and_the_cone():
    _, source = nbsource.cell_containing("def step_ckpt_commit(name):")
    assert '"code_hash": STEP_CODE_KEYS.get(name)' in source, \
        "a checkpoint that does not record the code it answers to cannot be validated against a later fix"
    assert '"code_depends_on": STEP_CODE_DETAIL.get(name, {})' in source, \
        "recording the cone is what makes a re-run explainable rather than mysterious"


def test_validation_refuses_a_checkpoint_from_before_this_check():
    _, source = nbsource.cell_containing("def step_ckpt_valid(name):")
    assert 'state.get("code_hash") != STEP_CODE_KEYS.get(name)' in source
    assert "predates this check" in source, \
        "a checkpoint with no code key is from an older layer and has to say so, not fail as a mismatch"


def test_the_kernel_cannot_commit_for_code_it_is_not_running():
    """This notebook was twice debugged against a defect already fixed on disk."""
    _, source = nbsource.cell_containing("def step_checkpoint(line, cell):")
    assert "_running in _on_disk" in source, \
        "an interactive kernel executes the copy the editor holds, so a body that is not in the file would commit a key describing code that never ran"
    assert "restart" in source and "Reload" in source, \
        "the assertion has to carry the remedy: this failure is confusing precisely because the file looks correct"
