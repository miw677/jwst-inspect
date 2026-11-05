"""A rerun continues the scientific run that shares its frozen configuration, or is a new run.

The decision is made at the configuration freeze, which is the first moment the frozen configuration exists and
the last moment before the run directory is created. These tests load the decision functions out of the notebook
and put run trees in front of them, because the property that matters is which directory a rerun enters and no
amount of reading the cell establishes that.
"""
from __future__ import annotations

import ast
import re
import json
import time

import pytest

import nbsource


HEARTBEAT_NAME = "RUNNING.json"


@pytest.fixture
def decide():
    """The continuation functions as the notebook defines them, with the names they read."""
    from pathlib import Path
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    declared = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "RUN_HEARTBEAT_NAME" for t in node.targets))
    heartbeat_name = declared.value.value
    assert heartbeat_name == HEARTBEAT_NAME, \
        f"the notebook names its heartbeat {heartbeat_name!r} and these tests write {HEARTBEAT_NAME!r}; they would pass against a file nothing reads"
    env = {"json": json, "time": time, "Path": Path, "RUN_HEARTBEAT_NAME": heartbeat_name}
    return nbsource.load_functions(["run_heartbeat_age_s", "continuation_candidates", "choose_run"], env)


def make_run(root, run_id, stable_text, committed=("tex_convert",), heartbeat_age_s=None, dry=False):
    """One run tree as the notebook leaves it: a recorded configuration, committed steps, maybe a heartbeat."""
    run = root / run_id
    (run / "checkpoints").mkdir(parents=True)
    if stable_text is not None:
        (run / "checkpoints" / "step_ckpt_config.yaml").write_text(stable_text)
    for step in committed:
        (run / "checkpoints" / f"step_{step}.json").write_text(json.dumps({"status": "done", "step": step}))
    # The record of every step's code key lives beside the checkpoints and used to match the glob that counts them,
    # which made a run that had committed nothing look like it carried one step of work.
    (run / "checkpoints" / "code_keys.json").write_text(json.dumps({"tex_convert": {"key": "abc"}}))
    if heartbeat_age_s is not None:
        (run / HEARTBEAT_NAME).write_text(json.dumps({"run_id": run_id, "heartbeat_epoch": time.time() - heartbeat_age_s}))
    if dry:
        (run / "DRY_RUN.json").write_text(json.dumps({"donor_run_id": "somewhere_else"}))
    return run


CONFIG_A = "GLOBAL_SEED:\n  value: '50'\n"
CONFIG_B = "GLOBAL_SEED:\n  value: '51'\n"


def test_a_rerun_of_the_same_configuration_continues_that_run(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, committed=("tex_convert", "physics_smoke"))
    run_id, continuing, reason, _ = decide["choose_run"]("auto", tmp_path, CONFIG_A, "20260811T090000Z_full_scientific", 900.0)
    assert continuing and run_id == "20260810T120000Z_full_scientific", \
        "a fixed defect is not a new scientific run: the configuration is the same, so the committed work carries forward"
    assert "2 committed step(s)" in reason, f"the decision has to say what it is carrying forward, got {reason!r}"


def test_a_changed_knob_is_a_different_scientific_run(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, committed=("tex_convert",))
    run_id, continuing, reason, candidates = decide["choose_run"]("auto", tmp_path, CONFIG_B, "20260811T090000Z_full_scientific", 900.0)
    assert not continuing and run_id == "20260811T090000Z_full_scientific", \
        "continuing into a tree measured under other knobs would mix two configurations in one body of evidence"
    assert any("different frozen configuration" in c["verdict"] for c in candidates), \
        "the rejected candidate has to say why it was rejected, or a surprising fresh start can only be guessed at"


def test_the_newest_continuable_run_wins(decide, tmp_path):
    make_run(tmp_path, "20260809T120000Z_full_scientific", CONFIG_A)
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A)
    run_id, continuing, _, _ = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert continuing and run_id == "20260810T120000Z_full_scientific", \
        "the newest run of this configuration is the one carrying the most work; an older one would redo what it already has"


def test_a_run_still_being_written_to_is_not_continued(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, heartbeat_age_s=30.0)
    run_id, continuing, reason, _ = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing and run_id == "fresh", \
        "two attempts committing checkpoints into one tree produce evidence neither of them can be held to"
    assert "in use" in reason, f"the reason has to name the collision it avoided, got {reason!r}"


def test_a_run_whose_heartbeat_has_gone_stale_is_continued(decide, tmp_path):
    """A process the scheduler killed cannot clear its own claim, and a tree nobody can continue is an outage."""
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, heartbeat_age_s=4000.0)
    run_id, continuing, _, _ = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert continuing and run_id == "20260810T120000Z_full_scientific", \
        "the run that left this heartbeat is long gone; refusing forever would make every killed job cost a full recomputation"


def test_a_run_with_no_committed_step_is_not_worth_continuing(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, committed=())
    run_id, continuing, _, candidates = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing and run_id == "fresh", \
        "there is nothing to carry forward from a run that committed no step, and entering its tree would only confuse which attempt wrote what"
    assert any("nothing to carry forward" in c["verdict"] for c in candidates)


def test_an_unresumable_step_is_not_counted_as_carried_work(decide, tmp_path):
    """A step holding a USD prim handle records why it cannot be carried; it did not carry anything."""
    run = make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, committed=())
    (run / "checkpoints" / "step_material_library.json").write_text(json.dumps(
        {"status": "unresumable", "step": "material_library",
         "reason": "overlay_root_prim is a Prim that will not pickle"}))
    _, continuing, _, candidates = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing, \
        "a tree whose only state files say a step could not be carried has nothing to carry forward"
    assert candidates[0]["committed_steps"] == 0, \
        f"an unresumable record was counted as committed work, got {candidates[0]}"


def test_a_dry_execution_is_never_continued(decide, tmp_path):
    """Its container children were replayed from a donor, so none of its steps measured anything."""
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A, dry=True)
    _, continuing, _, candidates = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing, "adopting a replayed step as measured work would put a donor's numbers in this run's evidence"
    assert any("dry execution" in c["verdict"] for c in candidates)


def test_a_run_that_recorded_no_configuration_is_not_continued(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", None)
    _, continuing, _, candidates = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing, "nothing in that tree says what it was measuring, so nothing can establish it is this run"
    assert any("no frozen configuration" in c["verdict"] for c in candidates)


def test_asking_for_a_new_run_always_gets_one(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A)
    run_id, continuing, reason, _ = decide["choose_run"]("new", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing and run_id == "fresh", \
        "an independent repeat of a measurement is the whole reason this choice exists; it cannot be overridden by what happens to be on disk"
    assert "left alone" in reason, f"the decision should say the continuable run was passed over deliberately, got {reason!r}"


def test_naming_a_run_continues_it(decide, tmp_path):
    make_run(tmp_path, "20260809T120000Z_full_scientific", CONFIG_A)
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A)
    run_id, continuing, reason, _ = decide["choose_run"]("20260809T120000Z_full_scientific", tmp_path, CONFIG_A, "fresh", 900.0)
    assert continuing and run_id == "20260809T120000Z_full_scientific", \
        "naming a run is how a specific one is carried further even when a newer one exists"
    assert "named explicitly" in reason


def test_naming_a_run_of_another_configuration_is_refused(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_B)
    with pytest.raises(AssertionError, match="cannot be continued"):
        decide["choose_run"]("20260810T120000Z_full_scientific", tmp_path, CONFIG_A, "fresh", 900.0)


def test_naming_a_run_that_does_not_exist_lists_the_ones_that_do(decide, tmp_path):
    make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A)
    with pytest.raises(AssertionError, match="20260810T120000Z_full_scientific"):
        decide["choose_run"]("20260101T000000Z_full_scientific", tmp_path, CONFIG_A, "fresh", 900.0)


def test_a_tree_with_no_runs_at_all_starts_one(decide, tmp_path):
    run_id, continuing, reason, candidates = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert not continuing and run_id == "fresh" and candidates == []
    assert "no run on disk" in reason


def test_a_heartbeat_that_cannot_be_read_is_treated_as_absent(decide, tmp_path):
    """A half-written heartbeat is not evidence that a run holds the tree."""
    run = make_run(tmp_path, "20260810T120000Z_full_scientific", CONFIG_A)
    (run / HEARTBEAT_NAME).write_text("{not json")
    assert decide["run_heartbeat_age_s"](run) is None
    _, continuing, _, _ = decide["choose_run"]("auto", tmp_path, CONFIG_A, "fresh", 900.0)
    assert continuing, "an unreadable claim is no claim; the alternative is a tree nothing can ever continue"


def test_the_choice_is_a_ratified_knob():
    assert nbsource.knob_default("RUN_CONTINUE") == "auto", \
        "continuing the run a fixed defect belongs to is the common case and has to be the default, or the saving needs remembering to ask for"
    _, node = nbsource.knob_call("RUN_CONTINUE")
    valid = next((kw.value.value for kw in node.keywords if kw.arg == "valid"), "")
    assert valid == "auto|new|<run id>", f"the three forms of the choice have to be stated, got {valid!r}"
    stale = nbsource.knob_default("RUN_CONTINUE_STALE_AFTER_S")
    beat = nbsource.knob_default("RUN_HEARTBEAT_S")
    assert stale > beat * 2, \
        f"a staleness bar of {stale}s against a {beat}s heartbeat would call a healthy run dead during one contained render child"


def test_the_decision_happens_before_the_tree_exists():
    """Deciding after the directory was created would mean having already written into the wrong one."""
    freeze, _ = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    isolation, _ = nbsource.cell_containing("DONOR_ROOT = RUNS_ROOT / DONOR_RUN_ID if DONOR_RUN_ID else None")
    assert freeze < isolation, \
        f"the continuation decision is in cell {freeze} and the run tree is created in cell {isolation}; the decision has to come first"
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    assert "RUN_ID, RESUMING, RUN_CONTINUE_REASON, RUN_CONTINUE_CANDIDATES = choose_run(" in source, \
        "the freeze cell has to be where the run learns its own identity, since that is where the configuration naming it first exists"


def test_no_knob_the_submission_sets_differently_on_a_resume_is_in_the_identity():
    """The failure that made continuation impossible, stated as the property that was missing.

    Both resumes were refused with "a different frozen configuration" against configurations identical in all 612
    knobs. `run_full.sbatch` sets DT_P1_RUN_CONTINUE to `new` for a submission and to the run id when resuming, so
    with RUN_CONTINUE in the hash every resume differed from the run it was resuming in exactly the field that
    said it was resuming it. The tests could not see it because they hand the comparison both texts directly.
    """
    # The resume id verbatim, which is a value the run being resumed never had. DT_P1_RUN_MODE is also derived
    # from that id, by taking its mode suffix, and that reproduces the original's value rather than differing
    # from it, which is the whole reason the mode is derived there instead of trusted from the caller.
    script = (nbsource.P1_ROOT / "run_full.sbatch").read_text()
    varies = {match.group(1) for match in re.finditer(r"export (DT_P1_\w+)=\"\$DT_P1_RESUME_RUN_ID\"", script)}
    assert varies, "the submission no longer sets anything to the resume id verbatim, so this guards nothing"
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    excluded = _excluded_context_knobs(source)
    for name in sorted(varies):
        knob = name[len("DT_P1_"):]
        assert knob in excluded, (
            f"the submission sets {name} from the resume id, so a resume presents a different {knob} from the run "
            f"it resumes. With {knob} inside the frozen identity every continuation is refused for being a "
            "different scientific run, which is what happened")


def test_the_knobs_that_left_the_identity_cannot_move_a_measurement():
    """A knob may leave the hash for one reason: it says how an attempt is made, not what the run measures."""
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    excluded = _excluded_context_knobs(source)
    allowed = {"RUN_ID", "RESUME_RUN_ID", "SLURM_PARENT_JOB", "RUN_CONTINUE", "RUN_END_ON_ERROR",
               "RUN_HEARTBEAT_S", "RUN_CONTINUE_STALE_AFTER_S", "RUN_CONTINUE_REPORT_ROWS"}
    surprising = excluded - allowed
    assert not surprising, (
        f"{sorted(surprising)} left the frozen identity. Every exclusion is a change that will not start a new "
        "scientific run, so each one has to be a knob that cannot change a number this run reports")


def _excluded_context_knobs(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "_context_knob":
            return {element.value for element in node.iter.elts}
    raise AssertionError("the freeze no longer removes any knob from the identity hash")


def test_the_identity_hash_does_not_depend_on_which_run_this_is():
    """Otherwise the hash naming a scientific run would change the moment the run is named, and match nothing."""
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    tree = ast.parse(source)
    excluded = None
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "_context_knob":
            excluded = {e.value for e in node.iter.elts}
    assert excluded and {"RUN_ID", "RESUME_RUN_ID"} <= excluded, \
        f"the identity knobs must stay out of the stable hash, found {excluded}"


def test_a_named_run_id_becomes_the_identity_a_new_run_takes():
    """A submission prints its run id, logs into it and launches an accounting job naming it, all before the
    notebook starts, so the notebook choosing a different one would leave that record describing nothing."""
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    assert "_run_id_was_named = any(_row['knob'] == 'RUN_ID' and _row['source'] == 'env' for _row in _CONFIG_ROWS)" in source, \
        "the freeze has to tell a named identity from a generated one, which is what the config table's source column records"
    assert "_fresh_run_id = RUN_ID if _run_id_was_named else" in source, \
        "a named id has to be the id a new run takes, or the batch script's banner, log and accounting all name a run that does not exist"
    assert "_named_and_present" in source, \
        "naming a run that already exists under this configuration asks for it to be continued, not for a second run of the same name"


def test_the_submission_script_names_the_run_it_continues():
    """Discovery belongs to interactive execution; a submission has to know its identity before the notebook runs."""
    script = (nbsource.P1_ROOT / "run_full.sbatch").read_text()
    assert 'export DT_P1_RUN_CONTINUE="${DT_P1_RUN_CONTINUE:-new}"' in script, \
        "a submission defaults to a new run, because it has already printed and logged the id it generated"
    assert 'export DT_P1_RUN_CONTINUE="$DT_P1_RESUME_RUN_ID"' in script, \
        "naming a run to resume is the batch form of continuing it, and the notebook has to be told that as the choice"
    assert "DT_P1_RESUME_RUN_ID=<run id>" in script, \
        "refusing has to carry the remedy, or the refusal is just an obstacle"
    assert "DT_P1_RUN_CONTINUE" in script.split("DT_P1_HONOURED=")[1].split('"')[1], \
        "the script refuses any DT_P1_ name it does not read, so a variable it now reads has to be in the honoured list"


def test_nothing_still_tells_a_reader_that_resuming_is_explicit():
    """Two debugging sessions on this notebook were spent against defects already fixed on disk, because the
    instructions described an earlier version of the program. Stale prose is not cosmetic here."""
    stale = [
        "resume is explicit via",
        "every execution writes into its own fresh",
        "Resume by setting `DT_P1_RESUME_RUN_ID=<run id>` before the kernel starts",
        "delete only your step's checkpoint file",
    ]
    text = nbsource.notebook_text()
    found = [phrase for phrase in stale if phrase in text]
    assert not found, (
        f"the notebook still tells a reader {found}, which is how it behaved before a rerun continued the run its "
        "configuration names and before a checkpoint answered to the code that produced it")


def test_the_generated_readme_tells_a_member_how_a_rerun_behaves():
    _, source = nbsource.cell_containing("finished steps keep their checkpoints.")
    flowed = " ".join(source.split())
    for phrase in ("Continue a run by running all cells again",
                   "DT_P1_RUN_CONTINUE=new",
                   "keyed to the code that produced it"):
        assert phrase in flowed, \
            f"the README a member reads before running anything does not mention {phrase!r}"


def test_the_config_table_states_the_run_it_actually_entered():
    """The table is built before the decision, and two of its rows carry the identity the decision replaces."""
    _, source = nbsource.cell_containing("STABLE_CONFIG_HASH = hashlib.sha256")
    decision = source.index("RUN_ID, RESUMING, RUN_CONTINUE_REASON")
    rebuilt = source.index("config_df = dframe('config', _CONFIG_ROWS)")
    assert rebuilt > decision, \
        "the config table has to be built after the decision, or it publishes the provisional identity and disagrees with the directory the run writes into"
    assert source.count("CONFIG_HASH = hashlib.sha256(CONFIG_YAML_TEXT.encode()).hexdigest()") == 2, \
        "the identity-bearing hash has to be recomputed once the run knows which run it is"
