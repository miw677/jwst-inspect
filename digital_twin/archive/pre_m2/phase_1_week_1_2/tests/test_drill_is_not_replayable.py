"""The one step a replay cannot stand in for, and what it says instead of failing.

Every other container step wants what its child returned and wrote, both of which a journal holds. The drill
wants a running process: it kills one mid-frame and then damages that child's evidence four ways. Under replay
it reported that checkpointing is broken, which is what "nothing was killed because there was nothing to kill"
looks like from inside the bar.
"""
from __future__ import annotations

import ast

import nbsource

# The donor's drill relaunches, from its journal: one execution, six launches, one surviving sidecar.
DONOR_DRILL_LAUNCHES = 6
TAMPER_CASES = ["corrupt_checkpoint", "missing_output", "config_hash_change", "code_hash_change"]


def drill_cell():
    return nbsource.cell_containing("resume drill never saw a frame checkpoint")[1]


def test_the_live_body_runs_only_when_there_is_something_live():
    cell = drill_cell()
    assert "if drill_donor is not None:" in cell, "the drill has no replay branch"
    body = cell[cell.index("if drill_donor is not None:"):]
    for live in ("os.killpg", "run_capture_lane(0, [drill_job], resume=False", "drill_relaunch("):
        holding = [line for line in body.splitlines() if live in line]
        assert holding, f"{live} is gone from the drill"
        assert all(line.startswith("    ") for line in holding), \
            f"{live} is outside the branch that requires a live process"


def test_the_drill_is_declared_rather_than_skipped_quietly():
    cell = drill_cell()
    assert 'dry_unmeasurable(\n    "the kill-and-resume drill' in cell, \
        "the skip does not go through the helper that records it in DRY_RUN.json"
    reason = cell[cell.index("the drill measures a live process"):cell.index("else None")]
    assert "already exited" in reason and "sidecar" in reason, \
        "the reason does not say why a record cannot be killed nor why the four tamper cases cannot be met"


def test_the_donor_record_says_which_run_measured_it():
    _index, cell = nbsource.cell_containing("def dry_donor_report(name):")
    assert 'payload["replayed_from_donor"] = DONOR_RUN_ID' in cell, \
        "a donor's report would be published under this run's id with nothing saying otherwise"
    assert "note(f\"dry execution: {name} taken whole from donor" in cell, "the substitution is not in the run log"


def test_a_real_run_cannot_reach_for_a_donor():
    _index, cell = nbsource.cell_containing("a real run was asked for the donor's")
    assert "raise AssertionError" in cell, \
        "in a real run the donor path returns something instead of refusing, so a mistake there would publish it"


def test_the_four_tamper_cases_are_still_asserted_where_they_can_be():
    cell = drill_cell()
    for case in TAMPER_CASES:
        assert f'drill_relaunch("{case}"' in cell, f"tamper case {case} is gone rather than guarded"
    assert cell.count("expected exactly") == 1, "the exactness of the tamper expectations was relaxed"


def test_the_cell_still_parses_and_the_branch_covers_the_record():
    """The guard was applied by indenting a block, which is the kind of edit that can leave a cell half-valid."""
    tree = ast.parse(drill_cell())
    guard = next(node for node in tree.body if isinstance(node, ast.If) and "drill_donor" in ast.unparse(node.test))
    assigned = {target.id for node in ast.walk(guard) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)}
    assert "drill_record" in assigned, "drill_record is built outside the branch, so one side of it is undefined"
    after = [node for node in tree.body if node.lineno > guard.end_lineno]
    assert any("resume_drill.json" in ast.unparse(node) for node in after), \
        "the report is written inside a branch rather than after both"
    assert any("step_done('resume_drill'" in ast.unparse(node) for node in after), \
        "the step reports itself finished on only one of the two paths"
    reporting = next(ast.unparse(node) for node in after if "step_done('resume_drill'" in ast.unparse(node))
    assert "kill_code" not in reporting, \
        "the step reports itself with a local of the path that kills a process, which the other path never binds"
