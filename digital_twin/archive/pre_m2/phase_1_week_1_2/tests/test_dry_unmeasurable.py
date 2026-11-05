"""A bar the dry gate cannot evaluate is recorded, and only the dry gate may skip it.

The Nsight step refuses to profile against an empty shader cache, because a cold trace measures shader
compilation rather than the renderer. The cache is filled by the baseline launch, lives outside the run tree,
and is keyed by run id, so a replayed baseline leaves it empty: a correct bar that a replay cannot satisfy.
The skip exists for exactly that shape and has to stay that narrow.
"""
from __future__ import annotations

import ast
import json

import nbsource


def build_helper(dry, marker_path, note_sink, current_step="nsys_profile"):
    """The notebook's helper, reconstructed from its own source so the test cannot drift from it."""
    _, cell = nbsource.cell_containing("def dry_unmeasurable(bar, reason):")
    body = cell[cell.index("    def dry_unmeasurable(bar, reason):"):]
    body = body[:body.index("\n    RUN_ROOT.mkdir")]
    body = "\n".join(line[4:] if line.startswith("    ") else line for line in body.splitlines())
    namespace = {"DRY_RUN": dry, "DRY_UNMEASURABLE": [], "json": json,
                 "RUN_ROOT": marker_path.parent, "note": note_sink.append,
                 "globals": lambda: {"CURRENT_STEP": current_step}}
    exec(compile(body, "<dry_unmeasurable>", "exec"), namespace)
    return namespace["dry_unmeasurable"], namespace["DRY_UNMEASURABLE"]


def test_a_real_run_evaluates_every_bar():
    helper, recorded = build_helper(False, nbsource.NB_PATH, [])
    assert helper("any bar at all", "any reason at all") is False
    assert recorded == [], "a real run recorded a skip, so a bar it should have checked was not checked"


def test_a_dry_run_skips_the_bar_and_writes_down_which_one(tmp_path):
    marker = tmp_path / "DRY_RUN.json"
    marker.write_text(json.dumps({"dry_run": True, "donor_run_id": "20260809T000248Z_test"}))
    notes = []
    helper, recorded = build_helper(True, marker, notes)
    assert helper("the profiled launch rides the baseline lane's warmed shader cache",
                  "the cache is filled by the launch this attempt replayed") is True
    written = json.loads(marker.read_text())
    assert written["donor_run_id"] == "20260809T000248Z_test", "the skip overwrote the marker instead of adding to it"
    assert len(written["unevaluated_bars"]) == 1
    row = written["unevaluated_bars"][0]
    assert row["step"] == "nsys_profile", "the record does not say which step could not check its bar"
    assert "shader cache" in row["bar"] and "replayed" in row["reason"]
    assert recorded == written["unevaluated_bars"], "the tree and the run disagree about what was skipped"
    assert notes and "a real run checks it" in notes[0], "the run output does not say the bar is checked elsewhere"


def test_two_skips_both_land(tmp_path):
    marker = tmp_path / "DRY_RUN.json"
    marker.write_text(json.dumps({"dry_run": True}))
    helper, _ = build_helper(True, marker, [])
    helper("first bar", "first reason")
    helper("second bar", "second reason")
    assert [r["bar"] for r in json.loads(marker.read_text())["unevaluated_bars"]] == ["first bar", "second bar"], \
        "a second skipped bar replaces the first instead of joining it"


def test_the_skip_keeps_the_assertion_rather_than_replacing_it():
    """`assert cache_is_warm or dry_unmeasurable(...)` still fails a real run; `if not DRY_RUN:` would not read that way."""
    _, cell = nbsource.cell_containing("the baseline lane's shader cache is missing or empty")
    assert "assert (warm_cache_dir.is_dir() and any(warm_cache_dir.iterdir())) or dry_unmeasurable(" in cell, \
        "the shader cache bar is no longer an assertion with a named exemption"
    assert "warmed cache or the trace is a measurement of shader compilation" in cell, \
        "the real run's message was dropped with the change"


def test_nothing_else_in_the_notebook_branches_on_the_dry_flag():
    """One exemption mechanism, listed in one place. A bare `if DRY_RUN` elsewhere is a bar skipped in silence.

    The flag is matched as the name it is, not as text. Reading another run's DRY_RUN.json marker is the opposite
    of an exemption: the continuation decision reads it to refuse to continue a tree whose container children were
    replayed, and a substring match called that a skipped bar.
    """
    allowed_cells = set()
    for index, source in nbsource.code_cells():
        if "def dry_unmeasurable" in source or "def dry_reseed" in source or "def child_clock" in source:
            allowed_cells.add(index)
    offenders = []
    for index, source in nbsource.code_cells():
        if index in allowed_cells:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.If, ast.IfExp)):
                continue
            names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            if "DRY_RUN" in names:
                offenders.append(f"cell {index}: if {ast.unparse(node.test)}")
    assert not offenders, ("the dry flag steers the notebook outside the replay machinery, so a bar can be skipped "
                           "without appearing in DRY_RUN.json:\n  " + "\n  ".join(offenders))


def test_a_tree_that_launched_nothing_says_so_instead_of_failing_the_kit_bar():
    """The dry gate executed the whole notebook and stopped on a bar whose evidence a replay never produces.

    No application starts in a dry tree and no launch journal is written, so the clean-start bar has nothing to
    read. The exemption has the same shape as the shader-cache one: the assertion survives for a real run, where
    dry_unmeasurable is the constant False and an empty journal still stops the pipeline.
    """
    _, cell = nbsource.cell_containing("no Kit launch of this run went through src/kit_app.py")
    assert "kit_replay_only = not kit_governed_rows and dry_unmeasurable(" in cell, \
        "the clean-start bar is skipped by some other means than the one mechanism, or not skipped at all"
    assert "assert kit_governed_rows or kit_replay_only" in cell, \
        "a real run with an empty journal no longer stops, which is the case the assertion exists for"
    assert "assert len(kit_experiences_used) == 1 or kit_replay_only" in cell, \
        "the one-experience assertion would dereference an empty list in a tree that launched nothing"
    assert 'kit_experience_named = kit_experiences_used[0] if kit_experiences_used else' in cell, \
        "the section still names an experience out of an empty list when nothing started"
    assert 'kit_start_donor = dry_donor_report("kit_start.json")' in cell, \
        "the dry tree does not carry across the donor's own statement of what it measured"
    assert '"evaluated": not kit_replay_only' in cell and "absence of evidence" in cell, \
        "kit_start.json does not say whether its state was measured or merely absent"


def test_the_helper_exists_under_both_modes():
    """The call sites are unguarded on purpose, so a real run has to define the helper too."""
    _, cell = nbsource.cell_containing("def dry_unmeasurable(bar, reason):")
    assert cell.count("def dry_unmeasurable(bar, reason):") == 2, \
        "only one branch defines the helper, so the other raises NameError at the first call site"
    assert "In a real run every bar is evaluated" in cell
