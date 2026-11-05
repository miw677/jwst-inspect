"""Every contained launch says whether it starts the Kit application, and the clean-start bar judges those that do.

The gate stopped a run with five "Kit launches started without going through the experience contract". None of the
five is a Kit launch: three are ffmpeg encoding frames Kit had already rendered, one is NVIDIA's diagnostic, one is
a plain interpreter running the texture conversion drill. The journal had one row per contained child and marked
each governed or not by whether it emitted a startup report, which makes "did this go through the contract" and
"was this supposed to" the same question. For an encoder the first has no meaning.

The default is that a child is an application, so a contained step added later has to say otherwise rather than
pass the bar by never being asked.
"""
from __future__ import annotations

import re

import nbsource

# What each of these starts, and why the bar does or does not apply to it.
NOT_APPLICATIONS = {
    "convert_script_drill": "a plain interpreter running the texture conversion drill",
    "dcgmi_diag_gpu": "NVIDIA's own diagnostic",
    "ffmpeg_": "an encoder turning rendered frames into a clip",
}


def launch_sites():
    """Every run_streamed call in the notebook, with its label text and whether it declares a non-application."""
    sites = []
    for index, source in nbsource.code_cells():
        for match in re.finditer(r"run_streamed\((?:[^()]|\([^()]*\))*\)", source, re.S):
            call = match.group(0)
            if call.startswith("run_streamed(cmd, timeout_s"):
                continue  # the definition
            label = re.search(r'label=(f?"[^"]*")', call)
            sites.append((index, label.group(1) if label else "", "kit_application=False" in call))
    return sites


def test_the_launcher_records_what_it_started():
    _, source = nbsource.function_source("run_streamed")
    assert "kit_application=True" in source.split("\n")[0] or "kit_application=True" in source.split("\n")[1], \
        "the launcher does not take the declaration, so the journal cannot carry it"
    assert '"kit_application": bool(kit_application)' in source, \
        "the declaration is taken and never written down, so the gate still cannot tell an encoder from an application"


def test_the_default_is_that_a_child_is_an_application():
    """A step added later must have to say it starts no application, rather than slip past the bar by silence."""
    _, source = nbsource.function_source("run_streamed")
    assert "kit_application=True" in source, \
        "the default is not True, so a new contained step would go unjudged unless someone remembered to ask"


def test_every_launch_that_starts_something_else_says_so():
    declared = {label for _index, label, is_other in launch_sites() if is_other}
    for fragment, what in NOT_APPLICATIONS.items():
        assert any(fragment in label for label in declared), (
            f"no launch site declares the one that starts {what}; the clean-start bar would judge it as an "
            "application that never reported itself")


def test_no_kit_step_accidentally_declares_itself_exempt():
    """The exemption is for children that start no application, not a way past the bar for one that does."""
    exempt = {label for _index, label, is_other in launch_sites() if is_other}
    for label in exempt:
        assert any(fragment in label for fragment in NOT_APPLICATIONS), (
            f"{label} declares that it starts no Kit application. Every such claim has to be one of the kinds this "
            "notebook knows starts something else, or the bar has an exemption in it again")


def test_the_gate_judges_applications_and_counts_the_rest():
    _, cell = nbsource.cell_containing('started without going through the experience contract: "')
    assert 'kit_application_rows = [r for r in kit_current_rows if r.get("kit_application", True)]' in cell, \
        "the gate still judges every contained child as an application"
    assert "kit_current_rows = [kit_latest_by_label[_label]" in cell, \
        ("the journal is an append log across attempts, so a step that re-executed leaves an earlier row beside its "
         "new one; judging both counts one launch twice and judges pre-w119 rows that cannot say what they started")
    assert 'kit_ungoverned_rows = [r for r in kit_application_rows if not r["governed"]]' in cell, \
        "the ungoverned population is still drawn from every child rather than from the applications"


def test_a_row_from_before_the_journal_recorded_this_is_read_as_an_application():
    """The reading that judges it, so an older journal cannot quietly widen the exemption."""
    _, cell = nbsource.cell_containing('started without going through the experience contract: "')
    assert 'r.get("kit_application", True)' in cell, \
        "an older row without the field would be read as exempt, which is the wrong way to be wrong"


def test_the_declaration_survives_the_gate_rebuilding_the_row():
    """The failure the shape-checking tests above missed: recorded, carried, superseded, then dropped on rebuild.

    The gate does not judge journal rows. It builds a row of its own from each one, naming the fields it wants,
    and a field the journal carries that the rebuild does not is a field the bar cannot read. It answered the
    absent-field default and judged the video encoder as an ungoverned application five times over.
    """
    import json
    _, cell = nbsource.cell_containing('started without going through the experience contract: "')
    build = cell[cell.index("kit_launch_rows = []"):cell.index("kit_latest_by_label = {}")]
    scope = {
        "kit_journal_rows": [
            {"label": "ffmpeg_turntable_clean", "attempt": 4, "step": "turntable_media", "exit_code": 0,
             "governed": False, "kit_application": False, "error_records": 0, "fatal_records": 0,
             "warning_records": 0, "tracebacks": 0, "sources": {}, "samples": [], "reports": [], "wall_s": 1.0},
            {"label": "latency_scene_check_model_a_cold_launch", "attempt": 1, "step": "render_baseline",
             "exit_code": 0, "governed": True, "error_records": 0, "fatal_records": 0, "warning_records": 0,
             "tracebacks": 0, "sources": {}, "samples": [], "wall_s": 2.0,
             "reports": [{"tag": "probe", "startup_s": 1.0, "extensions_enabled": 300,
                          "experience": "/x/dt.kit", "optional_missing": []}]},
        ],
        "KIT_ERROR_SOURCE_LIST": [], "Path": __import__("pathlib").Path, "json": json,
    }
    exec(compile(build, "<gate rebuild>", "exec"), scope)
    rebuilt = {row["label"]: row for row in scope["kit_launch_rows"]}
    assert rebuilt["ffmpeg_turntable_clean"]["kit_application"] is False, \
        "the encoder's declaration did not survive the rebuild, so the bar reads it as an application again"
    assert rebuilt["latency_scene_check_model_a_cold_launch"]["kit_application"] is True, \
        "a row that never carried the field has to rebuild as an application, which is the reading that judges it"
    assert rebuilt["latency_scene_check_model_a_cold_launch"]["governed"] is True, \
        "a launch that emitted a startup report has to rebuild as governed"


def test_a_declaration_is_checked_in_both_directions():
    """A declaration is only worth having if a wrong one is caught."""
    _, cell = nbsource.cell_containing('started without going through the experience contract: "')
    assert 'kit_undeclared_rows = [r for r in kit_other_rows if r["governed"]]' in cell, \
        "a child that said it starts no application and then emitted a startup report goes unnoticed"
    assert "assert not kit_undeclared_rows" in cell, \
        "the wrong-declaration case is computed and not asserted on"
