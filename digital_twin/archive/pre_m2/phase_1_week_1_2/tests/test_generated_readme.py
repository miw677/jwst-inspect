"""The folder README is written by the run, so what it will say is a property of the notebook.

Section 7.5.3 writes `README.md` at the folder root from an f-string in the notebook. That makes the file on
disk an output: hand-editing it survives only until the next run reaches step 24 of 65, which is where the
first attempt at the revision 5 documentation pass was lost. These tests read the template out of the
notebook and assert the statements a member needs to find there, so the next run cannot quietly publish a
README that describes the previous revision.
"""
from __future__ import annotations

import re

import nbsource

README_MARKER = 'readme_text = f"""# Digital Twin Phase 1 Weeks 1 and 2'
LAYOUT_MARKER = "RELEASE_LAYOUT = ["


def readme_template():
    _, source = nbsource.cell_containing(README_MARKER)
    body = source.split(README_MARKER, 1)[1]
    return body.split('"""', 1)[0]


def test_the_readme_is_generated_and_not_maintained_by_hand():
    _, source = nbsource.cell_containing(README_MARKER)
    assert 'atomic_write_text(P1_ROOT / "README.md", readme_text' in source, \
        "the README template must still be the thing that writes README.md; if the write moved, these tests guard nothing"


def test_the_readme_names_the_plan_revision_the_run_selected():
    template = readme_template()
    assert "digital_twin_plan_rev{PLAN_REVISION}.md" in template, \
        "the README must interpolate the revision knob rather than naming a revision literally, or it goes stale on the next re-baseline"
    assert not re.search(r"plan revision [0-4]\b", template), \
        "the README template names a superseded plan revision as a literal"


def test_the_helper_list_names_the_scripts_the_directory_holds():
    template = readme_template()
    for script in ("run_checks.sh", "lod_decimate.py", "notebook_to_pdf.py", "bundle_review.py", "rework/"):
        assert script in template, f"the README's assets list does not mention {script}, which a member is expected to run or read"


def test_the_gpu_section_explains_identity_rather_than_only_count():
    template = readme_template()
    profiles = " ".join(template.split("## GPU Profiles", 1)[1].split("\n## ", 1)[0].split())
    assert "UUID" in profiles, "the GPU section must say that cards are named by UUID; a count is what allowed work onto the wrong device"
    assert "CUDA_VISIBLE_DEVICES" in profiles, "the GPU section must name the mechanism a member would set or check"
    assert "NVML minor 0 and CUDA ordinal 1" in profiles, \
        "the GPU section must state the specific disagreement on this workstation, because the general warning is what everyone already believed they were handling"


def test_the_gpu_section_says_the_check_compares_sets():
    profiles = " ".join(readme_template().split("## GPU Profiles", 1)[1].split("\n## ", 1)[0].split())
    assert "sets, not sizes" in profiles, \
        "the README must record that the profile check compares the allowed cards against the visible cards, not their counts"


def test_the_readme_summarises_what_the_current_revision_changed():
    template = readme_template()
    assert "## What Plan Revision 5 Changed" in template, "a member returning after a week needs the re-baseline summarised in the README"
    section = template.split("## What Plan Revision 5 Changed", 1)[1].split("\n## ", 1)[0]
    for topic in ("Attribution", "render instrument", "Physics", "external render path", "report", "frame"):
        assert topic in section, f"the revision 5 summary does not cover {topic}"


def test_the_revision_summary_states_the_week_three_entry_conditions():
    section = readme_template().split("## What Plan Revision 5 Changed", 1)[1].split("\n## ", 1)[0]
    flowed = " ".join(section.split())
    assert "noise-floor pilot" in flowed, "week 3's sweep has an entry condition and the README must say so"
    assert "off-plane landmarks" in flowed, "the scale study's entry condition is missing from the README"


def test_the_member_line_says_the_two_rows_are_evidence_tier():
    template = readme_template()
    members = template.split("## Next Steps Per Member", 1)[1].split("\n## ", 1)[0]
    assert "evidence tier" in members, \
        "the per-member line must say W1-A and W2-D are evidence tier, or a member reads that their account is holding the release"
    assert "to_review" in members, "the rows are still reported as open until evidence arrives; that has not changed"


def test_the_release_layout_sends_the_reviewer_to_the_bundles():
    _, source = nbsource.cell_containing(LAYOUT_MARKER)
    layout = source.split(LAYOUT_MARKER, 1)[1].split("\n]", 1)[0]
    assert '("bundles/"' in layout, "the release layout lists every directory except the one the reviewer is sent to"
    entry = [line for line in layout.splitlines() if '("bundles/"' in line][0]
    for item in ("slim", "PDF", "sha256"):
        assert item in entry, f"the bundles entry does not mention {item}, which is part of what leaves the workstation"


def test_the_packaging_step_promises_both_pdfs():
    template = readme_template()
    how_to_run = template.split("## How To Run", 1)[1].split("\n## ", 1)[0]
    assert "thin-margin PDFs" in how_to_run, "the packaging step must state that it renders both PDFs, since that is a step a member can notice missing"
    assert "run_checks.sh" in how_to_run, "the static gate belongs in the run instructions, before an allocation is spent"


def test_the_helper_list_names_the_exit_gate_checker():
    """A reviewer who cannot find the checker re-derives its seven conditions by hand from the artifacts."""
    flowed = " ".join(readme_template().split())
    assert "check_exit_gate.py" in flowed, "the generated README does not name the exit-gate checker"
    assert "seven exit conditions" in flowed, \
        "the checker is listed without saying what it checks, which is the part that saves the reviewer the work"


def test_the_scale_plan_states_the_entry_condition_for_a_per_axis_claim():
    _, source = nbsource.cell_containing('frames_md = f"""# Frames & Scale Plan')
    template = source.split('frames_md = f"""', 1)[1].split('"""', 1)[0]
    flowed = " ".join(template.split())
    assert "Entry Condition For A Per-Axis Scale Claim" in template, \
        "the plan week 3 works from does not carry the condition revision 5 put on it"
    assert "off that plane" in flowed and "single plane" in flowed, \
        "the condition does not say why the current landmarks cannot support a per-axis claim"
    assert "descriptively with their error model stated" in flowed, \
        "the plan does not say what the anisotropy test may be used for until the landmarks exist"
