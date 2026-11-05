"""The terminology and cross-document linter, including a pass over the notebook's own source.

The last check in this file is the one that earns the rest: it runs the notebook's retired-term rule over
every cell of the notebook as it stands, so a sentence describing machinery that no longer exists fails the
test suite before anyone runs a four-hour job to find out. The others pin the rule's behaviour: a retired
term used as current is a problem, the same term inside a block that says it is history is not, and the
required-substring check finds a document that forgot to name its run.
"""
from __future__ import annotations

import pytest

import nbsource


@pytest.fixture(scope="module")
def lint(host_env):
    """The notebook's linter functions with the notebook's own ratified term and marker lists."""
    env = dict(host_env)
    env["RETIRED_TERMS"] = nbsource.knob_default("RETIRED_TERMS")
    env["RETIREMENT_MARKERS"] = nbsource.knob_default("RETIREMENT_MARKERS")
    env["RETIREMENT_NEGATORS"] = nbsource.knob_default("RETIREMENT_NEGATORS")
    env["RETIRED_TERM_LIST"] = [t.strip() for t in env["RETIRED_TERMS"].split(";") if t.strip()]
    env["RETIREMENT_MARKER_LIST"] = [m.strip() for m in env["RETIREMENT_MARKERS"].split(";") if m.strip()]
    env["RETIREMENT_NEGATOR_LIST"] = [n.strip() for n in env["RETIREMENT_NEGATORS"].split(";") if n.strip()]
    return nbsource.load_functions(["retired_term_hits", "document_lint"], env), env


def test_retired_terms_and_markers_are_registered_and_disjoint(lint):
    """Every list must be non-empty and lower case, and a marker must not itself be a retired term."""
    _, env = lint
    terms, markers, negators = env["RETIRED_TERM_LIST"], env["RETIREMENT_MARKER_LIST"], env["RETIREMENT_NEGATOR_LIST"]
    assert len(terms) >= 5 and len(markers) >= 5 and len(negators) >= 3
    assert terms == [t.lower() for t in terms], "terms are matched against lower-cased text, so they must be lower case"
    assert markers == [m.lower() for m in markers]
    assert negators == [n.lower() for n in negators]
    assert not set(terms) & set(markers), "a phrase cannot both retire a term and license it"


def test_a_negated_mention_is_not_a_stale_claim(lint):
    """Saying the machinery is absent is the opposite of claiming it is there."""
    fns, _ = lint
    assert fns["document_lint"]("report.md", "Run in-kernel with no subprocess and no synthetic defect stages.") == []
    assert fns["document_lint"]("report.md", "This bar never used a negative control.") == []
    assert fns["document_lint"]("report.md", "The scenes are real: zero synthetic defect geometry is authored.") == []


def test_the_negation_must_be_in_the_same_sentence(lint):
    """A denial in one sentence does not license a live claim in the next."""
    fns, _ = lint
    problems = fns["document_lint"]("report.md", "No subprocess is used. The synthetic defect stages exit nonzero.")
    assert len(problems) == 1, "a negation in an earlier sentence must not license a later claim"


def test_every_occurrence_in_a_block_is_judged(lint):
    """One licensed mention must not cover an unlicensed one in another sentence of the same block."""
    fns, _ = lint
    problems = fns["document_lint"]("report.md", "There is no negative control here. The negative control exits nonzero.")
    assert len(problems) == 1


def test_a_retired_term_used_as_current_is_a_problem(lint):
    """The plain case: a live sentence about machinery that no longer exists."""
    fns, _ = lint
    problems = fns["document_lint"]("report.md", "The negative control exits nonzero, which proves the check discriminates.")
    assert len(problems) == 1
    assert "negative control" in problems[0]
    assert "report.md" in problems[0]


def test_the_same_term_marked_as_history_is_not_a_problem(lint):
    """The rule is a consistency check, not a ban: history may be discussed, and must be labelled."""
    fns, _ = lint
    text = "The negative control machinery is retired: discrimination evidence is real stages failing real checks."
    assert fns["document_lint"]("report.md", text) == []


def test_the_marker_must_be_in_the_same_block(lint):
    """A retirement notice three paragraphs away does not license a live claim."""
    fns, _ = lint
    text = "Synthetic defect controls are retired.\n\nThe synthetic defect scenes exit nonzero as designed."
    problems = fns["document_lint"]("report.md", text)
    assert len(problems) == 1 and "synthetic defect" in problems[0]


def test_required_and_forbidden_substrings(lint):
    """A generated document that does not name its run cannot be traced to one."""
    fns, _ = lint
    problems = fns["document_lint"]("decisions.md", "A decision with no provenance.",
                                    requires=[("this run's id", "20260101T000000Z_full_scientific")],
                                    forbids=[("a placeholder", "TODO")])
    assert len(problems) == 1 and "does not carry this run's id" in problems[0]
    problems = fns["document_lint"]("decisions.md", "Run 20260101T000000Z_full_scientific. TODO: finish.",
                                    requires=[("this run's id", "20260101T000000Z_full_scientific")],
                                    forbids=[("a placeholder", "TODO")])
    assert len(problems) == 1 and "still carries a placeholder" in problems[0]


def test_the_notebook_source_uses_no_retired_term_as_current(lint):
    """The notebook ships to reviewers as HTML and PDF, so its own prose is held to the rule it enforces."""
    fns, _ = lint
    hits = fns["retired_term_hits"](nbsource.notebook_text(), "notebook source")
    assert not hits, "retired vocabulary used as current in the notebook:\n  " + "\n  ".join(
        f"{h['term']}: ...{h['excerpt']}..." for h in hits)


def test_every_generated_report_template_carries_the_state_matrix():
    """The lint requires every state name in both reports, which only holds if both render from the state vector."""
    _, source = nbsource.cell_containing("review_report_md = f\"\"\"# Digital Twin Phase 1 Technical Review Report")
    assert 'f"- **{s[\'state\']}:** {s[\'value\']} ({s[\'evidence\']})" for s in STATE_VECTOR' in source, \
        "the execution report's state lines must be generated from STATE_VECTOR, not written out"
    assert "state_matrix_table = md_table(" in source and "for row in STATE_VECTOR]" in source, \
        "the review report's state matrix must be typeset as a table generated from STATE_VECTOR"
    assert "{state_matrix_table}" in source and "{open_rows_table}" in source, \
        "page one of the review report carries the state matrix and the open rows, which is what a reviewer opens it for"
    assert "revision 2" not in source, "the reports must cite the ratified plan revision, not a remembered one"


def test_the_review_report_embeds_every_required_figure_by_generated_caption():
    """A caption written beside a figure drifts from it; these are generated from the ledger the figure wrote."""
    _, source = nbsource.cell_containing("review_report_md = f\"\"\"# Digital Twin Phase 1 Technical Review Report")
    assert "def report_figure(name):" in source and "figure_caption(name, f'Figure {len(report_figure_seq)}')" in source, \
        "every embedded figure is numbered and captioned from the ledger row the figure itself wrote"
    assert 'report_missing = [name for name in REVIEW_REQUIRED_FIG_LIST' in source, \
        "the report must be checked against the required figure list rather than trusted to embed it"
    assert "assert not report_absent" in source, "an embedded figure that does not exist on disk is a broken image in the deliverable"
    assert "Figure: landmark residuals" not in source and "Figure: multi-view sensor mosaic" not in source, \
        "hand-written captions are retired: they are what drifted from the figures they described"
