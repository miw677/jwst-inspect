"""A number in a report has to be the number in the artifact it names.

The previous full run measured well and reported badly. Nine statements across the two generated reports
disagreed with the files they were drawn from, and the document linter passed all of them, because every one of
its checks compared a string to another string. These tests hold the two properties that make that class of
defect unreachable: a published count is taken after the last artifact that changes it, and the lint reads the
count back out of the prose and compares it against the artifact key it came from.
"""
from __future__ import annotations

import ast
import collections
import re

import nbsource

CLOSEOUT = "figures_final = figure_audit(required=REVIEW_REQUIRED_FIG_LIST)"
LINT = 'TEL.set_phase("14 document lint")'
DISPATCH = "def dispatch_accounting():"
DISPATCH_REPORT = 'dispatch_summary_path = DIR_REPORTS / "backend_dispatch.json"'


def _closeout():
    return nbsource.cell_containing(CLOSEOUT)[1]


def _lint():
    return nbsource.cell_containing(LINT)[1]


# ------------------------------------------------------------------ the figure counts have one source

def test_the_ledger_and_the_publication_record_are_rewritten_from_the_close_out_audit():
    """The 9.9 bar scores an incomplete set, so it cannot be the source of a published count.

    Four required figures do not exist when that bar runs. The previous run left the ledger CSV, the
    publication JSON, the W2-U acceptance row and both reports quoting it, so the deliverable said 28 figures
    and 14 vector companions in one place and listed 33 and 19 in a table three pages later.
    """
    source = _closeout()
    ledger = source.index("figures_final = figure_audit")
    assert "atomic_write_text(figure_ledger_path" in source[ledger:], \
        "the figure ledger is not rewritten at close-out, so it still holds the count taken before the last figures were drawn"
    assert 'atomic_write_text(DIR_REPORTS / "figure_publication.json"' in source[ledger:], \
        "figure_publication.json is not rewritten at close-out"
    assert "figure_publication_at_bar = figure_publication" in source, \
        "the mid-run audit is not kept under a name of its own, so a reader cannot see how far it sat from what shipped"


def test_the_figure_acceptance_row_is_remeasured_before_the_reports_render():
    """W2-U carries the close-out count, and it does so before the report that quotes it is built."""
    source = _closeout()
    row = source.index('_closeout_rows["W2-U"]["measured"]')
    assert row < source.index("execution_report_md = f"), \
        "the acceptance row is rewritten after the execution report is rendered, so the report still carries the old count"
    measured = source[row:source.index('_closeout_rows["W2-N"]')]
    assert "figures_final['figures']" in measured and "figures_final['vector']" in measured, \
        "the W2-U row does not read the close-out audit"
    assert "figure_publication[" not in measured, "the W2-U row still reads the mid-run audit"


def test_the_state_graph_and_the_release_gate_take_the_same_evidence():
    """One evidence string per state, written into both the graph and the gate, so the two cannot drift."""
    source = _closeout()
    assert "_closeout_evidence = {" in source
    assert 'for _row in STATE_VECTOR:' in source and 'for _row in release_gate["required_states"]:' in source, \
        "the close-out evidence is built but not written into both the state graph and the release gate"
    evidence = source[source.index("_closeout_evidence = {"):source.index("release_gate[\"closeout_refresh\"]")]
    assert "figure_publication" in evidence and "backend_dispatch" in evidence, \
        "the two states whose evidence quoted a mid-run cut are not both refreshed"


def test_the_rewritten_acceptance_csv_and_gate_are_written_to_disk():
    """A row corrected in memory and not on disk is a file that still contradicts the report beside it."""
    source = _closeout()
    tail = source[source.index('_closeout_rows["W2-U"]'):]
    assert "os.replace(str(acceptance_csv)" in tail, "acceptance.csv is not rewritten after the rows are corrected"
    assert "atomic_write_text(release_gate_path" in tail, "release_gate.json is not rewritten after its evidence is corrected"
    assert 'RESULTS["release_gate"] = release_gate' in tail, "results.json still carries the pre-close-out gate"


def test_no_table_is_rebuilt_under_a_name_another_cell_already_binds():
    """The close-out rebuilds two tables that exist earlier, and gives each its own name."""
    source = _closeout()
    for name in ("acceptance_closeout_df", "figure_ledger_closeout_df"):
        assert f"{name} = dframe(" in source, f"the close-out does not build {name}"
    assert "\nacceptance_df = dframe(" not in source and "\nfigure_ledger_df = dframe(" not in source, \
        "the close-out rebinds a table name section 11.3 or 9.9 already owns, so which table it holds depends on execution order"


# ------------------------------------------------------------------ the dispatch counts are one moment

def test_a_backend_tally_over_every_kind_is_not_a_tally_over_tables():
    """"117 of 112 table paths are host tables" was a total over three kinds divided by a count of one."""
    _, source = nbsource.cell_containing(DISPATCH)
    accounting = source[source.index("def dispatch_accounting():"):]
    assert '"table_backends": dict(collections.Counter(r["backend"] for r in tables))' in accounting, \
        "the accounting offers no per-table backend tally, so a sentence about tables has to divide by the wrong denominator"
    assert '"backends_by_kind"' in accounting and '"paths_total"' in accounting, \
        "the accounting does not separate the kinds it counts"


def test_the_report_counts_host_tables_out_of_tables():
    """Both the review report and the section 13.2 observation read the per-kind tally."""
    review = _closeout()
    sentence = next(line for line in review.splitlines() if "table paths are host tables" in line)
    assert "table_backends" in sentence, "the review report still divides a whole-log backend total by the table count"
    assert re.search(r"\{_closeout_dispatch\[\"table_backends\"\]\.get\(\"pandas\", 0\)\} of the \{len\(_closeout_dispatch\[\"tables\"\]\)\}", sentence), \
        "the numerator and the denominator of that sentence do not come from the same accounting"

    _, report = nbsource.cell_containing(DISPATCH_REPORT)
    observation = next(line for line in report.splitlines() if "table paths are host tables" in line)
    assert "table_backends" in observation, "section 13.2's observation still divides the whole-log total by the table count"


def test_the_dispatch_log_on_disk_and_the_accounting_beside_it_are_one_snapshot():
    """Building the three dataframes is itself dispatched, so the accounting has to be taken first."""
    _, report = nbsource.cell_containing(DISPATCH_REPORT)
    assert report.index("dispatch = dispatch_accounting()") < report.index('dframe("dispatch calibration"'), \
        "the accounting is taken after this cell has dispatched three more paths of its own"
    assert 'dframe("dispatch log", dispatch_log_snapshot)' in report, \
        "the log written to disk is the live list rather than the snapshot the accounting counted"
    assert 'assert len(dispatch_log_snapshot) == dispatch["paths_total"] == sum(dispatch["backends"].values())' in report, \
        "nothing holds the written log and the reported accounting to the same length"


def test_the_acceptance_row_reads_the_whole_run_rather_than_the_cut_it_was_written_at():
    """W2-N describes the dispatcher, so it has to be measured after the dispatching stops."""
    source = _closeout()
    assert "_closeout_dispatch = dispatch_accounting()" in source, "the close-out never re-reads the dispatch log"
    row = source[source.index('_closeout_rows["W2-N"]["measured"]'):source.index("acceptance_closeout_df = dframe(")]
    assert "_closeout_dispatch[" in row and "_acc_dispatch[" not in row, \
        "the W2-N row still quotes the accounting as it stood at the acceptance cut"
    assert "backends_by_kind" in row, "the row reports one pooled backend total rather than the per-kind counts"


def test_the_mid_run_and_close_out_cuts_are_both_recorded():
    """Refreshing a number silently would leave a reader unable to tell a correction from a measurement."""
    source = _closeout()
    refresh = source[source.index("closeout_refresh = {"):source.index("# The two acceptance rows")]
    for key in ("at_the_9_9_bar", "at_close_out", "table_paths_at_the_acceptance_cut", "table_paths_at_close_out"):
        assert key in refresh, f"the close-out refresh record does not carry {key}"


# ------------------------------------------------------------------ a break-even that was never crossed

def test_a_sentinel_break_even_is_not_called_measured():
    """The table break-even is ten times the top of the ladder when nothing wins, which is a bound, not a crossing."""
    _, source = nbsource.cell_containing(DISPATCH)
    assert "DISPATCH_TABLE_BREAKEVEN_MEASURED = DISPATCH_TABLE_OPS_WINNING > 0" in source, \
        "nothing in the notebook distinguishes a measured crossing from the past-the-ladder sentinel"
    assert "DISPATCH_TABLE_BREAKEVEN_SOURCE" in source
    reason = next(line for line in source.splitlines() if "row(s) against the" in line and "break-even" in line)
    assert "measured" not in reason, "every dispatch log row still calls the break-even measured, whatever it is"
    assert "DISPATCH_TABLE_BREAKEVEN_MEASURED" in source[source.index(reason):], \
        "the log row does not say which of the two it got"


def test_the_word_the_reports_use_comes_from_that_same_flag():
    """The acceptance row, the state evidence and the review prose all read one description."""
    closeout = _closeout()
    for context in ('_closeout_rows["W2-N"]', "_closeout_evidence = {", "- Backend choice is measured, not assumed"):
        chunk = closeout[closeout.index(context):][:1600]
        assert "DISPATCH_TABLE_BREAKEVEN_SOURCE" in chunk, \
            f"the text after {context[:40]!r} describes the break-even in its own words instead of reading the flag"


# ------------------------------------------------------------------ a median pooled across two stages

def test_launch_amortization_is_per_stage():
    """One warm launch was reported as 107 frames, which was true of neither of the two stages."""
    source = _closeout()
    assert "launch_amortization = []" in source, "the report still divides a launch by a pooled median"
    block = source[source.index("launch_amortization = []"):source.index("launch_amortization_prose = ")]
    assert "for _row in sorted(persistent_stats_rows" in block, "the amortization is not computed per stage"
    assert '"floor_s"' in block, "the floor the sidecar calls the comparable cost is not carried beside the median"
    sentence = next(line for line in source.splitlines() if "persistent renderer inside that same process" in line)
    assert "startup_overhead_x" not in sentence and "persistent_frame_median_s" not in sentence, \
        "the review report still quotes the pooled median and the pooled ratio"
    assert "launch_amortization_prose" in sentence


def test_the_pooled_ratio_is_replaced_by_the_spread_between_the_stages():
    """A reader has to be told the two stages differ, or the per-stage numbers look like noise."""
    sentence = next(line for line in _closeout().splitlines() if "persistent renderer inside that same process" in line)
    assert "quoted per stage" in sentence and "describes neither" in sentence, \
        "the sentence gives per-stage costs without saying why pooling them was wrong"


# ------------------------------------------------------------------ the registry's three sizes

def test_the_three_registry_counts_are_reconciled_rather_than_picked_from():
    source = _closeout()
    block = source[source.index("registry_reconciliation = {"):source.index("registry_reconciliation[\"note\"]")]
    for key in ("registry_rows", "journal_records", "journal_paths", "countable_files"):
        assert f'"{key}"' in block, f"the reconciliation does not carry {key}"
    sentence = next(line for line in source.splitlines() if "Run isolation:" in line)
    assert "registry_reconciliation" in sentence and "RESULTS['deliverables']" not in sentence, \
        "the report still publishes one of the three counts with no way to reach the other two"


# ------------------------------------------------------------------ the plan revision in the decision log

def test_the_decision_log_reads_the_revision_the_run_was_baselined_on():
    _, source = nbsource.cell_containing("D-009 Plan baseline")
    entry = next(line for line in source.splitlines() if "D-009 Plan baseline" in line)
    assert "revision {PLAN_REVISION}" in entry, "the plan baseline entry quotes a revision from memory"
    assert not re.search(r"revision \d", entry), "a literal revision number survives in the plan baseline entry"


def test_the_lint_reads_the_decision_log_for_revision_claims():
    lint = _lint()
    scope = next(line for line in lint.splitlines() if line.startswith('for _name in ("execution_report.md"'))
    assert '"decisions.md"' in scope, \
        "the revision check still skips the one document that carried the wrong revision for three revisions"


# ------------------------------------------------------------------ the lint checks numbers

def test_the_lint_compares_quantities_against_the_artifacts_they_came_from():
    lint = _lint()
    assert "numeric_claims = [" in lint, "the lint has no numeric check, so every one of these contradictions stays reachable"
    block = lint[lint.index("numeric_claims = ["):lint.index("numeric_findings = []")]
    claims = ast.literal_eval(block[block.index("["):block.rindex("]") + 1].replace("figures_final[\"figures\"]", "0")
                              .replace("figures_final[\"vector\"]", "0")
                              .replace('_closeout_dispatch["table_backends"].get("pandas", 0)', "0")
                              .replace('len(_closeout_dispatch["tables"])', "0")
                              .replace('registry_reconciliation["registry_rows"]', "0")
                              .replace("len(acceptance_rows)", "0"))
    covered = {c["claim"] for c in claims}
    assert {"figures published", "vector companions", "host table paths", "table paths", "registry rows"} <= covered, \
        f"the numeric check does not cover the quantities that contradicted their artifacts: {sorted(covered)}"
    for claim in claims:
        assert re.compile(claim["pattern"]).groups == 1, \
            f"the pattern for {claim['claim']!r} does not capture exactly one number"
        assert claim["documents"], f"{claim['claim']!r} is checked in no document"


def test_a_claim_that_no_longer_appears_is_a_problem_rather_than_a_pass():
    """A renamed sentence must fail loudly; a check that silently matches nothing checks nothing."""
    lint = _lint()
    block = lint[lint.index("numeric_findings = []"):lint.index("document_lint_state = ")]
    assert "if not _found:" in block and "lint_problems.append" in block, \
        "a claim the reports no longer make passes silently"
    assert "_found != [int(_claim[\"expected\"])]" in block, \
        "the check accepts a document that states the quantity twice at two different values"


def test_the_numeric_check_runs_over_the_documents_read_from_disk():
    lint = _lint()
    documents = lint[lint.index("_documents = {"):lint.index("_carries_run_id")]
    for name in ("execution_report.md", "review_report.md"):
        assert f'"{name}": (DIR_REPORTS / "{name}").read_text()' in documents, \
            f"{name} is linted from the string in memory rather than from the file that ships"
    assert "if _documents[_name] != _rendered:" in lint, \
        "nothing checks that the file on disk is the text section 14.2 rendered"


def test_the_record_separates_characters_from_bytes():
    """The previous run's apparent byte gap was a character count under a heading that said bytes."""
    lint = _lint()
    entry = lint[lint.index('"documents": {name:'):lint.index('"retired_terms"')]
    assert '"characters": len(text)' in entry and '"bytes": len(text.encode("utf-8"))' in entry, \
        "the lint record still calls a character count a byte count, which is an 80-byte phantom on any report with a non-ASCII character"


def test_the_findings_reach_the_lint_record_and_the_checks_list():
    lint = _lint()
    assert '"numeric_claims": numeric_findings' in lint, "the numeric findings are computed and not published"
    checks = lint[lint.index('"checks": ['):lint.index('"numeric_claims": numeric_findings')]
    assert "every quantity in numeric_claims equals the artifact key it is sourced from" in checks
    assert "the linted text is the text on disk" in checks
    assert "decision log" in checks, "the checks list does not say the revision check now covers the decision log"


def test_the_lint_is_the_last_thing_that_reads_a_document():
    """A verdict that precedes a write is a verdict about something else."""
    lint_index, _ = nbsource.cell_containing(LINT)
    writers = [i for i, source in nbsource.code_cells()
               if i > lint_index and re.search(r'atomic_write_text\(\s*(DIR_REPORTS|RUN_ROOT)\s*/\s*"[^"]+\.md"', source)]
    assert not writers, f"cells {writers} write a document after the lint has already judged the set"


def test_every_document_the_run_writes_is_in_the_linted_set():
    """A document nobody lints is a document that can say anything."""
    lint = _lint()
    linted = set(re.findall(r'"([\w./-]+\.md)":', lint[lint.index("_documents = {"):lint.index("_carries_run_id")]))
    written = set()
    for index, source in nbsource.code_cells():
        if index == nbsource.cell_containing(LINT)[0]:
            continue
        written |= {m for m in re.findall(r'atomic_write_text\((?:DIR_REPORTS|RUN_ROOT) / "([\w.-]+\.md)"', source)}
    assert written <= linted, f"the run writes {sorted(written - linted)} and the lint never reads it"


def test_the_closing_observation_names_the_numeric_check():
    """The paragraph a reader trusts has to say what was verified for them."""
    lint = _lint()
    observation = lint[lint.index("**Observation.** The "):]
    assert "numeric claim(s)" in observation and "equals the artifact it was sourced from" in observation, \
        "the closing observation still describes a lint that only compares strings"
    assert "decision log cite plan revision" in observation


# ------------------------------------------------------------------ nothing published twice under two names

def test_no_published_figure_count_is_read_from_the_mid_run_audit_after_close_out():
    """Once the close-out has run, `figure_publication` is history and only the record may cite it."""
    source = _closeout()
    after = source[source.index("figure_publication_at_bar = figure_publication"):]
    stray = [line.strip() for line in after.splitlines()
             if re.search(r"\bfigure_publication\[", line) and "figure_publication_at_bar" not in line]
    assert not stray, f"the close-out still reads the mid-run audit after replacing it: {stray}"


def test_the_close_out_writes_before_the_reports_read():
    """Order is the whole property here, so it is asserted rather than assumed."""
    source = _closeout()
    for name in ("_closeout_rows", "_closeout_evidence", "launch_amortization_prose", "registry_reconciliation"):
        assert source.index(name) < source.index("execution_report_md = f"), \
            f"{name} is built after the execution report that quotes it"


def test_the_dispatch_accounting_counts_each_kind_once():
    """The per-kind tally is a partition of the log, which is what makes the denominators safe."""
    log = [{"kind": "table", "backend": "pandas"}, {"kind": "table", "backend": "cudf"},
           {"kind": "parse", "backend": "pandas"}, {"kind": "array", "backend": "cupy"},
           {"kind": "array", "backend": "numpy"}]
    by_kind = {k: dict(collections.Counter(r["backend"] for r in log if r["kind"] == k))
               for k in sorted({r["kind"] for r in log})}
    assert sum(sum(v.values()) for v in by_kind.values()) == len(log)
    assert by_kind["table"] == {"pandas": 1, "cudf": 1}
    assert sum(by_kind["table"].values()) == len([r for r in log if r["kind"] == "table"]), \
        "a host-table count and a table count taken this way can never disagree"
