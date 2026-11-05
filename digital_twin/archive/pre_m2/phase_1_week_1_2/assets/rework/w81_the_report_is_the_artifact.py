"""Eight statements in the reports are replaced by the artifacts that were supposed to have produced them.

The measurement layer of the previous run held up under recomputation. The reporting layer did not, and the
failure was always the same shape: prose assembled from the wrong key of the right file, or from a snapshot
taken before the run had finished. Figure counts were quoted from a ledger written five figures early; a
backend total was divided by a kind total to produce "117 of 112 table paths are host tables"; a renderer
median was pooled across two stages in a sentence that itself says medians are never pooled; a sentinel meaning
"the device never wins" was printed on every dispatch row as a measured break-even; an acceptance row quoted a
mid-run cut of the dispatch log; the registry appeared at three sizes with no way to reconcile them; and the
decision log named plan revision 2 for three revisions.

The document lint passed over all of it, because all seven of its checks compared strings to strings. Nothing
in it compared a number in a report against the artifact the number came from. Its own byte counts looked like
an eighth problem and are a ninth: it recorded character counts and called them bytes, so the two reports that
carry non-ASCII text appeared to differ from the files on disk.

This workstream makes the close-out the only place these numbers come from, and teaches the lint the one check
that would have caught any of them: a quantity in report prose, read back and compared against the artifact key
it was sourced from.
"""
from __future__ import annotations

from nbedit import Notebook

DISPATCH_CELL = "def dispatch_accounting():"
DISPATCH_REPORT_CELL = 'dispatch_summary_path = DIR_REPORTS / "backend_dispatch.json"'
DECISIONS_CELL = "D-009 Plan baseline"
CLOSEOUT_CELL = "figures_final = figure_audit(required=REVIEW_REQUIRED_FIG_LIST)"
LINT_CELL = 'TEL.set_phase("14 document lint")'


def _breakeven_is_named_for_what_it_is(nb: Notebook) -> None:
    """A bound nothing crossed and a crossing that was measured stop sharing one word."""
    nb.sub(
        'DISPATCH_TABLE_OPS_WINNING = sum(1 for k, v in DISPATCH_OP_BREAKEVEN.items() if k != "parse_csv" and v is not None)\n',
        'DISPATCH_TABLE_OPS_WINNING = sum(1 for k, v in DISPATCH_OP_BREAKEVEN.items() if k != "parse_csv" and v is not None)\n'
        '# Whether that number is a crossing or a bound. When no table operation wins anywhere on the ladder there is\n'
        '# nothing to measure, and the median above is ten times the top rung: a value the host beats at every size this\n'
        '# run will ever see, which is the right decision and the wrong word for it. The previous run printed "against\n'
        '# the measured 40000000-row break-even" on all 112 table rows of its dispatch log.\n'
        'DISPATCH_TABLE_BREAKEVEN_MEASURED = DISPATCH_TABLE_OPS_WINNING > 0\n'
        'DISPATCH_TABLE_BREAKEVEN_SOURCE = ("measured crossing on {} of the 3 table operations".format(DISPATCH_TABLE_OPS_WINNING)\n'
        '                                   if DISPATCH_TABLE_BREAKEVEN_MEASURED else\n'
        '                                   "sentinel at ten times the {}-row top of the ladder, because no table operation reached the "\n'
        '                                   "{}x margin at any size tested, so there is no crossing to measure and the dispatcher publishes a "\n'
        '                                   "bound the host beats everywhere".format(DISPATCH_LADDER[-1], DISPATCH_MIN_SPEEDUP))\n',
        cell=DISPATCH_CELL)

    nb.sub(
        '                       reason=f"{rows} row(s) against the measured {DISPATCH_TABLE_BREAKEVEN_ROWS}-row break-even"\n',
        '                       reason=f"{rows} row(s) against the {DISPATCH_TABLE_BREAKEVEN_ROWS}-row break-even "\n'
        '                              f"({\'measured\' if DISPATCH_TABLE_BREAKEVEN_MEASURED else \'a sentinel past the ladder, not a measured crossing\'})"\n',
        cell=DISPATCH_CELL)

    nb.sub(
        '        "tables": tables, "measured_tables": measured, "parses": parses, "arrays": arrays,\n'
        '        "device_arrays": [r for r in arrays if r["backend"] == "cupy"],\n'
        '        "backends": collections.Counter(r["backend"] for r in DISPATCH_LOG),\n',
        '        "tables": tables, "measured_tables": measured, "parses": parses, "arrays": arrays,\n'
        '        "device_arrays": [r for r in arrays if r["backend"] == "cupy"],\n'
        '        # A tally of backends over paths of every kind and a tally over tables alone are different quantities.\n'
        '        # Dividing the first by the count of the second is how a report came to say "117 of 112 table paths are\n'
        '        # host tables". Both are kept here, each named for what it counts, and a sentence about tables may only\n'
        '        # use the per-kind one.\n'
        '        "backends": collections.Counter(r["backend"] for r in DISPATCH_LOG),\n'
        '        "backends_by_kind": backends_by_kind,\n'
        '        "table_backends": dict(collections.Counter(r["backend"] for r in tables)),\n'
        '        "paths_total": len(DISPATCH_LOG),\n'
        '        "table_breakeven_measured": DISPATCH_TABLE_BREAKEVEN_MEASURED,\n'
        '        "table_breakeven_source": DISPATCH_TABLE_BREAKEVEN_SOURCE,\n',
        cell=DISPATCH_CELL)

    nb.sub(
        '    largest = max(tables, key=lambda r: r["rows"]) if tables else {"path": "none", "rows": 0}\n',
        '    largest = max(tables, key=lambda r: r["rows"]) if tables else {"path": "none", "rows": 0}\n'
        '    backends_by_kind = {k: dict(collections.Counter(r["backend"] for r in DISPATCH_LOG if r["kind"] == k)) for k in sorted({r["kind"] for r in DISPATCH_LOG})}\n',
        cell=DISPATCH_CELL)


def _one_snapshot_of_the_dispatch_log(nb: Notebook) -> None:
    """The log written to disk and the accounting reported beside it are one moment, and the check says so."""
    nb.sub(
        'dispatch_calibration_df = dframe("dispatch calibration", dispatch_calibration_rows)\n'
        'dispatch_array_df = dframe("dispatch array calibration", dispatch_array_rows)\n'
        'dispatch_log_df = dframe("dispatch log", DISPATCH_LOG)\n'
        'for _name, _frame in (("dispatch_calibration.csv", dispatch_calibration_df), ("dispatch_array_calibration.csv", dispatch_array_df), ("dispatch_log.csv", dispatch_log_df)):\n'
        '    atomic_write_text(DIR_REPORTS / _name, _frame.to_pandas().to_csv(index=False), producer="13.2 backend dispatch")\n'
        '\n'
        '# What the run actually chose, and what the choice was worth, from the same accounting the acceptance rows read.\n'
        'dispatch = dispatch_accounting()\n',
        '# The accounting and the log are taken before anything else in this cell runs, because building a dataframe is\n'
        '# itself a dispatched path: three of them are built below, and summing the log afterwards is how the previous\n'
        '# run published 117 host paths beside a comma-separated log holding 116 rows. One snapshot answers both, and\n'
        '# the assertion below is what keeps them one.\n'
        'dispatch = dispatch_accounting()\n'
        'dispatch_log_snapshot = list(DISPATCH_LOG)\n'
        'dispatch_calibration_df = dframe("dispatch calibration", dispatch_calibration_rows)\n'
        'dispatch_array_df = dframe("dispatch array calibration", dispatch_array_rows)\n'
        'dispatch_log_df = dframe("dispatch log", dispatch_log_snapshot)\n'
        'for _name, _frame in (("dispatch_calibration.csv", dispatch_calibration_df), ("dispatch_array_calibration.csv", dispatch_array_df), ("dispatch_log.csv", dispatch_log_df)):\n'
        '    atomic_write_text(DIR_REPORTS / _name, _frame.to_pandas().to_csv(index=False), producer="13.2 backend dispatch")\n'
        'assert len(dispatch_log_snapshot) == dispatch["paths_total"] == sum(dispatch["backends"].values()), (\n'
        '    f"the dispatch log written to disk holds {len(dispatch_log_snapshot)} path(s), the accounting counted "\n'
        '    f"{dispatch[\'paths_total\']} and the backend tally sums to {sum(dispatch[\'backends\'].values())}; the report and the "\n'
        '    f"log it cites would describe different moments")\n',
        cell=DISPATCH_REPORT_CELL)

    nb.sub(
        '    "backends": dict(dispatch["backends"]),\n'
        '    "paths": {"tables": len(dispatch["tables"]), "measured_tables": len(dispatch["measured_tables"]),\n'
        '              "parses": len(dispatch["parses"]), "arrays": len(dispatch["arrays"])},\n',
        '    "backends": dict(dispatch["backends"]),\n'
        '    "backends_by_kind": dispatch["backends_by_kind"], "table_backends": dispatch["table_backends"],\n'
        '    "paths": {"tables": len(dispatch["tables"]), "measured_tables": len(dispatch["measured_tables"]),\n'
        '              "parses": len(dispatch["parses"]), "arrays": len(dispatch["arrays"]), "all_kinds": dispatch["paths_total"]},\n',
        cell=DISPATCH_REPORT_CELL)

    nb.sub(
        'print(f"backend dispatch: the calibration put the end-to-end cuDF break-even at {DISPATCH_TABLE_BREAKEVEN_ROWS} rows (per operation {DISPATCH_OP_BREAKEVEN}), the CuPy break-even at {DISPATCH_ARRAY_BREAKEVEN} elements by operation, and the CSV parse break-even at {DISPATCH_PARSE_BREAKEVEN_ROWS} rows")\n',
        'print(f"backend dispatch: the end-to-end cuDF table break-even is {DISPATCH_TABLE_BREAKEVEN_ROWS} rows, a {DISPATCH_TABLE_BREAKEVEN_SOURCE} (per operation {DISPATCH_OP_BREAKEVEN}); the CuPy break-even is {DISPATCH_ARRAY_BREAKEVEN} elements by operation and every one of those is a measured crossing; the CSV parse break-even is {DISPATCH_PARSE_BREAKEVEN_ROWS} rows")\n',
        cell=DISPATCH_REPORT_CELL)

    nb.sub(
        'so {dispatch_backend_counts.get(\'pandas\', 0)} went to pandas and {dispatch_backend_counts.get(\'cudf\', 0)} to cuDF;',
        'so {dispatch[\'table_backends\'].get(\'pandas\', 0)} went to pandas and {dispatch[\'table_backends\'].get(\'cudf\', 0)} to cuDF;',
        cell=DISPATCH_REPORT_CELL)

    nb.sub(
        '                 f"which is {DISPATCH_TABLE_BREAKEVEN_ROWS / max(dispatch_largest[\'rows\'], 1):.0f}x short of it, so {dispatch_backend_counts.get(\'pandas\', 0)} of {len(dispatch[\'tables\'])} table paths are host tables and the notebook says so on each one. "\n',
        '                 f"which is {DISPATCH_TABLE_BREAKEVEN_ROWS / max(dispatch_largest[\'rows\'], 1):.0f}x short of it, so {dispatch[\'table_backends\'].get(\'pandas\', 0)} of the {len(dispatch[\'tables\'])} table paths are host tables and the notebook says so on each one "\n'
        '                 f"(counted over tables, not over the {dispatch[\'paths_total\']} dispatched paths of every kind). "\n',
        cell=DISPATCH_REPORT_CELL)


def _the_decision_log_reads_the_baseline_it_ran_against(nb: Notebook) -> None:
    """D-009 stops quoting a revision from memory."""
    nb.sub(
        '- {today} D-009 Plan baseline: digital_twin_plan.md revision 2 (execution records stripped to the run\'s execution report), expected sha256 {PLAN_SHA256_EXPECTED[:16]}, measured state {PLAN_HASH_STATE} this run.\n',
        '- {today} D-009 Plan baseline: {PLAN_PATH.name} revision {PLAN_REVISION} (the published immutable snapshot; execution records live in the run\'s execution report and never in the plan), expected sha256 {PLAN_SHA256_EXPECTED[:16]}, measured state {PLAN_HASH_STATE} this run.\n',
        cell=DECISIONS_CELL)


def _close_out_is_the_only_source(nb: Notebook) -> None:
    """Every count a document publishes is taken once, after the last artifact, and written back to its file."""
    nb.sub(
        'atomic_write_text(DIR_REPORTS / "figure_publication_closeout.json", json.dumps(figures_final, indent=2, default=str),\n'
        '                  producer="14.2 reports", sources=[DIR_REPORTS / "figure_ledger.csv"],\n'
        '                  note="the same audit as the 9.9 bar, re-scored over the complete figure set including the four figures that did not exist yet at the bar")\n',

        'atomic_write_text(DIR_REPORTS / "figure_publication_closeout.json", json.dumps(figures_final, indent=2, default=str),\n'
        '                  producer="14.2 reports", sources=[DIR_REPORTS / "figure_ledger.csv"],\n'
        '                  note="the same audit as the 9.9 bar, re-scored over the complete figure set including the four figures that did not exist yet at the bar")\n'
        '\n'
        '# The ledger, the publication record, the acceptance row, the state graph and the release gate are rewritten\n'
        '# from this audit, because a count taken before the last figure is drawn is a count of something that was never\n'
        '# delivered. The previous run left all five holding the 9.9 snapshot: its reports said 28 figures and 14 vector\n'
        '# companions in one place and listed 33 and 19 in the ledger table three pages later. The mid-run audit stays a\n'
        '# bar and stops being a source.\n'
        'figure_publication_at_bar = figure_publication\n'
        'figure_ledger_closeout_df = dframe("figure ledger at close-out", [{k: v for k, v in row.items() if k != "size_in"} for row in figures_final["rows"]])\n'
        'atomic_write_text(figure_ledger_path, figure_ledger_closeout_df.to_pandas().to_csv(index=False), producer="14.2 reports")\n'
        'atomic_write_text(DIR_REPORTS / "figure_publication.json", json.dumps(figures_final, indent=2, default=str),\n'
        '                  producer="14.2 reports", sources=[figure_ledger_path],\n'
        '                  note="rewritten at close-out over the complete figure set; the 9.9 bar scored an incomplete one and is not a source for any published count")\n'
        '\n'
        '# The same argument applies to the dispatch log, which kept growing after the acceptance rows read it.\n'
        '_closeout_dispatch = dispatch_accounting()\n'
        'closeout_refresh = {\n'
        '    "figures": {"at_the_9_9_bar": figure_publication_at_bar["figures"], "at_close_out": figures_final["figures"],\n'
        '                "vector_at_the_9_9_bar": figure_publication_at_bar["vector"], "vector_at_close_out": figures_final["vector"]},\n'
        '    "dispatch": {"table_paths_at_the_acceptance_cut": len(_acc_dispatch["tables"]),\n'
        '                 "table_paths_at_close_out": len(_closeout_dispatch["tables"]),\n'
        '                 "paths_of_every_kind_at_close_out": _closeout_dispatch["paths_total"],\n'
        '                 "table_backends_at_close_out": _closeout_dispatch["table_backends"]},\n'
        '    "note": ("every figure and dispatch count any document publishes is the close-out one. The mid-run values are "\n'
        '             "kept here so a reader can see how far a snapshot taken before the run ended sits from what shipped"),\n'
        '}\n'
        '\n'
        '# The two acceptance rows and the two state-graph rows that quoted a mid-run cut are re-measured in place, so\n'
        '# acceptance.csv, the state matrix, both reports and the release gate read one set of numbers.\n'
        '_closeout_rows = {r["id"]: r for r in acceptance_rows}\n'
        '_closeout_rows["W2-U"]["measured"] = (\n'
        '    f"{figures_final[\'figures\']} figure(s), {figures_final[\'vector\']} vector companion(s), largest raster "\n'
        '    f"{figures_final[\'megapixels_max\']} MPix, style {figures_final[\'style_sha\']}; {len(media_rows)} media file(s) including a "\n'
        '    f"{len(media_frames)}-frame validation flipbook; missing media {media_missing or \'none\'}; counted at close-out over the "\n'
        '    f"complete set, {figures_final[\'figures\'] - figure_publication_at_bar[\'figures\']} figure(s) more than existed at the 9.9 bar")\n'
        '_closeout_rows["W2-N"]["measured"] = (\n'
        '    f"calibrated in {DISPATCH_CALIBRATION_S}s over {len(DISPATCH_LADDER)} sizes x 4 operations x {DISPATCH_REPEATS} repeats: the "\n'
        '    f"cuDF table break-even of {DISPATCH_TABLE_BREAKEVEN_ROWS} rows is a {DISPATCH_TABLE_BREAKEVEN_SOURCE}, the CuPy break-even of "\n'
        '    f"{DISPATCH_ARRAY_BREAKEVEN_ELEMS} elements is a measured crossing; over the whole run this notebook dispatched "\n'
        '    f"{len(_closeout_dispatch[\'tables\'])} table path(s) (largest {_closeout_dispatch[\'largest_table\'][\'rows\']} rows), "\n'
        '    f"{len(_closeout_dispatch[\'parses\'])} parse(s) and {len(_closeout_dispatch[\'arrays\'])} array path(s), which by kind is "\n'
        '    + "; ".join(f"{_kind} " + ", ".join(f"{_n} {_backend}" for _backend, _n in sorted(_counts.items()))\n'
        '                for _kind, _counts in _closeout_dispatch["backends_by_kind"].items())\n'
        '    + f"; sending the {len(_closeout_dispatch[\'measured_tables\'])} audited tables to the device anyway would have cost "\n'
        '      f"{_closeout_dispatch[\'avoided_s\'] * 1000:.0f} ms of transfer for no work")\n'
        'acceptance_closeout_df = dframe("acceptance at close-out", acceptance_rows)\n'
        'acceptance_closeout_df.to_csv(str(acceptance_csv) + ".tmp", index=False)\n'
        'os.replace(str(acceptance_csv) + ".tmp", acceptance_csv)\n'
        'record_artifact(acceptance_csv, note="acceptance criteria with tiers, rewritten at close-out so the figure and dispatch rows carry the run\'s final counts")\n'
        '\n'
        '_closeout_evidence = {\n'
        '    "figure_publication": (\n'
        '        f"{figures_final[\'figures\']} figure(s) under one style ({figures_final[\'style_sha\']}), {figures_final[\'vector\']} vector "\n'
        '        f"companion(s), largest raster {figures_final[\'megapixels_max\']} MPix against {FIG_MAX_MPIX}; every figure carries the metric "\n'
        '        f"it decides, its bar and its sample count in reports/figure_ledger.csv"),\n'
        '    "backend_dispatch": (\n'
        '        f"cuDF table break-even {DISPATCH_TABLE_BREAKEVEN_ROWS} rows ({DISPATCH_TABLE_BREAKEVEN_SOURCE}) and CuPy break-even "\n'
        '        f"{DISPATCH_ARRAY_BREAKEVEN_ELEMS} elements, measured in this kernel; over the whole run "\n'
        '        f"{_closeout_dispatch[\'table_backends\'].get(\'pandas\', 0)} host and {_closeout_dispatch[\'table_backends\'].get(\'cudf\', 0)} device "\n'
        '        f"table path(s), {len(_closeout_dispatch[\'arrays\'])} array path(s)"),\n'
        '}\n'
        'for _row in STATE_VECTOR:\n'
        '    if _row["state"] in _closeout_evidence:\n'
        '        _row["evidence"] = _closeout_evidence[_row["state"]]\n'
        'for _row in release_gate["required_states"]:\n'
        '    if _row["state"] in _closeout_evidence:\n'
        '        _row["note"] = _closeout_evidence[_row["state"]]\n'
        'release_gate["closeout_refresh"] = closeout_refresh\n'
        'atomic_write_text(release_gate_path, json.dumps(release_gate, indent=2), producer="14.2 reports", sources=[acceptance_csv],\n'
        '                  note="rewritten at close-out so its state evidence carries the run\'s final figure and dispatch counts; package_run.py finalizes it again with the bundle digest")\n'
        'RESULTS["release_gate"] = release_gate\n'
        '\n'
        '# What a warm launch is worth, per stage. Dividing a launch by a median pooled over both stages produced "one\n'
        '# warm launch is worth 107 frames", a number true of neither: the same division is 219 frames on one stage and\n'
        '# 71 on the other. The floor is quoted beside the median because this build\'s frame times sit on rungs about\n'
        '# 0.060s apart, which the sidecar already says makes the median describe the series rather than the cost.\n'
        'launch_amortization = []\n'
        'for _row in sorted(persistent_stats_rows, key=lambda r: r["stage"]):\n'
        '    _floor = next((r["floor_s"] for r in regime_rows\n'
        '                   if r["stage"] == _row["stage"] and r["device_uuid"] == _row["device_uuid"]\n'
        '                   and r["regime"] == f"steady_state_after_{LATENCY_LAUNCH_KINDS[-1]}" and r.get("floor_s") is not None), _row["min_s"])\n'
        '    launch_amortization.append({"stage": _row["stage"], "device": _row["device_name"], "frames": _row["frames"],\n'
        '                                "median_s": _row["median_s"], "floor_s": round(float(_floor), 4),\n'
        '                                "frames_per_warm_launch": round(warm_median_s / max(_row["median_s"], 1e-9))})\n'
        'launch_amortization_prose = "; ".join(\n'
        '    f"{_a[\'median_s\']:.3f}s per frame on {_a[\'stage\']} (floor {_a[\'floor_s\']:.3f}s over {_a[\'frames\']} frames), so one warm "\n'
        '    f"launch buys {_a[\'frames_per_warm_launch\']} frames there"\n'
        '    for _a in launch_amortization)\n'
        '\n'
        '# The registry is three different sizes in this run and the previous report published one of them with no way to\n'
        '# reach the other two. They count different things and all three are true.\n'
        '_journal_lines = [l for l in REGISTRY_PATH.read_text().splitlines() if l.strip()] if REGISTRY_PATH.exists() else []\n'
        'registry_reconciliation = {\n'
        '    "registry_rows": len(ARTIFACT_REGISTRY),\n'
        '    "journal_records": len(_journal_lines),\n'
        '    "journal_paths": len({json.loads(l)["path"] for l in _journal_lines}),\n'
        '    "countable_files": release_gate["registry"]["countable_files"],\n'
        '    "registered": release_gate["registry"]["registered"],\n'
        '}\n'
        'registry_reconciliation["note"] = (\n'
        '    f"the append-only journal records every write, including the rewrites this close-out performs, so it holds "\n'
        '    f"{registry_reconciliation[\'journal_records\']} record(s) over {registry_reconciliation[\'journal_paths\']} distinct path(s); the "\n'
        '    f"in-memory registry keeps the newest row per path, {registry_reconciliation[\'registry_rows\']}; and the coverage figure scores the "\n'
        '    f"{registry_reconciliation[\'countable_files\']} file(s) left in the tree once the volatile globs the release gate names are excluded")\n',
        cell=CLOSEOUT_CELL)


def _the_prose_reads_the_close_out(nb: Notebook) -> None:
    """Three sentences in the review report stop carrying numbers no artifact holds."""
    nb.sub(
        'while the persistent renderer inside that same process costs {persistent_frame_median_s:.3f}s per frame, so one warm launch is worth {startup_overhead_x:.0f} frames of rendering.',
        'while the persistent renderer inside that same process costs {launch_amortization_prose}. Renderer cost is quoted per stage rather than pooled, because the two stages differ by {max(_a["median_s"] for _a in launch_amortization) / max(min(_a["median_s"] for _a in launch_amortization), 1e-9):.1f}x and a median over both describes neither.',
        cell=CLOSEOUT_CELL)

    nb.sub(
        '- Backend choice is measured, not assumed: a calibration in this kernel puts the end-to-end cuDF break-even at {DISPATCH_TABLE_BREAKEVEN_ROWS} rows ({DISPATCH_TABLE_OPS_WINNING} of the 3 table operations win anywhere inside the ladder at all) against a largest table of {dispatch_largest[\'rows\']} rows, so {dispatch_backend_counts.get(\'pandas\', 0)} of {len(dispatch[\'tables\'])} table paths are host tables and each one logs the backend it got and what the alternative would have cost.',
        '- Backend choice is measured, not assumed, and the result is that this workload is not a table workload: {DISPATCH_TABLE_OPS_WINNING} of the 3 table operations win anywhere inside the calibration ladder at all, so the {DISPATCH_TABLE_BREAKEVEN_ROWS}-row table break-even is a {DISPATCH_TABLE_BREAKEVEN_SOURCE} rather than a crossing, against a largest table of {_closeout_dispatch[\'largest_table\'][\'rows\']} rows. {_closeout_dispatch["table_backends"].get("pandas", 0)} of the {len(_closeout_dispatch["tables"])} table paths are host tables and {_closeout_dispatch["table_backends"].get("cudf", 0)} are device tables, counted over tables rather than over the {_closeout_dispatch["paths_total"]} dispatched paths of every kind, and each one logs the backend it got and what the alternative would have cost.',
        cell=CLOSEOUT_CELL)

    nb.sub(
        '- Run isolation: fresh runs/{RUN_ID} staging; {RESULTS[\'deliverables\'][\'registry_rows\']} registry rows with producer, sources, parameter hash, and timestamps; deliverables validated by provenance, never existence.',
        '- Run isolation: fresh runs/{RUN_ID} staging; {registry_reconciliation[\'registry_rows\']} registry rows carrying producer, sources, parameter hash and timestamps, behind {registry_reconciliation[\'journal_records\']} journal records over {registry_reconciliation[\'journal_paths\']} paths, against {registry_reconciliation[\'countable_files\']} countable files in the tree. The three counts differ for stated reasons: {registry_reconciliation[\'note\']}. Deliverables are validated by provenance, never by existence.',
        cell=CLOSEOUT_CELL)


def _the_lint_checks_numbers(nb: Notebook) -> None:
    """The one check none of the seven were, over the bytes that ship."""
    nb.sub(
        '_documents = {\n'
        '    "decisions.md": (RUN_ROOT / "decisions.md").read_text(),\n'
        '    "progress_checklist.md": (RUN_ROOT / "progress_checklist.md").read_text(),\n'
        '    "execution_report.md": execution_report_md,\n'
        '    "review_report.md": review_report_md,\n'
        '    "README.md": (P1_ROOT / "README.md").read_text(),\n',
        '# Read from disk, not from the strings in memory, so the verdict is about the files that ship. They are the same\n'
        '# text and the assertion below proves it each run; the previous run\'s apparent 80-byte gap was this record\n'
        '# reporting a character count under the heading "bytes" for two reports that carry non-ASCII prose.\n'
        '_documents = {\n'
        '    "decisions.md": (RUN_ROOT / "decisions.md").read_text(),\n'
        '    "progress_checklist.md": (RUN_ROOT / "progress_checklist.md").read_text(),\n'
        '    "execution_report.md": (DIR_REPORTS / "execution_report.md").read_text(),\n'
        '    "review_report.md": (DIR_REPORTS / "review_report.md").read_text(),\n'
        '    "README.md": (P1_ROOT / "README.md").read_text(),\n',
        cell=LINT_CELL)

    nb.sub(
        'lint_problems = []\n'
        'for _name, _text in _documents.items():\n',
        'lint_problems = []\n'
        'for _name, _rendered in (("execution_report.md", execution_report_md), ("review_report.md", review_report_md)):\n'
        '    if _documents[_name] != _rendered:\n'
        '        lint_problems.append(f"{_name} on disk is not the text section 14.2 rendered ({len(_documents[_name])} characters against "\n'
        '                             f"{len(_rendered)}), so something rewrote it and this lint would not cover the file that ships")\n'
        'for _name, _text in _documents.items():\n',
        cell=LINT_CELL)

    nb.sub(
        'for _name in ("execution_report.md", "review_report.md", "README.md"):\n',
        'for _name in ("execution_report.md", "review_report.md", "README.md", "decisions.md"):\n',
        cell=LINT_CELL)

    nb.sub(
        '# other than the baseline it was measured against cites a document this run never read; the notebook source is\n'
        '# out of scope here because it legitimately cites the revision that introduced a given rule.\n',
        '# other than the baseline it was measured against cites a document this run never read; the notebook source is\n'
        '# out of scope here because it legitimately cites the revision that introduced a given rule. The decision log is\n'
        '# in scope: its plan-baseline entry named revision 2 for three revisions and this check never read the file.\n',
        cell=LINT_CELL)

    nb.sub(
        'document_lint_state = "documents_consistent" if not lint_problems else "documents_inconsistent"\n',
        '# The check the other seven are not: a quantity in report prose, read back out of the prose and compared against\n'
        '# the artifact key it was sourced from. Every contradiction this lint passed over in the previous run was of\n'
        '# this shape, and none of them was reachable by comparing strings to strings.\n'
        'numeric_claims = [\n'
        '    {"claim": "figures published", "pattern": r"(\\d+) figure\\(s\\)", "expected": figures_final["figures"],\n'
        '     "source": "figure_publication_closeout.json:figures", "documents": ("execution_report.md", "review_report.md")},\n'
        '    {"claim": "vector companions", "pattern": r"(\\d+) vector companion\\(s\\)", "expected": figures_final["vector"],\n'
        '     "source": "figure_publication_closeout.json:vector", "documents": ("execution_report.md", "review_report.md")},\n'
        '    {"claim": "host table paths", "pattern": r"(\\d+) of the \\d+ table paths are host tables",\n'
        '     "expected": _closeout_dispatch["table_backends"].get("pandas", 0),\n'
        '     "source": "backend_dispatch.json:table_backends.pandas", "documents": ("review_report.md",)},\n'
        '    {"claim": "table paths", "pattern": r"\\d+ of the (\\d+) table paths are host tables",\n'
        '     "expected": len(_closeout_dispatch["tables"]), "source": "backend_dispatch.json:paths.tables",\n'
        '     "documents": ("review_report.md",)},\n'
        '    {"claim": "registry rows", "pattern": r"(\\d+) registry rows", "expected": registry_reconciliation["registry_rows"],\n'
        '     "source": "release_gate.json:closeout_refresh, the newest registry row per path", "documents": ("review_report.md",)},\n'
        '    {"claim": "acceptance rows", "pattern": r"(\\d+) acceptance row\\(s\\)", "expected": len(acceptance_rows),\n'
        '     "source": "acceptance_week1_2.csv row count", "documents": ("execution_report.md",)},\n'
        ']\n'
        'numeric_findings = []\n'
        'for _claim in numeric_claims:\n'
        '    for _name in _claim["documents"]:\n'
        '        _found = sorted({int(m) for m in re.findall(_claim["pattern"], _documents[_name])})\n'
        '        numeric_findings.append({"claim": _claim["claim"], "document": _name, "source": _claim["source"],\n'
        '                                 "expected": int(_claim["expected"]), "found": _found})\n'
        '        if not _found:\n'
        '            lint_problems.append(f"{_name} makes no {_claim[\'claim\']} claim, so {_claim[\'source\']} cannot be checked against it "\n'
        '                                 f"and the sentence that carried it has been renamed or removed")\n'
        '        elif _found != [int(_claim["expected"])]:\n'
        '            lint_problems.append(f"{_name} states {_claim[\'claim\']} as {_found} where {_claim[\'source\']} holds {int(_claim[\'expected\'])}")\n'
        '\n'
        'document_lint_state = "documents_consistent" if not lint_problems else "documents_inconsistent"\n',
        cell=LINT_CELL)

    nb.sub(
        '    "documents": {name: {"bytes": len(text), "blocks": _lint_blocks[name], "plan_revision_claims": _revision_claims.get(name, [])} for name, text in _documents.items()},\n',
        '    "documents": {name: {"characters": len(text), "bytes": len(text.encode("utf-8")), "blocks": _lint_blocks[name],\n'
        '                         "plan_revision_claims": _revision_claims.get(name, [])} for name, text in _documents.items()},\n',
        cell=LINT_CELL)

    nb.sub(
        '               "plan revision agrees with the ratified baseline"],\n'
        '    "problems": lint_problems,\n',
        '               "plan revision agrees with the ratified baseline, in the decision log as well as the reports",\n'
        '               "every quantity in numeric_claims equals the artifact key it is sourced from",\n'
        '               "the linted text is the text on disk"],\n'
        '    "numeric_claims": numeric_findings,\n'
        '    "problems": lint_problems,\n',
        cell=LINT_CELL)

    nb.sub(
        'print(f"document lint over {len(_documents)} document(s), {sum(len(t) for t in _documents.values()):,} bytes in {sum(_lint_blocks.values())} blocks: {len(RETIRED_TERM_LIST)} retired term(s) and {len(document_lint_report[\'checks\'])} cross-document check(s), {len(lint_problems)} problem(s)")\n',
        'print(f"document lint over {len(_documents)} document(s) read from disk, {sum(len(t.encode(\'utf-8\')) for t in _documents.values()):,} bytes in {sum(_lint_blocks.values())} blocks: {len(RETIRED_TERM_LIST)} retired term(s), {len(document_lint_report[\'checks\'])} cross-document check(s) and {len(numeric_findings)} numeric claim(s) checked against the artifacts they came from, {len(lint_problems)} problem(s)")\n',
        cell=LINT_CELL)

    nb.sub(
        'the reports cite plan revision {PLAN_REVISION}, and no block in any of them',
        'the reports and the decision log cite plan revision {PLAN_REVISION}, each of the {len(numeric_findings)} numeric claim(s) the reports make equals the artifact it was sourced from, and no block in any of them',
        cell=LINT_CELL)


def apply(nb: Notebook) -> None:
    _breakeven_is_named_for_what_it_is(nb)
    _one_snapshot_of_the_dispatch_log(nb)
    _the_decision_log_reads_the_baseline_it_ran_against(nb)
    _close_out_is_the_only_source(nb)
    _the_prose_reads_the_close_out(nb)
    _the_lint_checks_numbers(nb)
