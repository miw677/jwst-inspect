#!/usr/bin/env python3
"""W45: the Nsight lane read the previous attempt's export, and three summaries failed without saying so.

The resumed run reached the profiling step, captured cleanly, and died summarising its own capture:

    nsys stats could not summarise cold_persistent.nsys-rep for correlation:
        File is older than input file: .../reports/nsys/cold_persistent.nsys-rep
        Use --force-export=true to update export file.

`nsys stats` does not read a `.nsys-rep` directly. The first summary of a report derives a SQLite export beside
it and every later summary reuses that export, which is the right trade when a report is summarised several
times, as this lane does. What it will not do is refresh an export that is older than its report: it stops and
says so. A resumed run recaptures into the run directory it is resuming, so the report is new and the export is
the previous attempt's, and the lane hit exactly the case the tool refuses.

The flag in the message is not the fix. `--force-export=true` on each call re-exports the trace four times over,
once per summary, to work around a file that should not have been there: the export is a derived file of a
report this attempt has just overwritten. So it is deleted with the report it belongs to, immediately after the
capture is recorded and before anything is summarised, and the four summaries then share one fresh export as
they were meant to.

The failure also exposed which of these calls was checked. Only the correlation call asserted its exit status;
the three `NSYS_STATS_REPORTS` summaries ran first, failed with the same error, and had that error written into
`cold_persistent_<report>.txt` by `atomic_write_text` — a file named like a report, recorded as an artifact,
holding a usage message. The run only stopped when it reached the one call that checks. Each summary now
asserts too, after its output is written, so the text is kept as evidence and the run stops at the first one
that is not a summary.
"""

# The export is a derived file of the report, so it goes when the report is replaced.
CLEAN_OLD = '''    for report_name in [r.strip() for r in NSYS_STATS_REPORTS.split(",") if r.strip()]:'''
CLEAN_NEW = '''    # nsys stats derives a SQLite export beside the report on its first use and reuses it afterwards, but
    # refuses an export older than the report rather than refreshing it. A resumed run recaptures into the run
    # directory it is resuming, so the export here is the previous attempt's and every summary below would
    # stop on it. It is a derived file of a report this attempt has just overwritten, so it is removed with
    # the report rather than re-derived once per summary by --force-export.
    stale_exports = sorted(p for p in nsys_dir.glob("cold_persistent.sqlite*") if p.stat().st_mtime < rep_path.stat().st_mtime)
    for stale in stale_exports:
        stale.unlink()
    if stale_exports:
        note(f"nsys stats: removed {len(stale_exports)} export(s) left by an earlier attempt ({', '.join(p.name for p in stale_exports)}), so the summaries below derive one from this capture")
    for report_name in [r.strip() for r in NSYS_STATS_REPORTS.split(",") if r.strip()]:'''

# The output is written first, so a failed summary is kept as the evidence of what nsys said.
ASSERT_OLD = '''        atomic_write_text(stats_out, stats_proc.stdout + ("\\n" + stats_proc.stderr if stats_proc.returncode != 0 else ""), producer="8.3.9 nsys", note=f"nsys stats {report_name}")'''
ASSERT_NEW = '''        atomic_write_text(stats_out, stats_proc.stdout + ("\\n" + stats_proc.stderr if stats_proc.returncode != 0 else ""), producer="8.3.9 nsys", note=f"nsys stats {report_name}")
        assert stats_proc.returncode == 0, (
            f"nsys stats could not generate the {report_name} summary from {rep_path.name}, so {stats_out.name} holds "
            f"the tool's message rather than a summary: {stats_proc.stderr.strip()[-300:]}")'''


def apply(nbk):
    nbk.sub(CLEAN_OLD, CLEAN_NEW)
    nbk.sub(ASSERT_OLD, ASSERT_NEW)
