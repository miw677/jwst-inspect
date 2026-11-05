#!/usr/bin/env python3
"""W44: the fast run read the first 2000 rows of a five-year time series and lit the scene from 2023.

The run died in the ephemeris loader on

    the sun direction the validated ephemeris table gives at the hero epoch disagrees with the one the
    lighting model derived from the raw row by 1.13e+00

which is a cross-check between two readers of the same file, and both readers were doing exactly what they were
told. The lighting model (section 7.4) reads the Horizons CSV whole. The validated loader reads it under a
fast-mode row cap, `nrows=EPH_ROWS_LIMIT`, which is 2000 in test mode and 0 in full. The sun table holds 7301
rows at a 6-hour cadence covering 2022-01-01 to 2026-12-31; its first 2000 rows cover 2022-01-01 to
2023-05-15. The hero epoch is 2026-07-27.

So the cap did not thin the table, it truncated the mission. Every consumer of that table performs a
nearest-row lookup, and a nearest-row lookup always answers: asked for 2026-07-27 it returned the last row it
had, 2023-05-15, three years and change away, and reported nothing. The direction it gave was
[+0.579, +0.815, +0.000] against the true [-0.550, +0.835, +0.001], a different quadrant of Earth's orbit, and
the two differ by 1.13 in their largest component, which is the number in the message. The cross-check earned
its place here — it is the only thing in the run that noticed — but it noticed one cell downstream of the
loader and only for the one row the hero epoch asks about. Everything else the truncated table fed took the
same wrong span silently: the cross-file physics check, the parquet artifacts that seed week 7, and the frame
chain's verification at what the record calls "three real ephemeris epochs".

The cap is measured to buy nothing. Parsing both files whole against parsing 2000 rows of each, pandas, warm
page cache: 16.0 ms against 8.0 ms. Eight milliseconds, once, in a run whose next step waits on a renderer.
There is no version of this trade worth a three-year epoch error, and there is no way to keep the cap and be
safe either, because the honest fast-mode thinning of a time series is a stride or a window about the epoch,
and both need the row the cap has already thrown away. So the cap goes: both modes read both files whole, and
the row-total check stops having a test-mode branch that passes anything.

A cap is not the only way to hand this table the wrong span — a re-export with a shorter horizon does it too,
and so does a hero epoch moved past the end of the tables. The loader therefore asks the question directly
before it derives anything: `epoch_offset_hours` measures the distance from the hero epoch to the nearest
tabulated row, and the loader requires it to be inside one cadence step for both files. That is the assumption
every nearest-row lookup in the notebook rests on, stated once where the table is loaded rather than inferred
from a disagreement between two of its consumers.

The lighting model's own read is relabelled while here. It read both files as `dread_csv("csv_path", csv_path)`
inside a per-body function, so the two calls shared one dispatcher label at run time even though the source
holds one call site. That is the W43 defect in the form the W43 test could not see: the label is lexically
unique and still shared by two files. The bar in `tests/test_dispatch_and_labels.py` is widened to require a
label that varies whenever the path does, and `tests/test_ephemeris_window.py` pins the span arithmetic against
the real tables' recorded geometry.
"""

# The cap is gone rather than repaired. A prefix of a time series is a different time span, and the honest
# thinnings (stride, or a window about the epoch) all need the row a prefix has already dropped.
KNOB_OLD = '''EPH_ROWS_LIMIT = knob("EPH_ROWS_LIMIT", moded(0, 2000), int)
'''
KNOB_NEW = ''''''

NOTE_OLD = '''note(f"ephemeris loader: reading both Horizons CSVs from {EPHEMERIS_DIR} into GPU dataframes, validating row totals, unit bands, sun-vector norms, and cadence, then writing parquet artifacts" + (f" (row cap {EPH_ROWS_LIMIT})" if EPH_ROWS_LIMIT > 0 else ""))'''
NOTE_NEW = '''note(f"ephemeris loader: reading both Horizons CSVs from {EPHEMERIS_DIR} into GPU dataframes, validating row totals, unit bands, sun-vector norms, cadence and coverage of the hero epoch, then writing parquet artifacts. Both files are read whole in every mode: they are 7301 rows each and parsing them costs 16ms against 8ms for a 2000-row prefix, and a prefix of a time series is a shorter mission rather than a coarser one")'''

READ_OLD = '''    df = dread_csv(f"ephemeris {center}-centered", matches[0], nrows=EPH_ROWS_LIMIT if EPH_ROWS_LIMIT > 0 else None)'''
READ_NEW = '''    df = dread_csv(f"ephemeris {center}-centered", matches[0])'''

# The coverage bar sits where the tables are loaded, ahead of everything derived from them.
COVERAGE_OLD = '''rows_total = sum(len(df) for df in eph_frames.values())
'''
COVERAGE_NEW = '''rows_total = sum(len(df) for df in eph_frames.values())

def epoch_offset_hours(table, epoch_jd):
    """Hours from an epoch to the nearest row of a Horizons table.

    Every use of these tables in this notebook is a nearest-row lookup, and a nearest-row lookup always
    answers. What it answers is the closest row the table happens to hold, so a table that does not reach the
    epoch returns an end row and reports nothing wrong with it. This is the number that says whether the
    answer is a sample of the epoch or the edge of the file.
    """
    return float((table["datetime_jd"] - epoch_jd).abs().min()) * 24.0

hero_epoch_jd = dt.datetime.strptime(HERO_EPOCH, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp() / 86400.0 + 2440587.5
for center, df in eph_frames.items():
    _off_h = epoch_offset_hours(df, hero_epoch_jd)
    assert _off_h <= EPH_STEP_HOURS, (
        f"the {center}-centered ephemeris spans {df['datetime_str'].iloc[0]} to {df['datetime_str'].iloc[-1]} and its "
        f"nearest row to the hero epoch {HERO_EPOCH} is {_off_h:.1f}h away, against the {EPH_STEP_HOURS}h cadence the file "
        f"is tabulated at. Every lookup below is a nearest-row lookup and each one would answer from the wrong part of "
        f"the mission without saying so, which is what a row cap on this table did: the first 2000 of 7301 rows are a "
        f"table that ends in 2023")
'''

ROWS_CHECK_OLD = '''    {"check": "total state vectors", "measured": str(rows_total), "expected": str(EPH_EXPECTED_TOTAL) if EPH_ROWS_LIMIT == 0 else f"subset of {EPH_EXPECTED_TOTAL} (test mode)", "ok": rows_total == EPH_EXPECTED_TOTAL if EPH_ROWS_LIMIT == 0 else True},'''
ROWS_CHECK_NEW = '''    {"check": "total state vectors", "measured": str(rows_total), "expected": str(EPH_EXPECTED_TOTAL), "ok": rows_total == EPH_EXPECTED_TOTAL},
    {"check": "hero epoch inside both tables (hours to nearest row)", "measured": ", ".join(f"{c} {epoch_offset_hours(f, hero_epoch_jd):.1f}" for c, f in eph_frames.items()), "expected": f"within the {EPH_STEP_HOURS}h cadence", "ok": all(epoch_offset_hours(f, hero_epoch_jd) <= EPH_STEP_HOURS for f in eph_frames.values())},'''

# hero_epoch_jd now comes from the coverage bar above, which needs it before anything is derived.
HERO_JD_OLD = '''hero_epoch_jd = dt.datetime.strptime(HERO_EPOCH, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp() / 86400.0 + 2440587.5
epoch_idx = int('''
HERO_JD_NEW = '''epoch_idx = int('''

# The W43 defect in the form its test could not see: one call site, two files, one label.
LIGHTING_READ_OLD = '''    table = dread_csv("csv_path", csv_path, usecols=["datetime_jd", "datetime_str", "x", "y", "z", "range"])'''
LIGHTING_READ_NEW = '''    table = dread_csv(f"{body} vectors for the lighting epoch", csv_path, usecols=["datetime_jd", "datetime_str", "x", "y", "z", "range"])'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(NOTE_OLD, NOTE_NEW)
    nbk.sub(READ_OLD, READ_NEW)
    nbk.sub(COVERAGE_OLD, COVERAGE_NEW)
    nbk.sub(ROWS_CHECK_OLD, ROWS_CHECK_NEW)
    nbk.sub(HERO_JD_OLD, HERO_JD_NEW)
    nbk.sub(LIGHTING_READ_OLD, LIGHTING_READ_NEW)
