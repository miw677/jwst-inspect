#!/usr/bin/env python3
"""W43: a join between a host frame and a device frame, and a label that made it certain.

The ephemeris loader died on

    TypeError: Can only merge Series or DataFrame objects, a <class 'cudf.core.dataframe.DataFrame'> was passed

joining the sun-centered and earth-centered Horizons tables. The sun table was on the host and the earth table
on the device. Everything before that line worked, which is the interesting part: the notebook deliberately
gives pandas the pieces of the cuDF surface it uses (`to_cupy`, `to_arrow`, `to_pandas`), so a caller never
learns which backend produced a frame, and the loader had already taken norms, diffs and medians through that
surface without noticing. A join is where the pretence has to stop, because it is the first operation with two
frames in it, and one object's method cannot be made to accept the other's type.

Why the two frames were on different backends is a defect of its own, and a sharper one. `dread_csv` measures a
path the first time it sees it and reuses the decision afterwards, keyed on the label it is given. Both reads
were given the same label:

    df = dread_csv("matches[0]", matches[0], ...)

`matches[0]` is the text of the argument expression, not the file. So the sun read was measured and could land
on any of the three parsers, while the earth read matched an already-measured label, skipped measurement
entirely and went to cuDF unconditionally. The two tables could not both be measured, the audit log recorded
one parse for two files, and whether the run survived depended on which parser happened to win the first race.
Each read is now labelled by the file it reads, so each is measured on its own and the log says which is which.

That alone would have made this run pass and left the trap. A join is still a join, and the frames it takes can
be on different backends for honest reasons — the dispatcher's whole purpose is to choose per path, and two
paths may choose differently. So `dmerge` joins the way `dconcat` concatenates: it puts both operands on one
backend first, choosing the one the larger operand is already on, since the smaller one is the cheaper to move,
and it records the move in the dispatch log like every other transfer this notebook makes. Both joins in the
notebook go through it, including the spectral one that has never failed.

`tests/test_dispatch_and_labels.py` gains two bars. Every `dread_csv` label must be distinct, because a shared
label silently disables measurement for every read after the first. And no cell may call `.merge(` on a frame
directly, since the operand types are exactly what the compatibility surface cannot paper over.
"""

DMERGE_OLD = '''def dconcat(path, frames, **kwargs):'''

DMERGE_NEW = '''def dmerge(path, left, right, **kwargs):
    """Join two tables after putting them on one backend, and record the move if one was needed.

    Single-frame methods are backend-agnostic here because pandas is given the pieces of the cuDF surface this
    notebook uses. A join cannot be: it takes two frames, and one object's method will not accept the other's
    type. The dispatcher chooses per path and two paths may legitimately choose differently, so the operands
    are aligned rather than assumed to match. The larger one stays where it is, because moving the smaller is
    the cheaper of the two transfers.
    """
    on_host = {"left": isinstance(left, pd.DataFrame), "right": isinstance(right, pd.DataFrame)}
    operands = {"left": left, "right": right}
    moved, move_s = None, 0.0
    if on_host["left"] != on_host["right"]:
        # The larger operand stays put and the smaller crosses the bus to meet it.
        stay = "left" if len(left) >= len(right) else "right"
        travel = "right" if stay == "left" else "left"
        host = on_host[stay]
        _t = time.perf_counter()
        operands[travel] = operands[travel].to_pandas() if host else cudf.DataFrame.from_pandas(operands[travel])
        move_s = time.perf_counter() - _t
        moved = f"the {travel} operand of {len(operands[travel])} row(s) moved to the {'host' if host else 'device'}, where the {stay} operand of {len(operands[stay])} already was"
    else:
        host = on_host["left"]
    _dispatch_note(path=path, kind="merge", rows=len(left) + len(right), backend="pandas" if host else "cudf",
                   reason=moved or "both operands were already on the same backend",
                   host_s=None, h2d_s=round(move_s, 6) if moved and not host else None,
                   d2h_s=round(move_s, 6) if moved and host else None,
                   speedup=None, measured=False, device_supported=True)
    return operands["left"].merge(operands["right"], **kwargs)


def dconcat(path, frames, **kwargs):'''

# Each read named for the file it reads. The label is the memo key for "already measured", so two reads sharing
# one label means the second is never measured and never logged as its own parse.
READ_OLD = '''    df = dread_csv("matches[0]", matches[0], nrows=EPH_ROWS_LIMIT if EPH_ROWS_LIMIT > 0 else None)'''
READ_NEW = '''    df = dread_csv(f"ephemeris {center}-centered", matches[0], nrows=EPH_ROWS_LIMIT if EPH_ROWS_LIMIT > 0 else None)'''

CROSS_OLD = '''cross = eph_frames["sun"].merge(eph_frames["earth"], on="datetime_jd", suffixes=("_sun", "_earth"))'''
CROSS_NEW = '''cross = dmerge("ephemeris cross-file", eph_frames["sun"], eph_frames["earth"], on="datetime_jd", suffixes=("_sun", "_earth"))'''

SPECTRAL_OLD = '''    merged = merged.merge(extra, on="wl_um", how="outer")'''
SPECTRAL_NEW = '''    merged = dmerge("spectral merge", merged, extra, on="wl_um", how="outer")'''


def apply(nbk):
    nbk.sub(DMERGE_OLD, DMERGE_NEW)
    nbk.sub(READ_OLD, READ_NEW)
    nbk.sub(CROSS_OLD, CROSS_NEW)
    nbk.sub(SPECTRAL_OLD, SPECTRAL_NEW)
