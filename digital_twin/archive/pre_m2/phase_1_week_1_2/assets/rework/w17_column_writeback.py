#!/usr/bin/env python3
"""W17: give the dispatcher the write-back direction it was missing.

`_dispatch_to_host` brings device columns home when a host frame is built from them, which covers building a
table. It does not cover the other direction: a column computed through the array dispatch and then assigned
back into a table that the table dispatch put on the other side. The radiometry fit did exactly that, and the
assignment raised `TypeError: Implicit conversion to a NumPy array is not allowed` six minutes into the step,
after the render it depends on had already succeeded. `dcolumn` is the one line that makes the two dispatches
meet, and it says which way the value moved.
"""
ANCHOR = '''def _dispatch_note(**row):'''

PRIMITIVE = '''def dcolumn(frame, values):
    """One computed array in the form the frame it is about to become a column of can hold.

    The two dispatches are independent by design: dframe() puts a table on the side its row count earns, and
    dbackend() puts an array on the side its element count and operation earn. A column assignment is where the
    two meet, and neither pandas nor cuDF will meet the other halfway. pandas raises TypeError on a device array
    rather than transferring it silently, which is the correct behaviour and the reason this exists; cuDF accepts a
    host array and uploads it, which is not an error but is a transfer worth spelling out at the call site.
    """
    if isinstance(frame, pd.DataFrame):
        return cp.asnumpy(values) if isinstance(values, cp.ndarray) else values
    return cp.asarray(values) if isinstance(values, np.ndarray) else values

assert isinstance(dcolumn(pd.DataFrame({"row": [0, 1]}), cp.zeros(2)), np.ndarray), \\
    "a host frame has to be handed host values, which is the direction that raises rather than transferring silently"

def _dispatch_note(**row):'''

RADIOMETRY_OLD = '''radiometry_df["predicted"] = _predicted
radiometry_df["residual_frac"] = (_measured - _predicted) / cp.maximum(_predicted, 1e-12)'''

RADIOMETRY_NEW = '''# The fit runs on the device because to_cupy() lands there on either backend, and twelve rows put the table on
# the host, so both columns come home through dcolumn() on their way back into it.
radiometry_df["predicted"] = dcolumn(radiometry_df, _predicted)
radiometry_df["residual_frac"] = dcolumn(radiometry_df, (_measured - _predicted) / cp.maximum(_predicted, 1e-12))'''


def apply(nbk):
    nbk.sub(ANCHOR, PRIMITIVE)
    nbk.sub(RADIOMETRY_OLD, RADIOMETRY_NEW)
