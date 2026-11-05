"""A child's Python traceback is counted even when Kit prints it inside one of its own log records.

The sweep child died on a `NameError` and the launch summary said `15 error and 0 fatal record(s) and 0
traceback(s)`. The traceback was in the output, five lines of it. Kit routes the child's stderr through its own
logger, so what arrived was

    2026-...Z [24,863ms] [Error] [omni.kit.app._impl] [py stderr]: Traceback (most recent call last):

and the scanner tested `line.lstrip().startswith("Traceback")`, which is true only for a traceback printed
straight to the pipe. Every line of it was counted as a generic error record instead, and `KIT_TRACEBACKS_MAX`
is zero, so the one bar that would have failed the launch for the right reason never saw its input. The step
failed a minute later on the blocks that were missing, which says a child produced nothing and not why.

The marker is now looked for anywhere in the line. A traceback that Kit wrapped is still a traceback, and the
process that emitted it did not finish what it was asked to do -- whatever it then chose to exit with.
"""
from __future__ import annotations

from nbedit import Notebook

SCAN_CELL = "def kit_scan_line(ledger, line):"


def _the_marker_is_found_wherever_it_sits(nb: Notebook) -> None:
    nb.sub(
        '    if line.lstrip().startswith("Traceback (most recent call last)"):\n'
        '        ledger["tracebacks"] += 1\n'
        "        return\n",
        "    # Anywhere in the line, not only at its start: a child's stderr reaches this scanner through Kit's own\n"
        "    # logger, which prefixes every line with a timestamp, a severity and `[py stderr]:`. Matching only the\n"
        "    # start counted a five-line traceback as five unattributed error records and let the ceiling on\n"
        "    # tracebacks, which is zero, pass a launch that had crashed.\n"
        '    if "Traceback (most recent call last)" in line:\n'
        '        ledger["tracebacks"] += 1\n'
        "        return\n",
        cell=SCAN_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_marker_is_found_wherever_it_sits(nb)
