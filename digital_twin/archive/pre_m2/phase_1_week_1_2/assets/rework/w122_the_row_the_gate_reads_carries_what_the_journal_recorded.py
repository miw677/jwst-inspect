"""The row the clean-start bar reads carries what the journal recorded about the launch, including what it started.

w119 taught the launcher to record whether a child starts the Kit application and taught the bar to read it. The
bar kept failing anyway, on the same five children, and the journal was right: the newest row for each of
`convert_script_drill`, `dcgmi_diag_gpu1` and the three encodes says `kit_application` false.

Between the two sits a rebuild. The gate does not judge journal rows; it builds a row of its own from each one,
naming the fields it wants, and `kit_application` was not among them. Every rebuilt row therefore answered the
absent-field default, which is that a child is an application, and the bar judged the encoder exactly as before.
The declaration was recorded, carried across attempts, superseded correctly by w121, and then dropped one line
before it was read.

So the rebuild carries it. The test that missed this asserted the shape of the filter rather than the value it
filters on, which is the difference between checking that a question is asked and checking that it can be
answered; the one added beside this fix takes a journal row through the rebuild and reads the field out the far
side.
"""
from __future__ import annotations

from nbedit import Notebook

GATE_CELL = 'started without going through the experience contract: "'


def _the_rebuilt_row_keeps_the_declaration(nb: Notebook) -> None:
    nb.sub(
        '        "label": _entry["label"], "attempt": _entry.get("attempt", 1), "step": _entry.get("step"),\n'
        '        "governed": bool(_entry.get("governed", _reports)), "exit_code": _entry.get("exit_code"),\n',
        '        "label": _entry["label"], "attempt": _entry.get("attempt", 1), "step": _entry.get("step"),\n'
        '        "governed": bool(_entry.get("governed", _reports)), "exit_code": _entry.get("exit_code"),\n'
        "        # What the launcher recorded this child as starting. The rows below are built rather than passed\n"
        "        # through, so a field the journal carries and this dict does not is a field the bar cannot read: it\n"
        "        # answered the absent-field default and judged the video encoder as an application five times over.\n"
        '        "kit_application": bool(_entry.get("kit_application", True)),\n',
        cell=GATE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_rebuilt_row_keeps_the_declaration(nb)
