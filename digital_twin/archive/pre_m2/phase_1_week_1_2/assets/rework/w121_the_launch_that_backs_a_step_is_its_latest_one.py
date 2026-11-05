"""The clean-start bar judges the launch each label last made, because that is the launch backing the evidence held now.

The bar failed a continued run with ten ungoverned Kit launches where the same run had shown five. The extra five
are the same five, recorded twice. The launch journal is an append log across attempts, so a step that re-executes
leaves its earlier row in place beside the new one, and the rows written before w119 taught the journal to record
what a child starts have no such field. Read as applications -- which is the safe reading for a row that cannot say
-- they are exactly the encodes, the diagnostic and the conversion drill that w119 exists to stop judging.

The artifact registry has met this and settled it: it is an append log too, and `rehydrate_registry` keeps one row
per path, the newest, because "a path a resumed run has been through several times appears several times" and the
row that counts is the one the most recent attempt wrote. A launch label is the same kind of key. The evidence a
step holds now came from its latest launch, and an earlier attempt's row describes a launch whose outputs have
been overwritten.

So the bar is applied to the newest row per label. A launch that ran once and was never repeated still has exactly
one row and is judged on it, which is the case the bar exists for. A label whose latest row says it starts no
application is not judged, and the check in the other direction still holds it to that: if it emitted a startup
report anyway, it is an application nobody declared.
"""
from __future__ import annotations

from nbedit import Notebook

GATE_CELL = 'started without going through the experience contract: "'


def _the_newest_row_per_label_is_the_one_judged(nb: Notebook) -> None:
    nb.sub(
        "# The bar is about applications. A child that starts none has no extension set, render settings or error\n"
        "# policy to have chosen, and the encodes, the diagnostic and the conversion drill are children of that kind.\n"
        "# Rows from before the journal recorded this are read as applications, which is the reading that judges them.\n"
        'kit_application_rows = [r for r in kit_launch_rows if r.get("kit_application", True)]\n',
        "# One row per label, the newest, before any of this is judged. The journal is an append log across attempts,\n"
        "# so a step that re-executed left its earlier row beside the new one, and the evidence this run holds came\n"
        "# from the later launch. rehydrate_registry settled the same question for artifact rows for the same reason.\n"
        "# A launch that ran once and was never repeated still has exactly one row and is judged on it.\n"
        "kit_latest_by_label = {}\n"
        "for _row in kit_launch_rows:\n"
        "    _held = kit_latest_by_label.get(_row[\"label\"])\n"
        "    if _held is None or (_row.get(\"attempt\", 1), kit_launch_rows.index(_row)) >= (_held.get(\"attempt\", 1), kit_launch_rows.index(_held)):\n"
        "        kit_latest_by_label[_row[\"label\"]] = _row\n"
        "kit_current_rows = [kit_latest_by_label[_label] for _label in sorted(kit_latest_by_label)]\n"
        "kit_superseded = len(kit_launch_rows) - len(kit_current_rows)\n"
        "# The bar is about applications. A child that starts none has no extension set, render settings or error\n"
        "# policy to have chosen, and the encodes, the diagnostic and the conversion drill are children of that kind.\n"
        "# Rows from before the journal recorded this are read as applications, which is the reading that judges them.\n"
        'kit_application_rows = [r for r in kit_current_rows if r.get("kit_application", True)]\n',
        cell=GATE_CELL,
    )
    nb.sub(
        'kit_other_rows = [r for r in kit_launch_rows if not r.get("kit_application", True)]\n',
        'kit_other_rows = [r for r in kit_current_rows if not r.get("kit_application", True)]\n',
        cell=GATE_CELL,
    )


def _the_report_says_how_many_rows_it_set_aside(nb: Notebook) -> None:
    nb.sub(
        "assert not kit_ungoverned_rows, (\n",
        "if kit_superseded:\n"
        "    note(f\"kit launch journal: {len(kit_launch_rows)} row(s) across every attempt of this run, judged as \"\n"
        "         f\"{len(kit_current_rows)} launch(es) by taking the newest row per label; {kit_superseded} row(s) \"\n"
        "         \"describe launches an attempt after them replaced\")\n"
        "assert not kit_ungoverned_rows, (\n",
        cell=GATE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_newest_row_per_label_is_the_one_judged(nb)
    _the_report_says_how_many_rows_it_set_aside(nb)
