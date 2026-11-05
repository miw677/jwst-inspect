"""The decision log records one line per decision, so a second attempt updates its entries instead of repeating them.

The decision log is staged in the run tree, where it survives an attempt, and `append_decisions` appends. The step
that writes it is not checkpointed, so it re-executes whenever a run is resumed, and the first resume this tree ever
performed left E1 through E4 in the file twice. A third attempt would leave them three times.

Nothing caught it at the time. The notebook's own lint takes the first line matching an experiment, so duplicates
read as agreement, and every earlier run measured the log in one attempt. The artifact test is what noticed, by
asserting exactly one entry, and it is right to: a log that ships with the release and repeats each decision once
per attempt is a record of how many times the notebook was run, not of what was decided.

A line is now keyed by the decision it records -- the experiment id and task, which is what the lint, the artifact
test and any reader match on, and which does not move when the date does -- and replaces the line already carrying
that key. Entries an earlier attempt duplicated collapse to one on the next write, so the log repairs itself rather
than needing the run tree cleaned by hand. A decision the current attempt does not re-execute keeps the line the
attempt that measured it wrote, which is the same rule the checkpoints follow.
"""
from __future__ import annotations

from nbedit import Notebook

DECISION_CELL = "def append_decisions(lines):"


def _the_log_replaces_a_decision_rather_than_repeating_it(nb: Notebook) -> None:
    nb.sub(
        'def append_decisions(lines):\n'
        '    """Append decision lines to this run\'s staged decision log atomically."""\n'
        '    current = (RUN_ROOT / "decisions.md").read_text()\n'
        '    atomic_write_text(RUN_ROOT / "decisions.md", current + "\\n".join(lines) + "\\n")\n',
        'def decision_key(line):\n'
        '    """The decision a log line records, independent of the day it was written."""\n'
        '    head = line.split(":", 1)[0]\n'
        '    fields = head.split(None, 2)\n'
        '    return fields[2] if len(fields) > 2 else head\n'
        '\n'
        'def append_decisions(lines):\n'
        '    """Record decision lines in this run\'s staged decision log, one line per decision.\n'
        '\n'
        '    The log survives an attempt and the step that writes it re-executes on a resume, so appending left one\n'
        '    copy of every decision per attempt. A line replaces the line already carrying its key, and a duplicate\n'
        '    an earlier attempt left behind is dropped as the file is rewritten, so the log repairs itself.\n'
        '    """\n'
        '    path = RUN_ROOT / "decisions.md"\n'
        '    incoming = {decision_key(line): line for line in lines}\n'
        '    assert len(incoming) == len(lines), (\n'
        '        f"{len(lines)} decision line(s) carry {len(incoming)} distinct key(s), so two decisions in one write "\n'
        '        "share an id and task and the log cannot hold both")\n'
        '    written, kept = set(), []\n'
        '    for line in path.read_text().splitlines():\n'
        '        key = decision_key(line)\n'
        '        if key not in incoming:\n'
        '            kept.append(line)\n'
        '        elif key not in written:\n'
        '            kept.append(incoming[key])\n'
        '            written.add(key)\n'
        '    kept += [line for key, line in incoming.items() if key not in written]\n'
        '    atomic_write_text(path, "\\n".join(kept) + "\\n")\n',
        cell=DECISION_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_log_replaces_a_decision_rather_than_repeating_it(nb)
