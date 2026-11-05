#!/usr/bin/env python3
"""Re-apply the acceptance-abort fix to phase1_weeks1_2.ipynb in place, preserving outputs.

Two source edits, anchored by text (not cell index), both idempotent:
  1. Knob default: ACCEPTANCE_ABORT_ON_HARD_FAIL defaults to a real bool False
     (knob() records defaults uncast, so the old string default "0" evaluated
     truthy and armed the 11.4 abort even when the knob was off).
  2. Guard coercion in 11.4: normalize bool or string uniformly so the abort
     fires only when explicitly enabled.

Exists because an open JupyterLab session autosaves its in-browser cell source
over on-disk edits; run this after closing the session if the fix was clobbered.
Usage: python assets/fix_acceptance_abort.py
"""

from pathlib import Path

import nbformat

NB = Path(__file__).resolve().parent.parent / "phase1_weeks1_2.ipynb"

EDITS = [
    (
        'ACCEPTANCE_ABORT_ON_HARD_FAIL = knob("ACCEPTANCE_ABORT_ON_HARD_FAIL", "0", as_bool, source_note="when off (default), release-tier acceptance fails and pending member reviews are recorded and keep the release gate closed, but the notebook continues through packaging so an unfinished human-review lane cannot abort a full technical run; set to 1 only for the final release cut")',
        'ACCEPTANCE_ABORT_ON_HARD_FAIL = knob("ACCEPTANCE_ABORT_ON_HARD_FAIL", False, as_bool, source_note="when off (default), release-tier acceptance fails and pending member reviews are recorded and keep the release gate closed, but the notebook continues through packaging so an unfinished human-review lane cannot abort a full technical run; set to 1 only for the final release cut. The default is a real bool because knob() records defaults uncast: the old string default \\"0\\" evaluated truthy and armed the abort even when the knob was off")',
    ),
    (
        'acceptance_abort_on_hard_fail = globals().get("ACCEPTANCE_ABORT_ON_HARD_FAIL")\n'
        'if acceptance_abort_on_hard_fail is None:\n'
        '    acceptance_abort_on_hard_fail = str(os.environ.get("DT_P1_ACCEPTANCE_ABORT_ON_HARD_FAIL", "0")).strip().lower() in ("1", "true", "yes", "on")',
        'acceptance_abort_on_hard_fail = globals().get("ACCEPTANCE_ABORT_ON_HARD_FAIL")\n'
        'if acceptance_abort_on_hard_fail is None:\n'
        '    acceptance_abort_on_hard_fail = os.environ.get("DT_P1_ACCEPTANCE_ABORT_ON_HARD_FAIL", "0")\n'
        '# Total coercion, bool or string alike: knob() records defaults uncast, so a string "0" used to arrive here truthy and abort a full run with the knob off. The abort now fires only when explicitly enabled.\n'
        'acceptance_abort_on_hard_fail = str(acceptance_abort_on_hard_fail).strip().lower() in ("1", "true", "yes", "on")',
    ),
]


def main():
    nb = nbformat.read(NB, as_version=4)
    applied, present = 0, 0
    for old, new in EDITS:
        hits = [c for c in nb.cells if c.cell_type == "code" and old in c.source]
        already = [c for c in nb.cells if c.cell_type == "code" and new in c.source]
        assert len(hits) + len(already) == 1, (
            f"anchor matched {len(hits)} stale and {len(already)} fixed cell(s); "
            "the notebook drifted, fix by hand"
        )
        if hits:
            hits[0].source = hits[0].source.replace(old, new)
            applied += 1
        else:
            present += 1
    if applied:
        nbformat.write(nb, NB)
    print(f"acceptance-abort fix: {applied} edit(s) applied, {present} already present; outputs untouched ({NB})")


if __name__ == "__main__":
    main()
