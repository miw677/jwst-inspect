"""The perception-gated dwell rule: one image's predicted class pixels in, one dwell decision out.

Pure and standard-library only, so the R2P harness can hold it to an import whitelist and replay every recorded
decision independently. The only memory is the streak of consecutive dwell decisions, which comes from earlier images
of the same episode; the rule never reads phase, state, coverage or any truth value. The caller applies a decision
to the Scripted law only where the environment's own INSPECT flag is set (override below).

The streak counts dwell decisions, not dwells that held: a dwell decided in a shadow arm, on an aborted row or at a
capture outside INSPECT (approach, abort, return, hover) advances it, so with the default cap of one the next rich
capture is forced to proceed even if it falls in INSPECT. A decision holds until the next capture whatever phase it
was decided in: an enforced dwell decided outside INSPECT changes no command on rows the environment does not
inspect, and it overrides every row the environment inspects before the next capture, so a dwell decided at a hold
capture acts on the INSPECT rows that follow it. The rule takes no phase input by design, which keeps it free of
truth; the R2P harness's gate report counts the dwells decided outside INSPECT and the rows they override.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

DWELL = "dwell"
PROCEED = "proceed"
PROCEED_FORCED = "proceed_forced"
DECISIONS = (DWELL, PROCEED, PROCEED_FORCED)


def target_fraction(class_px: Sequence[int], class_table: Mapping[str, int], families: Sequence[str]) -> float:
    """Return the target families' pixels over all pixels, as one division of two integer sums."""
    counts = [int(value) for value in class_px]
    if any(value < 0 for value in counts):
        raise ValueError(f"class pixel counts must be non-negative, got {counts}")
    total = sum(counts)
    if total <= 0:
        raise ValueError(f"class pixel counts sum to {total}; a mask holds at least one pixel")
    unknown = [name for name in families if name not in class_table]
    if unknown:
        raise ValueError(f"target families {unknown} are not in the class table {sorted(class_table)}")
    ids = sorted({int(class_table[name]) for name in families})
    if ids and ids[-1] >= len(counts):
        raise ValueError(f"class id {ids[-1]} is outside the {len(counts)} pixel counts")
    return float(sum(counts[index] for index in ids)) / float(total)


def gate_decision(fraction: float, theta: float, streak: int, max_streak: int) -> tuple[str, int]:
    """Return (decision, streak after): dwell on a rich view until max_streak consecutive dwells force a proceed."""
    if not (math.isfinite(fraction) and math.isfinite(theta)):
        raise ValueError(f"fraction {fraction!r} and theta {theta!r} must be finite")
    if isinstance(max_streak, bool) or int(max_streak) != max_streak or max_streak < 1:
        raise ValueError(f"max_streak must be an integer of at least 1, got {max_streak!r}")
    if isinstance(streak, bool) or int(streak) != streak or not 0 <= streak <= max_streak:
        raise ValueError(f"streak must be an integer in 0..{max_streak}, got {streak!r}")
    if fraction >= theta and streak < max_streak:
        return DWELL, int(streak) + 1
    if fraction >= theta:
        return PROCEED_FORCED, 0
    return PROCEED, 0


def override(inspection_enabled_in: bool, decision, enforce: bool) -> bool:
    """Return whether this row's inspection flag is cleared: only an enforced dwell on a row the environment inspects."""
    if decision is not None and decision not in DECISIONS:
        raise ValueError(f"decision {decision!r} is not one of {DECISIONS}")
    return bool(enforce) and bool(inspection_enabled_in) and decision == DWELL
