#!/usr/bin/env python3
"""W23: the three most expensive steps could never be resumed, because their region never committed.

`%%step_checkpoint <step> first` opens a region and `last` closes it by calling `step_ckpt_commit`. Three steps
opened with `first` and no cell ever carried the matching `last`: `brdf_calibration`, `radiometric_calibration`
and `brdf_factorial`. Each is a single cell that launches one container and parses the record it wrote, so each
was already the whole region and the role should always have been `only`. The consequence was not subtle once
looked for: those three steps never wrote a `step_*.json`, so every re-entry into a run re-launched both
calibration probes from nothing. The furthest run of the day holds four checkpoints for twenty-six executed
steps, and re-running the two probes is about six minutes charged to every attempt.

`STEP_CKPT_PROVIDES` already carries the right names for all three, derived by ckpt_provides.py against the
single cell, so the contract needs no change and the commit point is where it always should have been: after the
container has been read and before the unguarded analysis cells that consume it.
"""
BRDF_OLD = '''%%step_checkpoint brdf_calibration first'''

BRDF_NEW = '''%%step_checkpoint brdf_calibration only'''

RADIOMETRY_OLD = '''%%step_checkpoint radiometric_calibration first'''

RADIOMETRY_NEW = '''%%step_checkpoint radiometric_calibration only'''

FACTORIAL_OLD = '''%%step_checkpoint brdf_factorial first'''

FACTORIAL_NEW = '''%%step_checkpoint brdf_factorial only'''


def apply(nbk):
    nbk.sub(BRDF_OLD, BRDF_NEW)
    nbk.sub(RADIOMETRY_OLD, RADIOMETRY_NEW)
    nbk.sub(FACTORIAL_OLD, FACTORIAL_NEW)
