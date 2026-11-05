#!/usr/bin/env python3
"""W31: rewriting a comment invalidated every finished step in the run.

The step checkpoints bind to a hash of the frozen configuration, which is the right thing to bind to: a knob
that changes changes what was measured, so nothing measured under the old value may satisfy a resume under the
new one. But the hashed text carried each knob's source note, and a source note is prose explaining why a value
is what it is. It cannot change a measurement.

Measured on the resume of 20260808T205635Z. W29 corrected the explanation attached to PHYSICS_ROTATION_TOL and
left its value at 0.02. The resume logged `config drifted at PHYSICS_ROTATION_TOL`, invalidated all six
committed checkpoints, and re-executed the 150-second BRDF probe and everything behind it. The step the resume
existed to reach was never reached.

The hash now covers each knob's value, its units and its validity set: the three fields that decide what the run
does. The note stays in the configuration record, in the config artifact and in `CONFIG_HASH`, which is what a
reviewer reads to see why a number is what it is. Provenance keeps the prose; resume stops answering to it.
"""
STABLE_OLD = '''_stable_cfg = yaml.safe_load(CONFIG_YAML_TEXT)
for _context_knob in ("RUN_ID", "RESUME_RUN_ID", "SLURM_PARENT_JOB"):
    _stable_cfg.pop(_context_knob, None)'''

STABLE_NEW = '''# The hashed fields are value, units and valid: what the knob makes the run do. The note is deliberately not
# among them. It is prose about why the value is what it is and cannot change a measurement, and while it was
# hashed, correcting one tolerance's explanation invalidated six committed checkpoints and re-executed a
# 150-second probe on the resume that was supposed to skip it. The note stays in CONFIG_YAML_TEXT and in
# CONFIG_HASH, which is the record a reviewer reads; it is this hash, the one resume answers to, that it leaves.
_stable_cfg = {_knob: {_field: _entry[_field] for _field in ("value", "units", "valid")}
               for _knob, _entry in yaml.safe_load(CONFIG_YAML_TEXT).items()}
for _context_knob in ("RUN_ID", "RESUME_RUN_ID", "SLURM_PARENT_JOB"):
    _stable_cfg.pop(_context_knob, None)'''

DOC_OLD = '''# Step checkpoints bind to STABLE_CONFIG_HASH (section 4: the frozen config minus the run-identity and execution-context knobs, which legitimately differ between a run and its own resume); every scientific knob change still invalidates every checkpoint. The exact text hashed is written beside the checkpoints so a surprising invalidation can be diffed, never guessed at.'''

DOC_NEW = '''# Step checkpoints bind to STABLE_CONFIG_HASH (section 4: every knob's value, units and validity set, minus the run-identity and execution-context knobs, which legitimately differ between a run and its own resume); every scientific knob change still invalidates every checkpoint, while editing the prose note that explains a value no longer does. The exact text hashed is written beside the checkpoints so a surprising invalidation can be diffed, never guessed at.'''


def apply(nbk):
    nbk.sub(STABLE_OLD, STABLE_NEW)
    nbk.sub(DOC_OLD, DOC_NEW)
