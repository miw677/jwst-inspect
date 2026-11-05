"""The knobs that say how a run is attempted leave the identity that says what it measures, so a continuation is possible.

Continuation has never worked. Both attempts to resume a run were refused with "a different frozen configuration,
so it is a different scientific run", and the two configurations were byte-identical in all 612 knobs. The
difference was the choice itself: `run_full.sbatch` sets `DT_P1_RUN_CONTINUE` to `new` for a submission and to the
run id when resuming one, `RUN_CONTINUE` is a knob, and knobs are what the frozen configuration is made of. So
every resume presented a configuration that differed from the run it was resuming in exactly the field that said
it was resuming it, and the guard refused it for being a different run.

`RUN_ID` and `RESUME_RUN_ID` were already excluded from that hash, with a note saying they "legitimately differ
between a run and its own resume". `RUN_CONTINUE` is the same kind of knob and was not on the list. w103 added it
and did not add it there, and no test caught it because the tests hand the comparison its two texts directly
rather than deriving one of them the way a run does.

Four more join it, on the same principle stated the other way round: what a knob may leave the identity for is
that it cannot change a number the run reports. `RUN_END_ON_ERROR` decides whether a failed run stops sampling,
which is the switch someone debugging turns off, and forking the run when they do is the opposite of what it is
for. `RUN_HEARTBEAT_S` and `RUN_CONTINUE_STALE_AFTER_S` decide when one attempt considers a tree to be in use by
another. `RUN_CONTINUE_REPORT_ROWS` decides how many rejected candidates get printed. None of the five can move a
measurement; all of them describe the mechanics of attempting a run rather than the science of one.

Everything else stays in, including the reduced-cost profile and every tolerance, because those change what the
run does and a run that changed them is a different run.
"""
from __future__ import annotations

from nbedit import Notebook

FREEZE_CELL = "STABLE_CONFIG_HASH = hashlib.sha256(STABLE_CONFIG_YAML_TEXT.encode()).hexdigest()"


def _the_mechanics_of_an_attempt_leave_the_identity(nb: Notebook) -> None:
    nb.sub(
        'for _context_knob in ("RUN_ID", "RESUME_RUN_ID", "SLURM_PARENT_JOB"):\n'
        "    _stable_cfg.pop(_context_knob, None)\n",
        "# What a knob leaves this hash for is that it cannot change a number the run reports: these say how an\n"
        "# attempt is made and reported, not what is measured, and they legitimately differ between a run and its\n"
        "# own continuation. RUN_CONTINUE is the case that proves it. A submission sets it to new and a resume sets\n"
        "# it to the run id being resumed, so with it in here every resume presented a configuration differing from\n"
        "# the run it was resuming in precisely the field that said it was resuming it, and was refused for being a\n"
        "# different scientific run. Continuation could not work at all until this list caught up with it.\n"
        'for _context_knob in ("RUN_ID", "RESUME_RUN_ID", "SLURM_PARENT_JOB", "RUN_CONTINUE", "RUN_END_ON_ERROR",\n'
        '                      "RUN_HEARTBEAT_S", "RUN_CONTINUE_STALE_AFTER_S", "RUN_CONTINUE_REPORT_ROWS"):\n'
        "    _stable_cfg.pop(_context_knob, None)\n",
        cell=FREEZE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_mechanics_of_an_attempt_leave_the_identity(nb)
