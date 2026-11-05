"""w65: a step that reports twice in one execution finishes once.

On a resumed run the checkpoint layer reports the steps it restored, and the unguarded tail of the same step
then measures its own numbers and reports them too. brdf_calibration and brdf_factorial each did that, so a
65-step bar ended at 67/65 and the two steps hold two rows apiece in STEP_TIMES, which the timing table, the
telemetry phases and the execution report all read.

The later report is the truer one: it carries what this process measured rather than what a checkpoint held.
So it replaces the earlier row and keeps its place in the order, the elapsed times add up (the restored report
costs almost nothing, and the tail's own time belongs to the step either way), and the bar advances once for
the step rather than once per report.
"""

OLD = '''    now = time.time()
    elapsed_s = round(now - _LAST_STEP_T, 2)
    STEP_ORIGIN[name] = "restored" if metrics.get("resumed_from_checkpoint") else "measured"
    STEP_TIMES.append({"step": name, "origin": STEP_ORIGIN[name], "order": PBAR.n + 1, "elapsed_s": elapsed_s, "phase": TEL.phase, "finished_utc": utc_now()})
    _LAST_STEP_T = now
    PBAR.update(1)'''

NEW = '''    now = time.time()
    elapsed_s = round(now - _LAST_STEP_T, 2)
    origin = "restored" if metrics.get("resumed_from_checkpoint") else "measured"
    prior = next((row for row in STEP_TIMES if row["step"] == name), None)
    if prior is None:
        STEP_ORIGIN[name] = origin
        STEP_TIMES.append({"step": name, "origin": origin, "order": PBAR.n + 1, "elapsed_s": elapsed_s, "phase": TEL.phase, "finished_utc": utc_now()})
        PBAR.update(1)
    else:
        # A restored region advances the bar for the work it skipped, and the unguarded tail of the same step
        # then measures its own numbers and reports them. That is one step finishing, so the second report
        # supersedes the first in place rather than claiming another step's worth of a bar sized to the
        # pipeline: the step keeps its order, its elapsed times add, and its origin becomes what this process
        # last did for it.
        prior.update({"origin": origin, "elapsed_s": round(prior["elapsed_s"] + elapsed_s, 2),
                      "phase": TEL.phase, "finished_utc": utc_now()})
        STEP_ORIGIN[name] = origin
    _LAST_STEP_T = now'''


def apply(nbk):
    nbk.sub(OLD, NEW)
