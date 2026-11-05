"""w59: the priming loop stops asking for light from the experiment that exists to measure its absence.

Priming is a real property of this build: a render product path-traces exactly zero until it has completed one
real-time frame. The loop that fixes it uses the first lit real-time frame as its signal that the product is
awake, and asserts on that signal, saying a dark scene is a lighting or asset-loading failure. For every job in
this notebook that is true. For one of the sixteen cells of the attribution factorial it is the finding.

That factorial crosses the shipped lighting rig against this notebook's own, and the shipped rig is the subject
of the darkness finding the whole experiment exists to attribute. Its cells are meant to come out dark; the job
already declares this, with min_lit_fraction 0, and the frame gate already reads that declaration. The priming
loop did not, so the run stopped inside the child on
factorial_shipped_rig__identity_recorded_colour_absent with eight real-time frames at brightest 0.0 - which is
the measurement, arriving as a crash.

So the loop reads the same declaration. A job that has not declared itself dark keeps the bar exactly as it
was, because for those the signal is sound and a black frame there is a defect. A job that has declared itself
dark is primed by stepping the whole configured allowance rather than by waiting for a signal that is not
coming, and what it saw is recorded either way: a dark cell that turns out to carry light is worth reading in
the record, and so is one that does not.
"""

SIGNATURE_OLD = '''def prime_for_path_tracing(annotator, restore, label):
    """Render a freshly created product in real time until its pixels carry light, then restore the caller's mode.'''
SIGNATURE_NEW = '''def prime_for_path_tracing(annotator, restore, label, may_be_dark=False):
    """Render a freshly created product in real time until its pixels carry light, then restore the caller's mode.

    `may_be_dark` is for a job whose scene is not expected to carry light at all: the cells of the attribution
    factorial that use the shipped lighting rig, which is the thing that experiment measures. First light is
    the signal that the product is awake, and those cells have no first light to give, so they are primed by
    stepping the whole allowance instead. Only a job that declares itself dark, by asking for a sunlit fraction
    of zero, may do this; for every other job a dark scene is the failure this says it is.'''

LOOP_OLD = '''    assert brightest_seen and brightest_seen[-1] > 0.0, \\
        (f"{label} carried no light after {len(brightest_seen)} real-time frame(s) "
         f"(brightest per frame: {[round(v, 6) for v in brightest_seen]}). The real-time renderer draws this "
         "scene when the scene is there to draw, so this is a lighting or asset-loading failure rather than the "
         "path-tracer defect priming exists for")
    restore()
    print(f"{label} primed with {len(brightest_seen)} real-time frame(s), brightest {brightest_seen[-1]:.4g}", flush=True)
    return {"real_time_frames": len(brightest_seen), "brightest": brightest_seen[-1]}'''
LOOP_NEW = '''    assert (brightest_seen and brightest_seen[-1] > 0.0) or may_be_dark, \\
        (f"{label} carried no light after {len(brightest_seen)} real-time frame(s) "
         f"(brightest per frame: {[round(v, 6) for v in brightest_seen]}). The real-time renderer draws this "
         "scene when the scene is there to draw, so this is a lighting or asset-loading failure rather than the "
         "path-tracer defect priming exists for")
    restore()
    lit = bool(brightest_seen and brightest_seen[-1] > 0.0)
    print(f"{label} primed with {len(brightest_seen)} real-time frame(s), brightest {brightest_seen[-1] if brightest_seen else 0.0:.4g}"
          + ("" if lit else f"; the whole allowance of {int(CFG['prime_max_steps'])} frame(s) carried no light, which this job "
                            "declared it may not, so the product is primed by count rather than by first light"), flush=True)
    return {"real_time_frames": len(brightest_seen), "brightest": brightest_seen[-1] if brightest_seen else 0.0,
            "reached_first_light": lit, "dark_allowed": bool(may_be_dark)}'''

CALL_OLD = '''    priming = (prime_for_path_tracing(annots["HdrColor"], lambda: set_render_mode(CFG["pt_mode"], job["spp"]), f"capture job {name}")
               if job["mode"] == "pt" else None)'''
CALL_NEW = '''    priming = (prime_for_path_tracing(annots["HdrColor"], lambda: set_render_mode(CFG["pt_mode"], job["spp"]), f"capture job {name}",
                                      may_be_dark=float(job.get("min_lit_fraction", min_lit_fraction)) <= 0.0)
               if job["mode"] == "pt" else None)'''


def apply(nbk):
    nbk.sub(SIGNATURE_OLD, SIGNATURE_NEW)
    nbk.sub(LOOP_OLD, LOOP_NEW)
    nbk.sub(CALL_OLD, CALL_NEW)
