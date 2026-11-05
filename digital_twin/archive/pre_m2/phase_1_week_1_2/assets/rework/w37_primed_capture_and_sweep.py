#!/usr/bin/env python3
"""W37: the capture suite and the samples-per-pixel benchmark path-trace into unprimed products too.

W36 established, by measurement rather than by inference, that a render product on this build path-traces
exactly zero into every colour annotator until it has completed at least one real-time frame, and that the
condition belongs to the product and not to the process. That finding is not about the latency probe. It is
about every render product this run creates and then hands to the path tracer, and there are two more places
that do it, both on the same heavy scene stage the diagnostic reproduced the defect on:

  the capture suite      creates one product per job, then steps it in the job's own render mode. For a
                         path-traced job that first step goes into an unprimed product.
  the sample-count sweep creates one product for the timing series and one more for every quality frame,
                         because a repeat that reused a product would be handed the previous frame and would
                         report a noise floor of exactly zero. Every one of those is unprimed.

Waiting for each of these to fail on a GPU is three more twelve-minute runs to learn what one diagnostic has
already shown, so they are primed here on the strength of that evidence rather than on their own repetition of
it. The sweep's quality axis would not even have failed quietly: it asserts that its scene-linear buffer is
non-empty, because a quality metric on a black frame is meaningless. It would have failed with that message,
which describes the symptom and names nothing that would lead anyone to the cause.

Priming is the same operation in all three scripts: step the product in the real-time renderer until its own
pixels carry light, bounded by the same knob, then restore the renderer the caller asked for. It cannot
disturb what either instrument measures. In the capture suite it happens once per job, before the warm step
and outside every timed frame. In the sweep it happens after product creation and before the residency gate,
and for a quality frame before its sample count is applied; the quality frames are not timed against each
other and the timing series is gated on a window of frames that have stopped getting cheaper, which a
real-time frame taken before any of them cannot enter.

The two calibration probes are still untouched, for the reason W36 gives: they render small in-process scenes,
they do path-trace light on their first frame, and their measurements are sound.
"""

# The capture suite. The helper goes beside set_render_mode, because a product is now put into the path tracer
# by way of the real-time renderer and never straight into it.
CAPTURE_HELPER_OLD = '''    if mode == CFG["pt_mode"]:
        assert settings.get("/rtx/pathtracing/totalSpp") == int(spp), f"sample count {spp} did not take on {mode}, total is {settings.get('/rtx/pathtracing/totalSpp')}"
    return actual'''

CAPTURE_HELPER_NEW = '''    if mode == CFG["pt_mode"]:
        assert settings.get("/rtx/pathtracing/totalSpp") == int(spp), f"sample count {spp} did not take on {mode}, total is {settings.get('/rtx/pathtracing/totalSpp')}"
    return actual

def prime_for_path_tracing(annotator, restore, label):
    """Render a freshly created product in real time until its pixels carry light, then restore the caller's mode.

    Measured on this build (assets/render_aov_diag.sh, against this very stage): a render product path-traces
    exactly zero into every colour annotator until it has completed at least one real-time frame, while the
    depth and segmentation annotators of that same product carry the scene from the first frame. It belongs to
    the product rather than to the process, so a job that creates its own product needs this even in a process
    where another product has already path-traced light. Nothing reports it: the step returns, the capture
    completes, no Kit record is written, and the buffer comes back full size and full of zeros.

    None of these frames is timed and none is saved. They happen once per product, before the warm step.
    """
    rep.settings.set_render_rtx_realtime(antialiasing=CFG["rt_antialiasing"])
    brightest_seen = []
    for _attempt in range(int(CFG["prime_max_steps"])):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        frame = np.asarray(annotator.get_data())
        brightest_seen.append(float(frame[..., :3].max()) if frame.size else 0.0)
        if brightest_seen[-1] > 0.0:
            break
    assert brightest_seen and brightest_seen[-1] > 0.0, \\
        (f"{label} carried no light after {len(brightest_seen)} real-time frame(s) "
         f"(brightest per frame: {[round(v, 6) for v in brightest_seen]}). The real-time renderer draws this "
         "scene when the scene is there to draw, so this is a lighting or asset-loading failure rather than the "
         "path-tracer defect priming exists for")
    restore()
    print(f"{label} primed with {len(brightest_seen)} real-time frame(s), brightest {brightest_seen[-1]:.4g}", flush=True)
    return {"real_time_frames": len(brightest_seen), "brightest": brightest_seen[-1]}'''

CAPTURE_CALL_OLD = '''    if "HdrColor" not in annots:
        annots["HdrColor"] = rep.AnnotatorRegistry.get_annotator("HdrColor")
        annots["HdrColor"].attach([rp])
    rep.orchestrator.step(rt_subframes=int(CFG["warm_subframes"]), delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()'''

CAPTURE_CALL_NEW = '''    if "HdrColor" not in annots:
        annots["HdrColor"] = rep.AnnotatorRegistry.get_annotator("HdrColor")
        annots["HdrColor"].attach([rp])
    # This product has never rendered, and a path-traced job's first step into one writes nothing at all.
    priming = (prime_for_path_tracing(annots["HdrColor"], lambda: set_render_mode(CFG["pt_mode"], job["spp"]), f"capture job {name}")
               if job["mode"] == "pt" else None)
    rep.orchestrator.step(rt_subframes=int(CFG["warm_subframes"]), delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()'''

CAPTURE_REQUIRED_OLD = '''for required in ("min_mean", "updates_between", "warmup_updates", "focal_mm", "h_aperture_mm", "timings_name", "warm_subframes",'''
CAPTURE_REQUIRED_NEW = '''for required in ("min_mean", "updates_between", "warmup_updates", "focal_mm", "h_aperture_mm", "timings_name", "warm_subframes", "prime_max_steps",'''

CAPTURE_DEFAULTS_OLD = '''    "focal_mm": CAM_FOCAL_MM, "h_aperture_mm": CAM_H_APERTURE_MM, "warm_subframes": CAPTURE_WARM_SUBFRAMES,'''
CAPTURE_DEFAULTS_NEW = '''    "focal_mm": CAM_FOCAL_MM, "h_aperture_mm": CAM_H_APERTURE_MM, "warm_subframes": CAPTURE_WARM_SUBFRAMES,
    "prime_max_steps": RENDER_PRIME_MAX_STEPS,'''

CAPTURE_RECORD_OLD = '''                   "renderer": {"rt_subframes": int(CFG["rt_subframes"]), "warm_subframes": int(CFG["warm_subframes"]),'''
CAPTURE_RECORD_NEW = '''                   "priming": priming,
                   "renderer": {"rt_subframes": int(CFG["rt_subframes"]), "warm_subframes": int(CFG["warm_subframes"]),'''

# The samples-per-pixel benchmark. Its helper goes beside apply_spp for the same reason.
SWEEP_HELPER_OLD = '''def fixed_view_render(az_deg):'''

SWEEP_HELPER_NEW = '''def prime_for_path_tracing(annotator, restore, label):
    """Render a freshly created product in real time until its pixels carry light, then restore the sample count.

    Measured on this build (assets/render_aov_diag.sh, on this stage): a render product path-traces exactly
    zero into every colour annotator until it has completed at least one real-time frame, and the condition
    belongs to the product rather than to the process. This benchmark creates one product for the timing
    series and one more for every quality frame, so it needs this at each of them.

    None of these frames is timed. The series is gated on a window of advancing-view frames that have stopped
    getting cheaper, which is measured after this, and the quality frames are not timed against each other.
    """
    rep.settings.set_render_rtx_realtime()
    brightest_seen = []
    for _attempt in range(int(spec["prime_max_steps"])):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        frame = np.asarray(annotator.get_data())
        brightest_seen.append(float(frame[..., :3].max()) if frame.size else 0.0)
        if brightest_seen[-1] > 0.0:
            break
    assert brightest_seen and brightest_seen[-1] > 0.0, \\
        (f"{label} carried no light after {len(brightest_seen)} real-time frame(s) "
         f"(brightest per frame: {[round(v, 6) for v in brightest_seen]}). The real-time renderer draws this "
         "scene when the scene is there to draw, so this is a lighting or asset-loading failure rather than the "
         "path-tracer defect priming exists for")
    restore()
    return {"real_time_frames": len(brightest_seen), "brightest": brightest_seen[-1]}

def fixed_view_render(az_deg):'''

SWEEP_SERIES_OLD = '''apply_spp(order[0])
# Residency gate.'''
SWEEP_SERIES_NEW = '''series_priming = prime_for_path_tracing(annots["HdrColor"], lambda: apply_spp(order[0]), f"the timing series product of block {block}")
print(f"sweep block {block} primed its timing product with {series_priming['real_time_frames']} real-time frame(s), brightest {series_priming['brightest']:.4g}", flush=True)
# Residency gate.'''

SWEEP_QUALITY_OLD = '''            qp, qa = make_quality_product()
            apply_spp(spp)'''
SWEEP_QUALITY_NEW = '''            qp, qa = make_quality_product()
            # Created for this frame alone and therefore unprimed, which is a product the path tracer writes
            # nothing into. The assertion below this loop would have called that an empty buffer.
            prime_for_path_tracing(qa["HdrColor"], lambda: apply_spp(spp), f"quality product for {camera['name']} at {spp} spp repeat {repeat}")'''

SWEEP_REQUIRED_OLD = '''                 "settle_s", "settle_c", "settle_poll_s", "settle_window", "warmup_updates", "max_asset_load_s",'''
SWEEP_REQUIRED_NEW = '''                 "settle_s", "settle_c", "settle_poll_s", "settle_window", "warmup_updates", "max_asset_load_s", "prime_max_steps",'''

SWEEP_SPEC_OLD = '''    "warmup_updates": CAPTURE_WARMUP_UPDATES, "max_asset_load_s": RENDER_MAX_ASSET_LOAD_S,
    **LIGHTING_SPEC,
    "fill_intensity": 0.0, "fill_angle_deg": CAPTURE_FILL_ANGLE_DEG,'''
SWEEP_SPEC_NEW = '''    "warmup_updates": CAPTURE_WARMUP_UPDATES, "max_asset_load_s": RENDER_MAX_ASSET_LOAD_S,
    "prime_max_steps": RENDER_PRIME_MAX_STEPS,
    **LIGHTING_SPEC,
    "fill_intensity": 0.0, "fill_angle_deg": CAPTURE_FILL_ANGLE_DEG,'''


def apply(nbk):
    nbk.sub(CAPTURE_REQUIRED_OLD, CAPTURE_REQUIRED_NEW)
    nbk.sub(CAPTURE_HELPER_OLD, CAPTURE_HELPER_NEW)
    nbk.sub(CAPTURE_CALL_OLD, CAPTURE_CALL_NEW)
    nbk.sub(CAPTURE_RECORD_OLD, CAPTURE_RECORD_NEW)
    nbk.sub(CAPTURE_DEFAULTS_OLD, CAPTURE_DEFAULTS_NEW)
    nbk.sub(SWEEP_REQUIRED_OLD, SWEEP_REQUIRED_NEW)
    nbk.sub(SWEEP_HELPER_OLD, SWEEP_HELPER_NEW)
    nbk.sub(SWEEP_SERIES_OLD, SWEEP_SERIES_NEW)
    nbk.sub(SWEEP_QUALITY_OLD, SWEEP_QUALITY_NEW)
    nbk.sub(SWEEP_SPEC_OLD, SWEEP_SPEC_NEW)
