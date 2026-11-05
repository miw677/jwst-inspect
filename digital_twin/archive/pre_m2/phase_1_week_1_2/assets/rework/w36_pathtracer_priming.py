#!/usr/bin/env python3
"""W36: a render product path-traces black until it has rendered once in real time.

The render baseline failed with every one of forty-eight held-view frames scoring brightest 0 on a sunlit
asset, while the radiometric solve on the same build, the same container and the same day fitted the
renderer's response to r2 = 0.9999997. Both cannot be true, so `assets/render_aov_diag.sh` reproduced the
failing launch from its own spec, stage, camera and Kit application and attached five annotators to one render
product instead of one. The result is unambiguous and is not about light:

    PathTracing        rgb 0        HdrColor 0        LdrColor 0        depth 70.537   normals 1
    RaytracedLighting  rgb 255      HdrColor 1587     LdrColor 255      depth 70.537   normals 1

Depth and normals carry the asset in both modes, so the camera, the framing, the clipping range and the stage
are all correct and the scene is in front of the lens. Only the colour buffers are empty, and only under the
path tracer. Nothing is logged: the orchestrator step returns, `wait_until_complete` returns, no Kit error or
warning record is emitted, and the buffer that comes back is full size and full of zeros. The sample count,
the subframe count, the per-iteration-versus-total setting pair and the OptiX denoiser were each varied and
none of them is the cause; all five path-traced configurations are equally black.

What the sweep did find is an ordering condition, and the two further runs that narrowed it matter as much as
the first:

  - starting the application in the real-time renderer is not sufficient. A process launched as
    RaytracedLighting, with a hundred and twenty `sim.update()` calls behind it, still path-traces black on
    the first orchestrator step it takes.
  - one real-time step through the render product is sufficient. Immediately after it, the identical
    path-traced recipe carries light.
  - it is a property of the render product and not of the process. A product created after another product in
    the same process has path-traced light is black again until it too has been stepped in real time.

So the condition is per product: a render product must complete at least one real-time frame before the path
tracer will write anything into it. The probe creates three products on purpose, so no regime inherits
another's finished accumulation, and it had been path-tracing straight into all three of them.

The fix is to prime each product where it is created and to make the condition impossible to meet silently.
Priming steps the product in real time until its own pixels carry light, bounded, and then applies the
path-traced recipe; the first path-traced frame afterwards is required to carry light, naming this defect if
it does not. The cost is recorded per product rather than absorbed: the priming frames are real-time frames
and they are not path-traced accumulations, so the launch's first-accumulation number still means the first
path-traced frame on a freshly created product, and the record now says how many real-time frames that
product needed first.

The two calibration probes render small in-process scenes and do path-trace light on their first frame, which
is why their measurements are sound and why this is not a change to them. That difference is itself evidence
about the mechanism, and it is recorded in the decision log rather than guessed at here.
"""

# The bound on priming is a knob rather than a literal, like every other number the probes obey.
KNOB_OLD = '''RENDER_READY_MAX_STEPS = knob('''
KNOB_NEW = '''RENDER_PRIME_MAX_STEPS = knob("RENDER_PRIME_MAX_STEPS", 8, int, units="frames", source_note="how many real-time frames a render product may take to deliver a lit one before the launch gives up on priming it. Measured on this build (assets/render_aov_diag.sh): a product path-traces exactly zero into every colour annotator until it has completed one real-time frame, and one frame was always enough on a warm cache. The bound is eight rather than one because the first frame of a cold launch is also the one that compiles the shaders, and a product that has not finished loading its materials can deliver an unlit frame that has nothing to do with this defect")
RENDER_READY_MAX_STEPS = knob('''

SPEC_OLD = '''        "ready_max_steps": RENDER_READY_MAX_STEPS, "view_step_deg": RENDER_VIEW_STEP_DEG,'''
SPEC_NEW = '''        "ready_max_steps": RENDER_READY_MAX_STEPS, "view_step_deg": RENDER_VIEW_STEP_DEG,
        "prime_max_steps": RENDER_PRIME_MAX_STEPS,'''

REQUIRED_OLD = '''                 "out_png", "repeat_png", "record_path", "ready_max_steps", "view_step_deg", "require_distinct_frames", "elev_deg", "milestones",'''
REQUIRED_NEW = '''                 "out_png", "repeat_png", "record_path", "ready_max_steps", "prime_max_steps", "view_step_deg", "require_distinct_frames", "elev_deg", "milestones",'''

# The priming itself, placed beside apply_renderer because the two are now one operation: a product is put
# into the path tracer by way of the real-time renderer, never straight into it.
PRIME_OLD = '''_frame_counter = itertools.count()
frame_readbacks = []'''

PRIME_NEW = '''_frame_counter = itertools.count()
frame_readbacks = []
priming_log = []


def prime_for_path_tracing(annotator, product_generation):
    """Render this product in real time until its pixels carry light, then hand it to the path tracer.

    Measured on this build rather than assumed: a render product path-traces exactly zero into every colour
    annotator until it has completed at least one real-time frame, while the depth and normal annotators of
    the same product carry the scene correctly from the first frame. It is a property of the product, not of
    the process; a product created after another one in the same process has path-traced light is black again
    until it too has been stepped in real time. Nothing reports it: the step returns, the capture completes,
    no error record is written, and the buffer comes back full size and full of zeros.

    The real-time frames here are not accumulations and none of them is timed. What they cost is recorded, so
    the first path-traced frame on this product remains the launch's cold number and the record says what the
    product needed before it.
    """
    rep.settings.set_render_rtx_realtime()
    started, rows = time.time(), []
    for attempt in range(1, int(spec["prime_max_steps"]) + 1):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        frame = np.asarray(annotator.get_data())
        brightest = float(frame[..., :3].max()) if frame.size else 0.0
        rows.append({"attempt": attempt, "brightest": brightest, "delivered": bool(frame.size)})
        if brightest > 0.0:
            break
    assert rows and rows[-1]["brightest"] > 0.0, \\
        (f"render product generation {product_generation} carried no light after {len(rows)} real-time frame(s) "
         f"(brightest per frame: {[round(r['brightest'], 6) for r in rows]}). Priming is what lets this product "
         "path-trace at all, so there is nothing to hand the path tracer. This is a lighting or asset-loading "
         "failure rather than the path-tracer defect priming exists for, because the real-time renderer draws "
         "this scene from the first frame when the scene is there to draw")
    wall_s = round(time.time() - started, 3)
    priming_log.append({"product_generation": product_generation, "real_time_frames": len(rows),
                        "brightest": rows[-1]["brightest"], "wall_s": wall_s, "frames": rows})
    print(f"probe primed render product generation {product_generation} with {len(rows)} real-time frame(s) in "
          f"{wall_s:.3f}s, brightest {rows[-1]['brightest']:.4g}; handing it to the path tracer", flush=True)
    return apply_renderer()


def require_light(frame, where, product_generation):
    """Fail on the first path-traced frame of a primed product that still carries nothing.

    The defect this guards is silent by construction: it produces a full-size buffer of zeros and logs
    nothing. A bar at the first path-traced frame of every product is what turns it back into a failure that
    names itself, in the launch that has it, rather than into forty-eight identical black frames and a
    readiness gate timing out four minutes later on a symptom."""
    brightest = float(np.asarray(frame[..., :3]).max()) if getattr(frame, "size", 0) else 0.0
    assert brightest > 0.0, \\
        (f"the first path-traced frame at {where} carries no light: the brightest channel is {brightest:.6g} on "
         f"render product generation {product_generation}, which was primed in real time to "
         f"{priming_log[-1]['brightest']:.4g} moments earlier. The path tracer has stopped writing into this "
         "product again; W36 records what the diagnostic in assets/render_aov_diag.sh measured about that")
    return brightest'''

# The three product creations, each of which now goes through priming.
GATE_OLD = '''rp, rgb_annot, hdr_annot = make_products()
renderer_confirmed = apply_renderer()
print(f"probe renderer confirmed {renderer_confirmed}", flush=True)'''
GATE_NEW = '''rp, rgb_annot, hdr_annot = make_products()
renderer_confirmed = prime_for_path_tracing(rgb_annot, _product_generation)
print(f"probe renderer confirmed {renderer_confirmed}", flush=True)'''

LAUNCH_OLD = '''drop_products(rp, (rgb_annot, hdr_annot))
rp, rgb_annot, hdr_annot = make_products()
launch_product_generation = _product_generation
apply_renderer()
mark("first_render_begins")
waterfall_az = ready_az + view_step_deg
launch_step_s, launch_annot_s, first_frame, first_digest = render_frame(waterfall_az, phase="launch_first_accumulation")'''
LAUNCH_NEW = '''drop_products(rp, (rgb_annot, hdr_annot))
rp, rgb_annot, hdr_annot = make_products()
launch_product_generation = _product_generation
prime_for_path_tracing(rgb_annot, launch_product_generation)
mark("first_render_begins")
waterfall_az = ready_az + view_step_deg
launch_step_s, launch_annot_s, first_frame, first_digest = render_frame(waterfall_az, phase="launch_first_accumulation")
require_light(first_frame, "the launch's first accumulation", launch_product_generation)'''

STEADY_OLD = '''drop_products(rp, (rgb_annot, hdr_annot))
rp, rgb_annot, hdr_annot = make_products()
apply_renderer()
view_az = waterfall_az'''
STEADY_NEW = '''drop_products(rp, (rgb_annot, hdr_annot))
rp, rgb_annot, hdr_annot = make_products()
prime_for_path_tracing(rgb_annot, _product_generation)
view_az = waterfall_az'''

# The residency gate is where the symptom surfaced, so its unlit branch says what is now known about it.
WHY_OLD = '''    if not _lit_rows:
        _why = (f"no frame carried any light: the brightest channel over {len(settle_rows)} frame(s) was "
                f"{max(r['brightest'] for r in settle_rows):.4g}, and {_stable} of them were identical to the frame "
                "before, so the renderer is delivering a settled dark frame rather than an unfinished one")'''
WHY_NEW = '''    if not _lit_rows:
        _why = (f"no frame carried any light: the brightest channel over {len(settle_rows)} frame(s) was "
                f"{max(r['brightest'] for r in settle_rows):.4g}, and {_stable} of them were identical to the frame "
                "before, so the renderer is delivering a settled dark frame rather than an unfinished one. This "
                f"product was primed in real time to {priming_log[-1]['brightest']:.4g} before the path tracer was "
                "applied to it, so it is not the W36 defect unless the priming has stopped taking; a real-time "
                "frame that lights and a path-traced frame that does not, on one product, is exactly that defect")'''

# The record carries the priming, because a launch whose first accumulation was preceded by real-time frames
# is a launch a reader has to be able to see the real-time frames of.
RECORD_OLD = '''    "render_products": {"generations": _product_generation,'''
RECORD_NEW = '''    "priming": {"products": priming_log, "max_steps": int(spec["prime_max_steps"]),
                "note": "every render product is stepped in the real-time renderer until it delivers a lit frame before the path-traced recipe is applied to it; measured on this build, a product path-traces zero into every colour annotator until it has done so, and the condition is per product rather than per process. These frames are real time, none of them is timed, and the launch's first accumulation is still the first path-traced frame on a freshly created product"},
    "render_products": {"generations": _product_generation,'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(SPEC_OLD, SPEC_NEW)
    nbk.sub(REQUIRED_OLD, REQUIRED_NEW)
    nbk.sub(PRIME_OLD, PRIME_NEW)
    nbk.sub(GATE_OLD, GATE_NEW)
    nbk.sub(LAUNCH_OLD, LAUNCH_NEW)
    nbk.sub(STEADY_OLD, STEADY_NEW)
    nbk.sub(WHY_OLD, WHY_NEW)
    nbk.sub(RECORD_OLD, RECORD_NEW)
