#!/usr/bin/env python3
"""W19: an unallocated annotator buffer is a renderer that has not delivered yet, not a crossed annotator.

Both calibration probes gained a persistent shader cache in W18, which means each of them now pays one genuinely
cold compile on its first ever launch instead of riding whatever the container image happened to carry. That
exposed an assumption neither probe stated: that a render product hands back a buffer as soon as
`orchestrator.step(wait_for_render=True)` returns. On a cold cache the first frames come back with no buffer at
all, `shape == (0,)`, and both probes treated that as a hard failure -- the BRDF probe by asserting the shape
before its settle loop could count the frame, the radiometric one by slicing `[..., :3]` off it.

The distinction the code was missing is between a buffer that has not been written yet, which is what waiting is
for, and a buffer written at a resolution the product was not created at, which is a crossed annotator that no
amount of waiting repairs. Both probes now wait on the first and fail on the second, and both record how many
frames the wait took, so a cold first launch is visible in the record rather than being a crash.
"""
SETTLE_KNOB_OLD = '''PROBE_SETTLE_MAX_STEPS = knob("PROBE_SETTLE_MAX_STEPS", 12, int, units="frames", source_note="most frames a probe pass may step while waiting for the renderer to deliver'''

SETTLE_KNOB_NEW = '''PROBE_SETTLE_MAX_STEPS = knob("PROBE_SETTLE_MAX_STEPS", 16, int, units="frames", source_note="most frames a probe pass may step while waiting for the renderer to deliver'''

DELIVERED_OLD = '''def hdr_of(annotator, res, label):
    """Scene-linear colour from one render product, with the shape the product was created at asserted. The two
    products differ in resolution, so a crossed annotator would be caught here instead of silently fitting the
    wrong frame."""
    frame = np.asarray(annotator.get_data())
    shaped = frame.ndim == 3 and frame.shape[0] == res and frame.shape[1] == res
    assert shaped, f"the {label} annotator returned a {frame.shape} buffer where its render product is {res}x{res}; the annotator is not reading the product it was attached to"
    return frame[..., :3].astype(np.float32)'''

DELIVERED_NEW = '''def delivered(annotator, res, label):
    """Scene-linear colour from one render product once the renderer has written it, or None while it has not.

    Two different things arrive as a buffer that is not the expected frame. An empty one means this product has not
    been written yet, which is the ordinary state of the first frames of a launch whose shader cache is cold, and
    waiting is the correct response. One written at a resolution the product was not created at means the annotator
    is reading a different product, which waiting never fixes and which would otherwise fit the wrong frame: the two
    products here differ in resolution, so that is the check which catches a crossed annotator."""
    frame = np.asarray(annotator.get_data())
    if frame.size == 0:
        return None
    assert frame.ndim == 3 and frame.shape[0] == res and frame.shape[1] == res, \\
        f"the {label} annotator returned a {frame.shape} buffer where its render product is {res}x{res}; the annotator is not reading the product it was attached to"
    return frame[..., :3].astype(np.float32)

def hdr_of(annotator, res, label):
    """The frame of a product the caller has already established is delivering."""
    frame = delivered(annotator, res, label)
    assert frame is not None, f"the {label} product handed back no buffer at a point where it had already delivered one; the renderer stopped writing it mid-pass"
    return frame'''

SETTLE_OLD = '''    for taken in range(1, SETTLE_MAX_STEPS + 1):
        step()
        if float(hdr_of(annotator, res, label).max()) > FLOOR_MAX:
            step()
            settle_log.append({"pass": label, "steps_to_first_light": taken})
            return hdr_of(annotator, res, label), taken
    raise AssertionError(f"the {label} product stayed black for {SETTLE_MAX_STEPS} consecutive frames with its light at intensity {spec['probe_light_intensity']} and angle {LIGHT_ANGLE} deg; the renderer never delivered a frame for this pass to measure")'''

SETTLE_NEW = '''    unwritten = 0
    for taken in range(1, SETTLE_MAX_STEPS + 1):
        step()
        frame = delivered(annotator, res, label)
        if frame is None:
            unwritten += 1
            continue
        if float(frame.max()) > FLOOR_MAX:
            step()
            settle_log.append({"pass": label, "steps_to_first_light": taken, "frames_without_a_buffer": unwritten})
            return hdr_of(annotator, res, label), taken
    raise AssertionError(f"the {label} product stayed black for {SETTLE_MAX_STEPS} consecutive frames ({unwritten} of them with no buffer written at all, which is what a cold shader cache looks like) with its light at intensity {spec['probe_light_intensity']} and angle {LIGHT_ANGLE} deg; the renderer never delivered a frame for this pass to measure")'''

RADIOMETRY_SPEC_OLD = '''    "warmup_updates": CAPTURE_WARMUP_UPDATES, "seed": GLOBAL_SEED,'''

RADIOMETRY_SPEC_NEW = '''    "warmup_updates": CAPTURE_WARMUP_UPDATES, "seed": GLOBAL_SEED, "settle_max_steps": PROBE_SETTLE_MAX_STEPS,'''

RENDER_OLD = '''def render():
    """Advance one accumulated frame and return its scene-linear buffer."""
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    return np.asarray(hdr.get_data())[..., :3].astype(np.float64)'''

RENDER_NEW = '''settle_frames = []

def render():
    """Advance one accumulated frame and return its scene-linear buffer, waiting for the product to be written.

    A completed step is not the same statement as a written buffer. On the first launch against a cold shader
    cache this product comes back empty for the first frames, so the wait is on a buffer existing at the shape the
    product was created at; a buffer at any other shape is an annotator reading a different product and fails
    immediately. Once the launch is warm the first step satisfies this and nothing here costs a frame."""
    for taken in range(1, int(spec["settle_max_steps"]) + 1):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
        rep.orchestrator.wait_until_complete()
        frame = np.asarray(hdr.get_data())
        if frame.size == 0:
            continue
        assert frame.ndim == 3 and frame.shape[0] == int(spec["res"]) and frame.shape[1] == int(spec["res"]), \\
            f"the plate annotator returned a {frame.shape} buffer where its render product is {spec['res']}x{spec['res']}; the annotator is not reading the product it was attached to"
        settle_frames.append(taken)
        return frame[..., :3].astype(np.float64)
    raise AssertionError(f"the plate product wrote no buffer in {spec['settle_max_steps']} accumulated frame(s); the renderer never delivered a frame for this measurement to read")'''

RECORD_OLD = '''# One discarded render so the first-accumulation quirk and shader compilation land outside every measurement,'''

RECORD_NEW = '''# One discarded render so the first-accumulation quirk and shader compilation land outside every measurement,
# and it is the render that absorbs the cold-cache wait: settle_frames records what each frame cost in steps, so a
# first-ever launch on this host is visible in the record as a number rather than as a slow step.'''

RECORD_KEY_OLD = '''          "buffer": "HdrColor, scene-linear",'''

RECORD_KEY_NEW = '''          "buffer": "HdrColor, scene-linear",
          "settle_steps_per_frame": settle_frames,
          "settle": "accumulated frames each measurement waited for its buffer to be written; more than one on the first frame of a launch means the shader cache was cold",'''


def apply(nbk):
    nbk.sub(SETTLE_KNOB_OLD, SETTLE_KNOB_NEW)
    nbk.sub(DELIVERED_OLD, DELIVERED_NEW)
    nbk.sub(SETTLE_OLD, SETTLE_NEW)
    nbk.sub(RADIOMETRY_SPEC_OLD, RADIOMETRY_SPEC_NEW)
    nbk.sub(RENDER_OLD, RENDER_NEW)
    nbk.sub(RECORD_OLD, RECORD_NEW)
    nbk.sub(RECORD_KEY_OLD, RECORD_KEY_NEW)
