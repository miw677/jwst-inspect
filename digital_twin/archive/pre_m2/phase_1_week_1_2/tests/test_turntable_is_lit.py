"""A turntable of a sunlit object orbits the Sun, so every frame of it is lit.

The capture lane failed twice on `turntable_clean`. The first reading was that the orbit missed the lit azimuth,
and it was wrong: on `scene_check_model_a` the turntable's frame at plain azimuth 35 comes back at a mean
scene-linear radiance of 0.0032 against the hero's 0.99 at that same azimuth, and no azimuth of that orbit is any
better. The Sun is 70 degrees below the horizontal plane at this epoch and the orbit is 18 above it, so it circles
the shadowed side of a spacecraft designed to keep one side in shadow.

A job carrying a phase angle is placed on a cone at a fixed angle from the Sun instead, which is how the hero gets
11.8 percent lit at the same nominal azimuth. That is what makes a turntable of this object a turntable of a lit
object, at any frame count.
"""
from __future__ import annotations

import ast

import nbsource


def capture_jobs():
    """The job list the capture suite is built from, as literal camera settings."""
    _, cell = nbsource.cell_containing('{"name": "turntable_clean", "view": "presentation"')
    jobs = {}
    for node in ast.walk(ast.parse(cell)):
        if not isinstance(node, ast.Dict):
            continue
        keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
        if "name" not in keys or "camera" not in keys:
            continue
        entry = {}
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant):
                continue
            entry[key.value] = value
        name = entry["name"].value if isinstance(entry["name"], ast.Constant) else None
        if name:
            jobs[name] = entry
    return jobs


def camera_of(job):
    """orbit_start_deg as source text, plus the numeric span."""
    camera = job["camera"]
    out = {}
    for key, value in zip(camera.keys, camera.values):
        out[key.value] = ast.unparse(value)
    return out


def orbiting_jobs():
    """Jobs that sweep an arc, with the span they sweep, for the ones that state it as a number.

    The mosaic states its span as a knob-derived name rather than a literal; it renders two frames from a
    measured-lit azimuth and is not what broke.
    """
    out = {}
    for name, job in capture_jobs().items():
        camera = camera_of(job)
        try:
            span = float(camera.get("orbit_span_deg", "0"))
        except ValueError:
            continue
        if span > 0:
            out[name] = camera
    return out


def test_a_turntable_opens_on_the_suns_own_azimuth():
    """However few frames a series has, its first one should be the best lit one it can offer."""
    for name, camera in orbiting_jobs().items():
        if not name.startswith("turntable"):
            continue
        assert camera["orbit_start_deg"] == "TURNTABLE_START_DEG", (
            f"{name} opens at {camera['orbit_start_deg']}, which is not derived from where the Sun is")


def test_a_turntable_orbits_a_plane_derived_from_the_sun():
    """The plane is the defect. Eighteen degrees above a Sun seventy below runs 88 to 128 degrees of phase."""
    for name, camera in orbiting_jobs().items():
        if not name.startswith("turntable"):
            continue
        assert camera["elev_deg"] == "TURNTABLE_ELEV_DEG", (
            f"{name} orbits at {camera['elev_deg']}, which is not derived from where the Sun is: the plane it used "
            "was at or beyond the terminator the whole way round")


def test_the_orbit_plane_is_computed_from_the_runs_own_lighting():
    """Written down, it would be wrong the moment the epoch moves the Sun."""
    _, cell = nbsource.cell_containing("presentation_jobs = [")
    assert "TURNTABLE_SUN_ELEV_DEG = math.degrees(math.asin(" in cell and "hero_sun_dir_stage" in cell, \
        "the orbit elevation is not derived from the measured sun direction"
    assert "TURNTABLE_ELEV_DEG = round(TURNTABLE_SUN_ELEV_DEG + HERO_PHASE_ANGLE_DEG" in cell, \
        "the orbit is not placed one phase target above the Sun, which is what makes its best frame as lit as the hero"
    assert "assert -90.0 < TURNTABLE_ELEV_DEG < 90.0" in cell, \
        "a Sun near the pole would solve to a plane no camera can orbit, and the run should say so rather than render it"


def test_the_solved_plane_is_lit_all_the_way_round_at_this_epoch():
    """The arithmetic the fix rests on, against the sun direction this run measured."""
    import math
    sun = (-0.34238530544860407, 0.0021224383958654298, -0.9395572350145156)
    phase_target = float(nbsource.knob_default("HERO_PHASE_ANGLE_DEG"))
    elev = math.degrees(math.asin(sun[2])) + phase_target
    shares = []
    for step in range(0, 360, 15):
        ce, se = math.cos(math.radians(elev)), math.sin(math.radians(elev))
        ca, sa = math.cos(math.radians(step)), math.sin(math.radians(step))
        dot = max(-1.0, min(1.0, ce * (ca * sun[0] + sa * sun[1]) + se * sun[2]))
        shares.append((1.0 + dot) / 2.0)
    assert min(shares) > 0.5, (
        f"the solved orbit leaves less than half the disc sunlit at its worst ({min(shares):.2f}), so the series "
        "still has a dark side all the way round")
    assert max(shares) > 0.85, f"the solved orbit never presents a properly lit frame ({max(shares):.2f})"


def test_the_presentation_azimuth_is_where_the_single_frame_jobs_look():
    """Not an arbitrary choice: it is the view three other jobs of this stage already render and measure."""
    jobs = capture_jobs()
    at_hero = [name for name, job in jobs.items()
               if camera_of(job).get("orbit_start_deg") in ("HERO_AZ_DEG", "35.0")
               and float(camera_of(job).get("orbit_span_deg", "0")) == 0]
    assert len(at_hero) >= 3, \
        f"only {at_hero} render a single frame at the presentation azimuth, so it is no longer the run's own lit view"


def test_a_turntable_of_any_length_still_spans_the_whole_orbit():
    """Phasing the series must not shorten it: the clip is a 360 degree turntable."""
    for name, job in capture_jobs().items():
        camera = camera_of(job)
        if not name.startswith("turntable"):
            continue
        assert float(camera["orbit_span_deg"]) == 360.0, \
            f"{name} spans {camera['orbit_span_deg']} degrees and is no longer a turntable"


def test_the_bar_the_series_answers_is_a_ratified_knob():
    bar = nbsource.knob_default("CAPTURE_MIN_LIT_FRACTION")
    assert 0 < bar < 0.05, f"a sunlit-pixel bar of {bar} is not a floor on a lit frame"


def test_the_test_profile_samples_few_enough_frames_to_matter():
    """If the reduced profile rendered a dense orbit this would be untestable in test mode, which is where it broke."""
    frames = nbsource.knob_default("TURNTABLE_FRAMES")
    text = frames if isinstance(frames, str) else str(frames)
    assert "4" in text, \
        f"the reduced profile no longer samples an orbit coarsely ({text}), so a phase-dependent bar would go unnoticed again"


def test_the_phase_angle_the_turntables_borrow_is_the_one_the_hero_is_measured_at():
    phase = nbsource.knob_default("HERO_PHASE_ANGLE_DEG")
    assert 0 < float(phase) < 90, \
        f"a phase angle of {phase} degrees is not a lit view: at 0 the camera is between the subject and the Sun, at 90 it is on the terminator"
