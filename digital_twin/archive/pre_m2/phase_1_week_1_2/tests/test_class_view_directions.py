"""Where a class-targeted view is allowed to look, and what lights it when it gets there.

The primary mirror's class view came back at 0.02 percent of frame, 89 pixels, with two of eighteen segments
separable, and its direction search reported that none of twenty-five candidates beat the seed. The numbers
below are that run's own record: `runs/20260809T160250Z_test/outputs/reports/class_visibility.json`, the
frame's sidecar, and the delivered stage the run rendered.

Two facts explain it together. A job that names a phase angle is placed by `sun_relative_offset`, which reads
the azimuth and never the elevation, so the search covered a circle thirty degrees from the Sun rather than a
sphere. And the primary mirror is the one component guaranteed not to be on that circle: it faces 123 degrees
away from the light because the sunshield exists to keep it there.
"""
from __future__ import annotations

import ast
import math

import pytest

import nbsource

# Measured on runs/20260809T160250Z_test: the delivered stage, and the frame the mirror's class view produced.
MIRROR_SLAB = {"x": (0.85, 1.26), "y": (-3.05, 3.05), "z": (2.98, 9.57)}
MIRROR_CENTRE = (1.0556601938122103, 2.5631698697514693e-05, 6.274577666352427)
SUN_DIR_AT_HERO_EPOCH = (-0.5496644107167478, 0.8353851302299462, 0.0008483997323705159)
AS_THE_CONE_SAW_IT = {"target_frac": 0.00022, "target_px": 89, "instances_visible": 2, "instances_in_class": 18,
                      "az_deg": 35.0, "elev_deg": 25.0, "candidates": 25}
# The same frame's radiometry, which is what a camera-mounted light has to be judged against: the Sun this run
# authored, the radiance a lit surface returned under it (the frame's 99th percentile, not its specular maximum
# of 599), and the floor the run uses to decide whether a frame holds light.
SUN_INTENSITY = 227058.40815315768
LIT_SURFACE_RADIANCE_W_M2_SR = 39.1979
LIT_FLOOR_W_M2_SR = 4.005713779237472
CAPTURE_PHASE_DEG = 30.0


def capture_fragment(start, end):
    """One block of the capture script, by the lines that open and close it."""
    _, src = nbsource.embedded_script("CAPTURE_SCRIPT")
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


def sun_relative_offset(az_deg, phase_deg, sun_dir):
    """The notebook's placement, as arithmetic on plain tuples."""
    s = _unit(sun_dir)
    ref = (0.0, 0.0, 1.0) if abs(s[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = _unit(_cross(s, ref))
    v = _unit(_cross(s, u))
    p, a = math.radians(phase_deg), math.radians(az_deg)
    return _unit(tuple(s[i] * math.cos(p) + (u[i] * math.cos(a) + v[i] * math.sin(a)) * math.sin(p) for i in range(3)))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = math.sqrt(sum(c * c for c in a))
    return tuple(c / n for c in a)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_the_placement_on_a_phase_cone_never_reads_the_elevation():
    """The defect at its source: in the phase branch `el` is computed and then not used."""
    block = capture_fragment("        az = math.radians(az_deg)", "        eye = center + offset * distance")
    assert "if job_phase_deg is not None:" in block, "the phase branch is gone, so this test no longer describes the code"
    phase_branch = block.split("if job_phase_deg is not None:")[1].split("elif")[0].strip()
    names = {n.id for n in ast.walk(ast.parse(phase_branch)) if isinstance(n, ast.Name)}
    assert "el" not in names and "elev" not in names, \
        "the phase branch now reads the elevation, which would make the cone a sphere and this whole module unnecessary"
    assert "az_deg" in names, "the azimuth is the one coordinate the cone leaves free, and it is no longer read"


def test_every_direction_on_the_cone_is_thirty_degrees_from_the_sun():
    """So a search across the cone varies the aspect and nothing else, which is what it is for."""
    for az in range(0, 360, 15):
        d = sun_relative_offset(az, CAPTURE_PHASE_DEG, SUN_DIR_AT_HERO_EPOCH)
        assert math.degrees(math.acos(_dot(d, _unit(SUN_DIR_AT_HERO_EPOCH)))) == pytest.approx(CAPTURE_PHASE_DEG, abs=1e-6)


def test_the_primary_mirror_faces_away_from_the_light_by_design():
    """The mirror is a slab a third of a unit thick facing along x, and the Sun is behind it."""
    thickness = MIRROR_SLAB["x"][1] - MIRROR_SLAB["x"][0]
    span = min(MIRROR_SLAB["y"][1] - MIRROR_SLAB["y"][0], MIRROR_SLAB["z"][1] - MIRROR_SLAB["z"][0])
    assert thickness < span / 10, "the mirror is not a slab in these measurements, so its facing is not the x axis"
    face_to_sun_deg = math.degrees(math.acos(_dot((1.0, 0.0, 0.0), _unit(SUN_DIR_AT_HERO_EPOCH))))
    assert face_to_sun_deg == pytest.approx(123.3, abs=0.1)
    # Which is more than a cone half-angle away from every direction the cone search could reach.
    assert face_to_sun_deg - CAPTURE_PHASE_DEG > 90.0, \
        "the mirror face is reachable from the phase cone, so the cone does not explain the empty frame"


def test_the_frame_that_search_produced_is_the_one_in_the_record():
    """The failure this module answers, stated as the run stated it."""
    assert AS_THE_CONE_SAW_IT["target_frac"] < nbsource.knob_default("CLASS_VIEW_MIN_TARGET_FRAC")
    assert AS_THE_CONE_SAW_IT["instances_visible"] < AS_THE_CONE_SAW_IT["instances_in_class"]
    assert AS_THE_CONE_SAW_IT["az_deg"] == 35.0 and AS_THE_CONE_SAW_IT["elev_deg"] == 25.0, \
        "the search kept the seed direction, which is what a search that measures nothing does"


def candidate_directions(job_phase_deg):
    """The candidate list the capture script builds, run on its own terms."""
    block = capture_fragment('        az_step = float(CFG["angle_search_az_step_deg"])',
                             "        best_az, best_elev, best_frac = seed_az")
    env = {"CFG": {"angle_search_az_step_deg": nbsource.knob_default("CLASS_VIEW_SEARCH_AZ_STEP_DEG"),
                   "angle_search_elevs_deg": nbsource.knob_default("CLASS_VIEW_SEARCH_ELEVS_DEG")},
           "job_phase_deg": job_phase_deg, "seed_az": 35.0, "seed_elev": 25.0, "float": float, "str": str,
           "range": range, "int": int, "round": round, "len": len}
    exec(compile(ast.parse(_dedent(block)), "<candidates>", "exec"), env)
    return env["candidates"], env["search_frame"]


def _dedent(block):
    lines = [line[8:] if line.startswith(" " * 8) else line for line in block.splitlines()]
    return "\n".join(lines)


def test_a_cone_search_measures_each_of_its_directions_once():
    """On a cone the elevation moves nothing, so pairing elevations with azimuths pays three times for one look."""
    candidates, frame = candidate_directions(CAPTURE_PHASE_DEG)
    placed = {sun_relative_offset(az, CAPTURE_PHASE_DEG, SUN_DIR_AT_HERO_EPOCH) for az, _elev in candidates}
    assert len(placed) == len(candidates), "two candidates place the camera in the same spot"
    assert "cone" in frame and "elevation does not move the camera" in frame, \
        f"the log line does not say the search is on a cone: {frame}"


def test_a_stage_search_covers_the_sphere_it_reports():
    candidates, frame = candidate_directions(None)
    elevs = sorted({elev for _az, elev in candidates})
    bands = sorted(float(v) for v in str(nbsource.knob_default("CLASS_VIEW_SEARCH_ELEVS_DEG")).split(","))
    azimuths = int(round(360.0 / nbsource.knob_default("CLASS_VIEW_SEARCH_AZ_STEP_DEG")))
    assert len(candidates) == 1 + azimuths * len(bands), \
        f"{len(candidates)} candidates is not the seed plus {azimuths} azimuths across {len(bands)} bands"
    # No direction on the sphere is far from a searched band: the worst case is the pole.
    worst = max(min(abs(target - band) for band in bands) for target in range(-90, 91))
    assert worst <= 15.0, f"a direction {worst} degrees from every searched band can hide a component from this search"
    assert set(bands) <= set(elevs), "the search does not use the bands the knob declares"
    assert "stage directions" in frame, f"the log line does not say the search is in the stage frame: {frame}"


def test_the_class_views_ask_for_the_stage_frame_and_carry_their_own_light():
    _, cell = nbsource.cell_containing('"name": f"class_view_')
    assert '"phase_angle_deg": None' in cell, \
        "the class views take the run's phase angle again, which puts their search back on the Sun cone"
    assert '"fill_solar_frac": CLASS_VIEW_FILL_SOLAR_FRAC' in cell, \
        "a class view of a component in permanent shade renders black without a light of its own"


def test_the_light_is_quoted_against_the_sun_and_clears_the_runs_own_floor():
    """A bare intensity cannot be judged; a share of this run's Sun can.

    The frame that failed measured 39.2 W/m2/sr at its 99th percentile with the Sun at 227058, so a lit surface
    returns about 1.7e-4 of the intensity that falls on it. A fill of a few thousand would have read below the
    4.0 floor the same run uses to decide whether a frame holds light at all.
    """
    response = LIT_SURFACE_RADIANCE_W_M2_SR / SUN_INTENSITY
    frac = nbsource.knob_default("CLASS_VIEW_FILL_SOLAR_FRAC")
    assert 0 < frac <= 1.0, "a camera light brighter than the Sun it is quoted against is not evidence of anything"
    assert SUN_INTENSITY * frac * response > 5 * LIT_FLOOR_W_M2_SR, \
        "a surface facing this light lands near the floor, so the shaded class views stay too dark to read"
    assert 15000.0 * response < LIT_FLOOR_W_M2_SR, \
        "the reconstruction no longer shows why the fill has to be quoted against the Sun rather than guessed"


def test_the_light_is_resolved_from_the_sun_the_run_authored():
    _, src = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert 'float(environment["sun"]["intensity"]) * float(job["fill_solar_frac"])' in src, \
        "the share is no longer taken from the Sun this job authored, so it is a bare number again"
    assert 'fill.CreateIntensityAttr(fill_intensity)' in src, \
        "the light is authored from something other than the resolved intensity"


def test_the_light_is_declared_in_the_frame_record():
    """It is a presentation light, so every frame it touches says so and no radiometric claim rests on it."""
    _, src = nbsource.embedded_script("CAPTURE_SCRIPT")
    block = capture_fragment('"presentation_lights"', '"render_mode": render_mode_used')
    assert '"fill_intensity": round(fill_intensity, 3)' in block, \
        "the sidecar records what the job asked for rather than what lit the frame"
    assert '"fill_solar_frac"' in block and "not a measurement of the epoch illumination" in block, \
        "the record no longer lets a reader tell a frame lit by the epoch Sun from one lit by the camera"
    assert src.count('"presentation_lights"') == 1, "a second frame record would need the same treatment"
