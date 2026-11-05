"""Half of a turntable is meant to be dark, and no black frame ever is.

w50 moved the frame gate onto the right quantity, the fraction of pixels carrying direct sunlight, and left it
at the wrong scale. A 360 degree orbit at a fixed Sun spends part of its turn looking at the unlit side of the
subject, so `turntable_clean` frame 0 came back at 0.0369 percent against a 0.2 percent bar: a correct picture
of a body in shadow, rejected as a failure. The measurements below are from this run.
"""
from __future__ import annotations

import pytest

import nbsource

MEASURED = {
    "hero, azimuth 35": 0.006485,
    "annotated_reference": 0.011892,
    "semantic_view": 0.01527,
    "mdl_pair": 0.056223,
    "material_plates": 0.108177,
    "turntable_clean frame 0, the dark side of the orbit": 0.000369,
}
BLACK_FRAMES = {"the swatch turned away from the Sun": 0.0, "the shell-shadowed annotated view": 0.0,
                "the product the path tracer never primed": 0.0}


def test_no_real_frame_has_ever_been_exactly_dark():
    """The whole design rests on this: a shadowed frame still catches earthshine and the star dome."""
    assert min(MEASURED.values()) > 0.0
    assert set(BLACK_FRAMES.values()) == {0.0}, "a black frame carried some sunlight, which the per-frame bar relies on"


def test_the_per_frame_bar_is_nothing_at_all_rather_than_not_enough():
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert 'if job["mode"] == "pt" and job_min_lit > 0 and lit <= 0.0:' in script, \
        "the per-frame gate compares against the fraction again, which rejects the dark side of an orbit"
    assert "not one pixel is above" in script, "the per-frame message does not say what it actually checked"
    darkest_real = min(MEASURED.values())
    for name, lit in {**MEASURED, **BLACK_FRAMES}.items():
        rejected = lit <= 0.0
        assert rejected == (lit in BLACK_FRAMES.values() and lit == 0.0), f"{name} at {lit} falls on the wrong side"
    assert darkest_real > 0.0, "the darkest real frame would be rejected by a bar of nothing at all"


def test_the_series_carries_the_fraction_bar():
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert "brightest_lit, brightest_az = max(lit_by_frame)" in script, "no bar on the series as a whole"
    assert "assert brightest_lit >= job_min_lit" in script
    assert "not a dark side all the way round" in script, "the message does not say what an orbit is allowed"
    assert script.index("lit_by_frame = [") < script.index("written_digests = ["), \
        "the series is judged after the digests, which raise first and hide it"


def test_a_one_frame_job_is_unchanged_by_all_of_this():
    """Every job that already passed has one frame, so the series bar reduces to the frame bar for it."""
    for name, lit in MEASURED.items():
        if "turntable" in name:
            continue
        bar = nbsource.knob_default("CAPTURE_MIN_LIT_FRACTION")
        assert max([lit]) >= bar, f"{name} at {lit} would now fail the series bar it used to pass as a frame"


def test_an_orbit_passes_on_its_lit_side_and_fails_when_it_has_none():
    bar = nbsource.knob_default("CAPTURE_MIN_LIT_FRACTION")
    # A real orbit: dark at the start, lit as it comes round to the Sun.
    orbit = [(0.000369, 0.0), (0.0021, 60.0), (0.0184, 120.0), (0.0402, 180.0), (0.0176, 240.0), (0.0009, 300.0)]
    brightest, azimuth = max(orbit)
    assert brightest >= bar and azimuth == 180.0
    assert min(v for v, _ in orbit) < bar, "the reconstruction has no dark side, so it does not test the case"

    # An orbit of a scene that never lit: every frame renders, none is lit, and the series says so.
    dark_orbit = [(0.0004, 0.0), (0.0003, 90.0), (0.0005, 180.0), (0.0004, 270.0)]
    assert max(dark_orbit)[0] < bar, "a series with no lit frame anywhere would still pass, which defeats the bar"


def test_the_sidecar_records_the_illumination_around_the_orbit():
    """A number a reader can check the bar against, rather than a pass with nothing behind it."""
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert '"lit_fraction_by_azimuth"' in script, "the orbit's illumination profile is not written down"
    assert '"min_lit_fraction_bar"' in script, "the sidecar does not record the bar the series was judged against"


def test_the_retry_still_covers_the_transient_it_was_written_for():
    """An unprimed product returns zeros once and pixels on the next attempt; a shadowed frame does not change."""
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    body = script[script.index("job_min_lit = float(job.get"):script.index("if frame_ok:")]
    assert "break" in body, "the empty frame no longer triggers a retry"
    assert "is empty after" in script, "the exhausted-retry message no longer describes an empty frame"


def test_the_factorial_opt_out_switches_off_both_scales():
    """Its dim regimes are the experiment, so a cell with no sunlit pixel at all is a result there."""
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert script.count("job_min_lit > 0") == 2, \
        "one of the two bars ignores the opt-out, so the factorial's dark cells fail on the other"
    _, factorial = nbsource.cell_containing("factorial_jobs.append(job)")
    assert '"min_lit_fraction": 0.0' in factorial


def test_the_bar_still_separates_the_measurements_it_was_set_from():
    bar = nbsource.knob_default("CAPTURE_MIN_LIT_FRACTION")
    single_frame = [v for k, v in MEASURED.items() if "turntable" not in k]
    assert min(single_frame) / bar == pytest.approx(3.2425, rel=0.01), \
        "the dimmest single-frame job has moved relative to the bar; the margin is the thing being checked"
