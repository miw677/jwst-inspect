"""What makes a captured frame acceptable: sunlight in it, not brightness averaged over it.

`semantic_view` was rejected three times with a display mean of 1.54 against a bar of 2.0, while 1.7 percent of
its pixels were above the run's own sunlit radiance floor. The mean measures how much of the frame the subject
fills, which is a property of the framing, so every job the bar inconvenienced had been exempted from it one at
a time until six of eleven carried `"min_mean": 0.0`.
"""
from __future__ import annotations

import numpy as np
import pytest

import nbsource

# Frames this scene set produced, all with the same 4.0057 W/m2/sr sunlit floor.
FRAMES = {
    "material_plates": {"lit_fraction": 0.108177, "linear_max": 1336.6666, "display_mean": None},
    "mdl_pair": {"lit_fraction": 0.056223, "linear_max": 630.0, "display_mean": None},
    "semantic_view": {"lit_fraction": 0.0168, "linear_max": None, "display_mean": 1.54},
    "the black frame the swatches used to give": {"lit_fraction": 0.0, "linear_max": 0.0, "display_mean": 0.002},
}
LIT_FLOOR_W_M2_SR = 4.005713779237472
OLD_MEAN_BAR = 2.0


def measure_lit_fraction(linear, lit_floor):
    """The notebook's own measurement, as arithmetic: the share of pixels whose luminance clears the floor."""
    lum = np.asarray(linear, dtype=np.float32)[..., :3].mean(axis=2)
    finite = lum[np.isfinite(lum)]
    return 0.0 if finite.size == 0 else float((finite > lit_floor).mean())


def test_the_mean_rejected_a_frame_that_had_sunlight_in_it():
    frame = FRAMES["semantic_view"]
    assert frame["display_mean"] < OLD_MEAN_BAR, "the reconstruction does not reproduce the rejection"
    assert frame["lit_fraction"] > 0, "the rejected frame really was empty, and there is nothing here to fix"


def test_the_bar_separates_every_real_frame_from_every_black_one():
    bar = nbsource.knob_default("CAPTURE_MIN_LIT_FRACTION")
    real = [v["lit_fraction"] for k, v in FRAMES.items() if v["lit_fraction"] > 0]
    black = [v["lit_fraction"] for v in FRAMES.values() if v["lit_fraction"] == 0]
    assert black, "no black frame in the record, so the bar is only tested from one side"
    assert max(black) < bar < min(real), (
        f"the bar {bar} does not sit between the black frames {black} and the dimmest real frame {min(real)}")
    assert min(real) / bar >= 5, "the dimmest real frame is within a factor of five of the bar, which is too close"


def test_the_measurement_is_a_count_of_sunlit_pixels():
    """An empty frame, a frame lit over a tenth of itself, and a bright frame that is mostly empty sky."""
    empty = np.zeros((64, 64, 3), dtype=np.float32)
    assert measure_lit_fraction(empty, LIT_FLOOR_W_M2_SR) == 0.0

    lit = np.zeros((100, 100, 3), dtype=np.float32)
    lit[:10, :, :] = 500.0
    assert measure_lit_fraction(lit, LIT_FLOOR_W_M2_SR) == pytest.approx(0.10)

    # The case the mean gets wrong: a small, very bright subject against black sky. The mean is dominated by the
    # sky and the lit fraction is not.
    subject = np.zeros((100, 100, 3), dtype=np.float32)
    subject[:2, :2, :] = 4000.0
    assert measure_lit_fraction(subject, LIT_FLOOR_W_M2_SR) == pytest.approx(0.0004)
    assert float(subject.mean()) < OLD_MEAN_BAR, "the reconstruction does not show the mean failing a lit subject"


def test_a_frame_of_noise_below_the_floor_is_still_empty():
    """The floor is a radiance, so sensor-scale nonsense does not pass for sunlight."""
    dim = np.full((64, 64, 3), LIT_FLOOR_W_M2_SR * 0.5, dtype=np.float32)
    assert measure_lit_fraction(dim, LIT_FLOOR_W_M2_SR) == 0.0


def test_the_gate_in_the_capture_script_reads_the_lit_fraction():
    _, script = nbsource.embedded_script("CAPTURE_SCRIPT")
    assert 'job_min_lit = float(job.get("min_lit_fraction", min_lit_fraction))' in script
    # w52 split this across the two scales it belongs at: nothing at all, per frame, and the fraction over the
    # series. tests/test_orbit_illumination.py is where that split is pinned.
    assert 'if job["mode"] == "pt" and job_min_lit > 0 and lit <= 0.0:' in script
    assert "assert brightest_lit >= job_min_lit" in script
    assert "job_min_mean" not in script and "min_mean" not in script, \
        "the display-mean gate is still in the capture script"
    assert "chr(108) + chr(105)" not in script, "the obfuscated spelling of lit_fraction is still there"
    assert "what an unrendered frame looks like rather than what a shadowed one does" in script, \
        "the failure still calls the frame empty without saying in what sense"


def test_the_exemptions_are_gone_except_the_one_with_an_argument():
    _, cell = nbsource.cell_containing("presentation_jobs = [")
    # The defaults block in this same cell is where the bar is set; the job list is where it would be dodged.
    job_list = cell[cell.index("presentation_jobs = ["):cell.index("capture_job_list = ")]
    assert '"min_mean"' not in job_list, "a capture job still carries the retired gate"
    assert '"min_lit_fraction"' not in job_list, (
        "a capture job exempts itself from the new gate; the point of a physical bar is that every job takes it")

    _, factorial = nbsource.cell_containing("factorial_jobs.append(job)")
    assert '"min_lit_fraction": 0.0' in factorial, "the factorial's exemption was dropped rather than argued"
    assert "this experiment's measurement rather than a bar" in factorial, \
        "the factorial's exemption is a bare zero again, with no argument for why it is one"


def test_the_bar_is_a_documented_knob_carrying_its_measurements():
    _, cell = nbsource.cell_containing("CAPTURE_MIN_LIT_FRACTION = knob(")
    declaration = cell.split("CAPTURE_MIN_LIT_FRACTION = knob(")[1][:1600]
    for measured in ("0.1082", "0.0562", "0.0168", "0.0000"):
        assert measured in declaration, f"the note does not carry the measured {measured} the bar was set against"
    assert "CAPTURE_MIN_MEAN" not in cell, "the retired knob is still registered"
