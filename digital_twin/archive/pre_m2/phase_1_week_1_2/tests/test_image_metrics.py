"""Image metrics and the display encode, on frames the tests construct with known content.

Every visual bar in the run is one of these functions applied to a rendered frame: the quality gates decide
whether a validation render counts as evidence, the structural similarity map is the samples-per-pixel study's
structural axis, and the host-side encode is what makes a scene-linear buffer comparable to a shipped PNG. On a
real frame each of them returns a plausible number whatever it computes, so they are exercised here on frames
whose answers are known in advance: a flat field, a frame that is entirely black, one that is entirely clipped,
and one whose subject sits inside a mask the test drew itself.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import nbsource

GATE_DEFAULTS = {name: nbsource.knob_default(name) for name in (
    "GATE_OCCUPANCY_MIN", "GATE_OCCUPANCY_MAX", "GATE_LUM_P50_MIN", "GATE_SHADOW_CLIP_MAX", "GATE_CONTRAST_MIN",
    "GATE_EDGE_DENSITY_MIN", "BASELINE_SAT_MAX", "BASELINE_EDGE_MAX", "GATE_OVERLAY_OCCLUSION_MAX",
    "GATE_EDGE_MAG_LEVEL", "BLACK_LEVEL", "SAT_LEVEL", "BASELINE_NONBG_MIN", "GATE_LIT_FRACTION_MIN")}

# The notebook derives its sunlit floor from the solar constant and the albedo floor (LIT_RADIANCE_FLOOR, about
# 4 W/m2/sr on this stage), and the radiometry tests own that derivation. What these tests need is a floor the
# frames they draw can sit either side of, so they state one and hand the gates the same number the gates use.
TEST_LIT_FLOOR = 4.0


def sunlit(frame, lit_mask=None):
    """The scene-linear companion of a test frame: every pixel the test means as sunlit sits above the floor.

    The gates decide what the sun reaches in physical units rather than from the display values, so a frame in
    these tests needs a radiance buffer beside it exactly as a rendered frame has one. By default the sunlit
    part is everything the frame drew, which is the ordinary case; a mask says otherwise, which is how a
    shadowed side is expressed.
    """
    floor = TEST_LIT_FLOOR
    drawn = frame.max(axis=2) > 0 if lit_mask is None else lit_mask
    return (drawn[..., None] * np.ones(3, dtype=np.float32) * floor * 10.0).astype(np.float32)


def gate_env(host_env, tmp_path, frames):
    """A namespace where the gate helpers read the ratified thresholds and a stub for the frame loader."""

    class _Plt:
        @staticmethod
        def imread(path):
            return frames[str(path)]

    env = dict(host_env)
    env.update(GATE_DEFAULTS)
    env["GATE_VIEW_THRESHOLDS"] = json.loads(nbsource.knob_default("GATE_VIEW_THRESHOLDS"))
    env["np"] = np
    env["LIT_RADIANCE_FLOOR"] = TEST_LIT_FLOOR
    env["plt"] = _Plt()
    env["Path"] = __import__("pathlib").Path
    env["dbackend"] = lambda *_args, **_kwargs: (env["np"], env["sndi"])
    return env


def draw_frame(width=256, height=192, subject_value=140, subject_box=(60, 40, 180, 150), seed=0):
    """A frame with a textured bright subject on a black field, which is the shape of every validation render."""
    rng = np.random.default_rng(seed)
    frame = np.zeros((height, width, 3), dtype=np.float32)
    x0, y0, x1, y1 = subject_box
    patch = rng.uniform(subject_value * 0.55, subject_value * 1.45, size=(y1 - y0, x1 - x0, 3))
    frame[y0:y1, x0:x1, :] = np.clip(patch, 0, 255) / 255.0
    return frame


@pytest.fixture
def gates(host_env, tmp_path):
    """The notebook's gate and content-metric functions over a frame table the test fills in."""
    frames = {}
    env = gate_env(host_env, tmp_path, frames)
    fns = nbsource.load_functions(["image_quality_gates", "image_content_metrics"], env)
    return fns, frames


def test_a_well_formed_validation_render_passes_every_gate(gates):
    """The pass case has to exist, or the failures below could all be for the wrong reason."""
    fns, frames = gates
    frames["good.png"] = draw_frame()
    result = fns["image_quality_gates"]("good.png", sunlit(frames["good.png"]))
    assert result["gates_ok"], result["checks"]
    assert GATE_DEFAULTS["GATE_OCCUPANCY_MIN"] <= result["occupancy"] <= GATE_DEFAULTS["GATE_OCCUPANCY_MAX"]
    assert result["subject_source"] == "pixels the renderer put geometry in"
    assert result["lit_fraction"] == pytest.approx(1.0), "everything this frame drew is in sunlight"


def test_an_empty_frame_fails_on_occupancy_and_luminance(gates):
    """A render that produced nothing is the most common real failure, and it must not score as evidence."""
    fns, frames = gates
    frames["black.png"] = np.zeros((64, 64, 3), dtype=np.float32)
    result = fns["image_quality_gates"]("black.png", np.zeros((64, 64, 3), dtype=np.float32))
    assert not result["gates_ok"]
    assert result["checks"]["occupancy_in_range"] is False
    assert result["checks"]["sunlit_fraction_floor"] is False
    assert result["checks"]["median_luminance_floor"] is False
    assert result["occupancy"] == 0.0


def test_a_blown_out_frame_fails_the_saturation_cap(gates):
    """An exposure error that clips the subject destroys exactly the information the frame is evidence of."""
    fns, frames = gates
    frame = draw_frame()
    frame[40:150, 60:180, :] = 1.0
    frames["blown.png"] = frame
    result = fns["image_quality_gates"]("blown.png", sunlit(frame))
    assert result["highlight_sat_frac"] > GATE_DEFAULTS["BASELINE_SAT_MAX"]
    assert result["checks"]["highlight_sat_cap"] is False
    assert not result["gates_ok"]


def test_a_subject_running_off_the_edge_fails_the_frustum_margin(gates):
    """Geometry touching the border means the camera cropped the subject, so the framing is not what it claims."""
    fns, frames = gates
    frames["cropped.png"] = draw_frame(subject_box=(0, 0, 120, 192))
    result = fns["image_quality_gates"]("cropped.png", sunlit(frames["cropped.png"]))
    assert result["frustum_margin_clip"] > GATE_DEFAULTS["BASELINE_EDGE_MAX"]
    assert result["checks"]["frustum_margin_cap"] is False


def test_a_flat_subject_fails_the_contrast_floor_and_carries_only_its_silhouette(gates):
    """A frame of one constant colour has no structure to inspect, whatever its brightness.

    Its edge density is not zero, and should not be: the patch still has an outline against the black field, so
    the silhouette is real structure. What distinguishes it from a render of actual geometry is that the
    silhouette is all there is, which is what the comparison below measures.
    """
    fns, frames = gates
    frame = np.zeros((192, 256, 3), dtype=np.float32)
    frame[40:150, 60:180, :] = 0.55
    frames["flat.png"] = frame
    frames["textured.png"] = draw_frame(subject_box=(60, 40, 180, 150))
    result = fns["image_quality_gates"]("flat.png", sunlit(frames["flat.png"]))
    textured = fns["image_quality_gates"]("textured.png", sunlit(frames["textured.png"]))
    assert result["local_contrast"] < GATE_DEFAULTS["GATE_CONTRAST_MIN"]
    assert result["checks"]["local_contrast_floor"] is False
    assert not result["gates_ok"]
    assert result["edge_density"] < textured["edge_density"] / 4, \
        f"a flat patch carries only its outline ({result['edge_density']:.3f}) against a textured subject's {textured['edge_density']:.3f}"


def test_a_supplied_target_mask_is_the_subject_rather_than_the_bright_pixels(gates):
    """Scoring the mask instead of the luminance is what stops the sky from being measured as the target.

    The two disagree on purpose here: the mask covers a dim part of the frame, so a luminance-thresholded
    subject would report a different occupancy and a different median. The mask is the segmentation output, so
    it is the definition that belongs in the record.
    """
    fns, frames = gates
    frame = draw_frame(subject_value=200)
    frame[20:40, 20:40, :] = 0.12
    frames["masked.png"] = frame
    mask = np.zeros(frame.shape[:2], dtype=bool)
    mask[20:40, 20:40] = True
    masked = fns["image_quality_gates"]("masked.png", sunlit(frame), target_mask=mask)
    unmasked = fns["image_quality_gates"]("masked.png", sunlit(frame))
    assert masked["subject_source"] == "segmentation silhouette"
    assert masked["occupancy"] == pytest.approx(mask.mean())
    assert masked["occupancy"] < unmasked["occupancy"]
    assert masked["lum_p50"] < unmasked["lum_p50"], "the dim masked subject must score dimmer than the bright frame"


def test_the_safety_zone_view_uses_its_own_thresholds_and_its_own_extra_check(gates):
    """The per-view layer exists because an overlay view is not a scientific frame, and it adds a bar of its own."""
    fns, frames = gates
    frames["zone.png"] = draw_frame(subject_value=60, subject_box=(100, 80, 130, 110))
    zone = np.zeros((192, 256), dtype=bool)
    zone[80:110, 100:130] = True
    scientific = fns["image_quality_gates"]("zone.png", sunlit(frames["zone.png"]), view="scientific_validation")
    safety = fns["image_quality_gates"]("zone.png", sunlit(frames["zone.png"]), view="safety_zone", zone_mask=zone)
    assert scientific["thresholds"]["occupancy_min"] == GATE_DEFAULTS["GATE_OCCUPANCY_MIN"]
    assert safety["thresholds"]["occupancy_min"] == 0.02, "the safety view's own floor must override the global one"
    assert "overlay_occlusion_cap" in safety["checks"] and "overlay_occlusion_cap" not in scientific["checks"]
    assert safety["overlay_frac"] > 0.0


def test_a_body_seen_from_its_shadowed_side_fails_on_the_light_and_not_on_the_geometry(gates):
    """The failure the whole-observatory views actually had, and the one shape of it a gate must not confuse.

    A body in sunlight against a sky eight decades darker has a far side that is correctly black. Measured on
    the pixels above the black level, the subject is only the sunlit sliver of itself: the observatory covered
    8.5 percent of the hero frame in geometry and 4.8 percent in light, against an occupancy floor of 8. This
    frame is built the same way, a large silhouette with a twentieth of it lit, and the gate has to say that the
    lighting geometry is wrong rather than that the observatory is missing or underexposed.
    """
    fns, frames = gates
    frame = np.zeros((192, 256, 3), dtype=np.float32)
    rng = np.random.default_rng(7)
    silhouette = np.zeros(frame.shape[:2], dtype=bool)
    silhouette[40:150, 40:200] = True
    lit = np.zeros_like(silhouette)
    lit[40:150, 40:48] = True  # a twentieth of the silhouette, on the side the sun is on
    frame[lit] = np.clip(rng.uniform(0.45, 0.85, size=(int(lit.sum()), 3)), 0, 1)
    frames["terminator.png"] = frame
    result = fns["image_quality_gates"]("terminator.png", sunlit(frame, lit), target_mask=silhouette)
    assert result["occupancy"] == pytest.approx(silhouette.mean()), "occupancy is the geometry, not the part of it that is lit"
    assert result["checks"]["occupancy_in_range"] is True, "the subject is present and framed; that is what occupancy asks"
    assert result["lit_fraction"] == pytest.approx(lit.sum() / silhouette.sum(), rel=1e-6)
    assert result["checks"]["sunlit_fraction_floor"] is False, "a twentieth of the silhouette in sunlight is the finding"
    assert result["checks"]["median_luminance_floor"] is True, \
        "the median is measured on the sunlit part, which is exposed correctly; the shaded side is not an exposure error"
    assert result["statistics_measured_on"] == "sunlit silhouette"
    assert not result["gates_ok"]


def test_a_star_background_does_not_count_as_the_subject_running_off_the_frame(gates):
    """The hero composite's only failure: a frustum margin measured on every pixel above black.

    The presentation frame is the render composited over a star field, so the pixels above the black level
    reach every border of it while the observatory's silhouette touches none. Measured on the silhouette, which
    is what the check is about, the margin is zero.
    """
    fns, frames = gates
    rng = np.random.default_rng(11)
    frame = rng.uniform(0.02, 0.06, size=(192, 256, 3)).astype(np.float32)  # the star field
    silhouette = np.zeros(frame.shape[:2], dtype=bool)
    silhouette[60:130, 80:170] = True
    frame[silhouette] = np.clip(rng.uniform(0.3, 0.9, size=(int(silhouette.sum()), 3)), 0, 1)
    frames["hero.png"] = frame
    composited = fns["image_quality_gates"]("hero.png", sunlit(frame, silhouette), target_mask=silhouette, view="presentation")
    assert composited["frustum_margin_clip"] == 0.0, "the silhouette touches no border, so nothing is cropped"
    assert composited["checks"]["frustum_margin_cap"] is True
    assert composited["gates_ok"], composited["checks"]


def test_a_frame_with_no_scene_linear_companion_is_refused_rather_than_guessed(gates):
    """Whether a pixel carries sunlight is a physical question, and an 8-bit proxy would answer a different one."""
    fns, frames = gates
    frames["orphan.png"] = draw_frame()
    with pytest.raises(AssertionError, match="scene-linear"):
        fns["image_quality_gates"]("orphan.png", np.zeros((0,), dtype=np.float32))
    with pytest.raises(AssertionError, match="not the same frame"):
        fns["image_quality_gates"]("orphan.png", np.zeros((8, 8, 3), dtype=np.float32))


def test_the_content_metrics_agree_with_the_frame_they_are_given(gates):
    """The baseline content check is a cheaper gate over the same frame, and the two must not contradict."""
    fns, frames = gates
    frames["content.png"] = draw_frame()
    metrics = fns["image_content_metrics"]("content.png")
    assert metrics["content_ok"]
    assert metrics["nonbg_frac"] == pytest.approx(1.0 - metrics["black_frac"], abs=1e-6)
    assert metrics["p01"] <= metrics["p50"] <= metrics["p99"]

    frames["empty.png"] = np.zeros((64, 64, 3), dtype=np.float32)
    empty = fns["image_content_metrics"]("empty.png")
    assert not empty["content_ok"] and empty["nonbg_frac"] == 0.0


@pytest.fixture
def ssim(host_env):
    env = dict(host_env)
    env["dbackend"] = lambda *_args, **_kwargs: (env["np"], env["sndi"])
    return nbsource.load_function("ssim_map", env)


def test_structural_similarity_is_one_on_a_frame_against_itself(ssim):
    """The definition's fixed point, and the value the study's convergence is measured toward."""
    rng = np.random.default_rng(1)
    frame = rng.uniform(0, 1, size=(96, 96))
    same = ssim(frame, frame, 7)
    assert float(np.abs(same - 1.0).max()) < 1e-6


def test_structural_similarity_falls_with_noise_and_is_symmetric(ssim):
    """Monotonicity in the perturbation is the only property the study relies on."""
    rng = np.random.default_rng(2)
    frame = np.clip(rng.uniform(0.2, 0.8, size=(128, 128)) + 0.3 * np.sin(np.linspace(0, 12, 128))[:, None], 0, 1)
    scores = []
    for scale in (0.0, 0.01, 0.05, 0.2, 0.6):
        noisy = np.clip(frame + rng.normal(scale=scale, size=frame.shape), 0, 1)
        scores.append(float(ssim(frame, noisy, 7).mean()))
    assert scores == sorted(scores, reverse=True), f"similarity must fall as noise grows: {scores}"
    assert scores[0] > 0.999, f"a frame against itself must score one, got {scores[0]:.4f}"
    assert scores[-1] < 0.5, f"heavy noise must destroy the structural score, got {scores[-1]:.4f}"
    forward = ssim(frame, np.roll(frame, 3, axis=0), 7)
    backward = ssim(np.roll(frame, 3, axis=0), frame, 7)
    assert np.allclose(forward, backward, atol=1e-12), "structural similarity is symmetric in its arguments"


def test_structural_similarity_stays_inside_its_bounds(ssim):
    """Values outside minus one to one mean the stability constants or the variances went wrong."""
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 1, size=(64, 64))
    b = 1.0 - a
    for window in (3, 7, 11):
        values = ssim(a, b, window)
        assert float(values.min()) >= -1.0 - 1e-9 and float(values.max()) <= 1.0 + 1e-9


@pytest.fixture
def encode(host_env):
    env = dict(host_env)
    env["EXPOSURE_SCALE"] = 4.0
    env["TONEMAP_WHITE_SCALE"] = nbsource.knob_default("TONEMAP_WHITE_SCALE")
    env["DISPLAY_TRANSFER"] = nbsource.knob_default("DISPLAY_TRANSFER")
    return nbsource.load_function("encode_display_host", env)


def test_the_display_encode_is_monotone_and_lands_on_the_right_endpoints(encode):
    """This is the transform that makes a scene-linear buffer comparable to a shipped frame."""
    linear = np.linspace(0, 40, 400, dtype=np.float32)[:, None].repeat(3, axis=1)[None, ...]
    encoded = encode(linear)
    channel = encoded[0, :, 0].astype(int)
    assert channel[0] == 0, "zero radiance must encode to black"
    assert np.all(np.diff(channel) >= 0), "a brighter pixel can never encode darker"
    assert channel[-1] > 240, "a strongly lit pixel must approach white"
    assert encoded.dtype == np.uint8 and encoded.shape[-1] == 3


def test_negative_radiance_is_clamped_rather_than_encoded(encode):
    """Path tracers do emit small negative values, and a negative pixel would wrap through the cast."""
    encoded = encode(np.full((4, 4, 3), -5.0, dtype=np.float32))
    assert np.all(encoded == 0)


def test_the_transfer_is_the_srgb_curve_the_reports_claim(encode):
    """The reports state an sRGB display encode, so the curve's own definition is the check.

    The tone map runs first, so the test inverts it to find the linear value that reaches a chosen tone-mapped
    level, then asserts the encode puts that level where the sRGB standard says it goes. Getting this wrong
    shifts every published frame's midtones while leaving both endpoints correct.
    """
    white = float(nbsource.knob_default("TONEMAP_WHITE_SCALE"))
    target = 0.5
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        x = mid * 4.0
        tone = x * (1.0 + x / (white * white)) / (1.0 + x)
        lo, hi = (mid, hi) if tone < target else (lo, mid)
    expected = 1.055 * target ** (1 / 2.4) - 0.055
    encoded = encode(np.full((2, 2, 3), (lo + hi) / 2, dtype=np.float32))
    assert int(encoded[0, 0, 0]) == pytest.approx(round(expected * 255), abs=1), \
        f"sRGB should place a tone-mapped {target} at {expected * 255:.1f}, got {encoded[0, 0, 0]}"
