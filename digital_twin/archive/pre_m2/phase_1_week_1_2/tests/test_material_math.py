"""The Blinn-to-microfacet calibration, against properties the mapping must have to mean anything.

These are the functions that decide what roughness a recorded Maya eccentricity becomes, so an error
here is a wrong material on every gold surface in the digital twin, silently. The checks are analytic:
a normalised distribution integrates to one over projected solid angle, a wider slope distribution
produces a wider lobe, the half-width interpolation lands where the profile actually crosses half its
peak, and the GGX width the matcher picks for a Beckmann lobe reproduces that lobe's half-width.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import nbsource

GRID = {"NDF_MATCH_THETA_SAMPLES": 4096, "NDF_MATCH_ALPHA_MIN": 0.01, "NDF_MATCH_ALPHA_MAX": 1.5, "NDF_MATCH_ALPHA_STEPS": 600}


@pytest.fixture(scope="module")
def ndf(host_env):
    """The notebook's lobe functions over the same half-angle grid the notebook builds."""
    env = dict(host_env)
    cp = env["cp"]
    theta = np.linspace(0.0, math.pi / 2.0 * 0.999, GRID["NDF_MATCH_THETA_SAMPLES"], dtype=np.float64)
    env.update({"_theta": theta, "_cos": np.cos(theta), "_sin": np.sin(theta),
                "_weight": np.cos(theta) * np.sin(theta),
                "_alpha_grid": np.logspace(math.log10(GRID["NDF_MATCH_ALPHA_MIN"]), math.log10(GRID["NDF_MATCH_ALPHA_MAX"]),
                                           GRID["NDF_MATCH_ALPHA_STEPS"], dtype=np.float64)})
    assert cp.asnumpy(theta) is not None
    return nbsource.load_functions(["beckmann_ndf", "ggx_ndf", "hwhm_of", "match_beckmann_to_ggx", "smith_g2"], env), env


def test_both_distributions_normalise_over_projected_solid_angle(ndf):
    """A normal distribution function integrates to one against cos(theta) sin(theta) dtheta times 2 pi."""
    fns, env = ndf
    theta, weight = env["_theta"], env["_weight"]
    dtheta = float(theta[1] - theta[0])
    for m in (0.1, 0.3, 0.6):
        integral = 2 * math.pi * float((fns["beckmann_ndf"](m) * weight).sum()) * dtheta
        assert integral == pytest.approx(1.0, rel=2e-3), f"Beckmann at m={m} integrates to {integral}"
    for alpha in (0.05, 0.2, 0.5):
        integral = 2 * math.pi * float((fns["ggx_ndf"](alpha)[0] * weight).sum()) * dtheta
        assert integral == pytest.approx(1.0, rel=2e-3), f"GGX at alpha={alpha} integrates to {integral}"


def test_wider_slope_distribution_gives_wider_lobe(ndf):
    """Half-width must increase with the RMS slope, or the calibration inverts roughness."""
    fns, _ = ndf
    widths = [fns["hwhm_of"](fns["beckmann_ndf"](m)) for m in (0.05, 0.1, 0.2, 0.4, 0.8)]
    assert widths == sorted(widths), f"Beckmann half-widths are not monotonic in slope: {widths}"
    ggx_widths = [fns["hwhm_of"](fns["ggx_ndf"](a)[0]) for a in (0.02, 0.05, 0.1, 0.3, 0.6)]
    assert ggx_widths == sorted(ggx_widths), f"GGX half-widths are not monotonic in alpha: {ggx_widths}"


def test_half_width_interpolation_lands_on_the_half_peak_crossing(ndf):
    """hwhm_of interpolates, so its answer must sit between the two samples that bracket the crossing."""
    fns, env = ndf
    theta = env["_theta"]
    profile = fns["beckmann_ndf"](0.2)
    width = fns["hwhm_of"](profile)
    index = int(np.searchsorted(theta, width))
    assert 0 < index < len(theta)
    half = float(profile[0]) / 2.0
    assert float(profile[index - 1]) >= half >= float(profile[index]), "the reported half-width does not bracket the half-peak crossing"


def test_the_match_recovers_alpha_close_to_the_rms_slope(ndf):
    """Across the recorded range the best-fitting GGX width comes out within a few percent of the Beckmann slope.

    This is the substantive claim the conversion rests on, and it is worth pinning because it is not obvious:
    the two distributions are different functions, yet the width that fits best is the slope itself to inside
    7 percent. If a change to the grid, the weighting, or the residual definition broke that, every mapped
    roughness would shift while the residual stayed small enough to look healthy.
    """
    fns, _ = ndf
    for m in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        alpha = fns["match_beckmann_to_ggx"](m)[0]
        assert alpha == pytest.approx(m, rel=0.07), f"m={m}: best GGX width {alpha:.4f} is not the slope"


def test_the_matched_lobe_runs_narrow_by_a_bounded_and_reported_amount(ndf):
    """GGX has heavier tails, so a whole-lobe least-squares fit buys tail agreement by narrowing the core.

    The matched half-width lands at 70 to 85 percent of the Beckmann half-width, never above it, and the
    residual grows with roughness from about 0.14 to 0.33. That band is the honest limit of a one-parameter
    conversion and the reason the notebook records the residual beside every mapped roughness instead of
    presenting the mapping as exact. A regression outside it means the fit is no longer matching lobe shape.
    """
    fns, _ = ndf
    ratios, residuals = [], []
    for m in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        alpha, residual, beckmann_hwhm, ggx_hwhm, scale = fns["match_beckmann_to_ggx"](m)
        assert 0.65 <= ggx_hwhm / beckmann_hwhm <= 1.0, f"m={m}: matched width {ggx_hwhm:.4f} against {beckmann_hwhm:.4f}"
        assert residual < 0.35, f"Beckmann m={m} has no close GGX shape (residual {residual:.3f})"
        assert scale == pytest.approx(1.0, abs=0.4), f"m={m}: least-squares amplitude {scale:.3f} is far from unity, so the two lobes are not comparably normalised"
        ratios.append(ggx_hwhm / beckmann_hwhm)
        residuals.append(residual)
    assert residuals == sorted(residuals), f"the shape mismatch should grow with roughness, not wander: {residuals}"
    assert max(ratios) - min(ratios) < 0.2, f"the narrowing should be a smooth function of roughness: {ratios}"


def test_match_is_monotonic_in_slope(ndf):
    """A rougher Blinn material must not map to a smoother microfacet material."""
    fns, _ = ndf
    alphas = [fns["match_beckmann_to_ggx"](m)[0] for m in (0.05, 0.1, 0.2, 0.4)]
    assert alphas == sorted(alphas), f"the eccentricity-to-roughness mapping is not monotonic: {alphas}"


def test_smith_masking_is_bounded_and_falls_with_roughness(ndf):
    """Masking-shadowing is a fraction, and a rougher surface masks more of itself at grazing angles."""
    fns, _ = ndf
    nv = np.full(8, 0.3)
    nl = np.full(8, 0.25)
    values = [float(fns["smith_g2"](alpha, nv, nl)[0]) for alpha in (0.02, 0.1, 0.3, 0.8)]
    assert all(0.0 < v <= 1.0 for v in values), f"Smith G2 outside (0, 1]: {values}"
    assert values == sorted(values, reverse=True), f"G2 does not fall with roughness: {values}"
    normal_incidence = float(fns["smith_g2"](0.3, np.array([1.0]), np.array([1.0]))[0])
    assert normal_incidence == pytest.approx(1.0, abs=1e-9), "at normal incidence nothing is masked"


def test_eccentricity_mapping_refuses_values_it_never_calibrated():
    """blinn_roughness is built from the recovered record and must not extrapolate to an eccentricity it never saw."""
    fn = nbsource.load_function("blinn_roughness", {"BLINN_ROUGHNESS_FOR_ECCENTRICITY": {0.3: 0.42}})
    assert fn(0.3) == 0.42
    with pytest.raises(AssertionError, match="recovered set"):
        fn(0.31)


def test_roughness_interpolation_refuses_to_extrapolate_the_probe():
    """roughness_for_alpha inverts a measured response, so a target outside the probed range must fail loudly."""
    env = {"np": np, "_alpha_axis": np.array([0.05, 0.2, 0.6]), "_rough_axis": np.array([0.1, 0.3, 0.7])}
    fn = nbsource.load_function("roughness_for_alpha", env)
    assert fn(0.2) == pytest.approx(0.3)
    assert 0.1 < fn(0.1) < 0.3
    with pytest.raises(AssertionError, match="widen SPECULAR_PROBE_ROUGHNESS"):
        fn(0.9)
