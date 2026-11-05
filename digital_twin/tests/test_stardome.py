"""Star-dome alignment math: blob extraction, pixel-to-direction mapping, and the offset solve."""

import numpy as np

from dtlib import flightstate, stardome


def test_extract_star_blobs_finds_seeded_gaussians():
    rng = np.random.default_rng(50)
    image = rng.random((240, 320)) * 0.01
    truth = [(60.0, 80.0, 5.0), (150.0, 200.0, 3.0), (200.0, 40.0, 1.5)]
    yy, xx = np.mgrid[0:240, 0:320]
    for row, col, amplitude in truth:
        image += amplitude * np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2 * 1.5**2))
    blobs = stardome.extract_star_blobs(image, threshold_percentile=99.5, min_pixels=4, top_n=3)
    assert len(blobs) == 3
    # Brightest first, centroids within a pixel of the seeded centres.
    for blob, (row, col, _) in zip(blobs, truth, strict=True):
        assert abs(blob[0] - col) < 1.0
        assert abs(blob[1] - row) < 1.0


def test_pixel_directions_center_and_flips():
    blobs = np.array([[639.5, 359.5, 1.0], [959.5, 359.5, 1.0]])
    common = {"width": 1280, "height": 720, "focal_mm": 50.0, "aperture_mm": (20.955, 15.2908), "position": np.zeros(3), "look_at": np.array([10.0, 0.0, 0.0]), "up": np.array([0.0, 0.0, 1.0])}
    dirs = stardome.pixel_directions(blobs, flip_u=False, flip_v=False, **common)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
    assert np.allclose(dirs[0], [1.0, 0.0, 0.0], atol=1e-9)
    flipped = stardome.pixel_directions(blobs, flip_u=True, flip_v=False, **common)
    # Flipping the horizontal convention mirrors the off-axis component about the boresight.
    assert np.isclose(dirs[1][1], -flipped[1][1], atol=1e-12)
    assert dirs[1][1] != 0.0


def test_rotate_about_pole_quarter_turn():
    rotated = stardome.rotate_about_pole(np.array([[1.0, 0.0, 0.0]]), 90.0)
    assert np.allclose(rotated, [[0.0, 1.0, 0.0]], atol=1e-12)


def test_solve_rotation_recovers_seeded_orientation():
    rng = np.random.default_rng(50)
    catalog = np.array([flightstate.radec_unit(ra, dec) for ra, dec in zip(rng.uniform(0, 360, 300), np.degrees(np.arcsin(rng.uniform(-1, 1, 300))), strict=True)])
    true_rotation = flightstate.matrix_from_quat_wxyz(flightstate.unit(np.array([0.8, 0.1, -0.3, 0.5])))
    # Observed directions live in the texture frame: catalog subset pulled back through the true rotation.
    observed = catalog[rng.choice(300, 24, replace=False)] @ true_rotation
    fit = stardome.solve_rotation(observed=observed, catalog_dirs=catalog, triangle_dirs=catalog[:120], side_tol_deg=0.05, min_side_deg=2.0, verify_radius_deg=0.1, max_triangles=400, refine_rounds=2, seed=50)
    assert fit["consensus"] is True
    assert fit["matches"] >= 22
    assert np.allclose(np.array(fit["rotation_rows"]), true_rotation, atol=1e-6)
    # A mirrored observation set finds no comparable consensus, because reflected triangles cannot fit a proper rotation.
    mirrored = observed * np.array([1.0, -1.0, 1.0])
    bad = stardome.solve_rotation(observed=mirrored, catalog_dirs=catalog, triangle_dirs=catalog[:120], side_tol_deg=0.05, min_side_deg=2.0, verify_radius_deg=0.1, max_triangles=400, refine_rounds=2, seed=50)
    assert bad.get("matches", 0) < fit["matches"] // 2


def test_solve_offset_recovers_seeded_rotation():
    rng = np.random.default_rng(50)
    ra = rng.uniform(0.0, 40.0, 12)
    dec = rng.uniform(-25.0, 25.0, 12)
    catalog = np.array([flightstate.radec_unit(r, d) for r, d in zip(ra, dec, strict=True)])
    observed = stardome.rotate_about_pole(catalog, -37.5)
    mirrored = observed * np.array([1.0, -1.0, 1.0])
    best = stardome.solve_offset(
        observed_by_convention={(False, False): observed, (True, False): mirrored},
        catalog_dirs=catalog,
        coarse_step_deg=1.0,
        refine_span_deg=1.5,
        refine_step_deg=0.05,
    )
    assert best["flip_u"] is False
    assert np.isclose(best["offset_deg"], 37.5, atol=0.05)
    assert best["median_error_deg"] < 0.05
    assert best["coarse_runner_up_deg"] > best["median_error_deg"]
