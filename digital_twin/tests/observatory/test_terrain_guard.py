"""Check continuous source-terrain clearance against independent analytic paths."""

import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from pathlib import Path  # noqa: F401  names reached through exec namespaces built from globals()
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import spiceypy as spice
from scipy.optimize import brentq

from observatory.camera_guard import _field_upper, _interval_geometry, _SweepBudget, constrain_segment
from observatory.terrain import GlobalField, geodetic_xyz


def field(values, factor=1.0):
    result = GlobalField.__new__(GlobalField)
    result.samples = np.asarray(values, dtype=float)
    result.height, result.width = result.samples.shape
    result.factor = factor
    result.poles = np.array([np.nanmean(result.samples[0]), np.nanmean(result.samples[-1])])
    result.manifest = {
        "minimum_source_units": float(np.nanmin(values)),
        "maximum_source_units": float(np.nanmax(values)),
        "missing": int(np.count_nonzero(~np.isfinite(values))),
    }
    return result


def model(values):
    return SimpleNamespace(a=100000.0, inverse_flattening=0.0, elevation=field(values), geoid=None)


class TerrainSweepTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch.dict(
            os.environ,
            {
                "OBS_CAMERA_CLEARANCE_M": "1",
                "OBS_CAMERA_GUARD_TERRAIN_POSITION_TOL_M": "0.0001",
                "OBS_CAMERA_GUARD_MAX_INTERVALS": "256",
                "OBS_CAMERA_GUARD_MAX_SOURCE_SAMPLES": "4096",
            },
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)

    def test_ridge_between_endpoint_and_closest_point_cannot_be_skipped(self):
        heights = np.zeros((180, 360))
        heights[:, 182] = 800.0
        terrain = model(heights)
        start = np.array([100100.0, -10000.0, 0.0])
        end = np.array([100100.0, 10000.0, 0.0])
        delta = end - start

        def clearance(t):
            point = start + t * delta
            lon = np.degrees(np.arctan2(point[1], point[0]))
            return np.linalg.norm(point) - terrain.a - float(terrain.elevation.sample(lon, 0.0)) - 1.0

        self.assertGreater(min(clearance(0.0), clearance(0.5), clearance(1.0)), 0.0)
        self.assertLess(clearance(0.7), 0.0)
        first_contact = brentq(clearance, 0.5, 0.7)
        telemetry = {}
        actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain, telemetry=telemetry)
        accepted = report["accepted_fraction"]
        self.assertLessEqual(accepted, first_contact)
        self.assertLess((first_contact - accepted) * np.linalg.norm(delta), 0.01)
        self.assertGreaterEqual(min(clearance(t) for t in np.linspace(0, accepted, 1001)), -1e-8)
        self.assertLessEqual(telemetry["source_samples"], telemetry["max_source_samples"])
        self.assertLessEqual(telemetry["intervals"], telemetry["max_intervals"])
        np.testing.assert_array_equal(actual, start + accepted * delta)

    def test_small_tangent_and_outward_moves_do_not_freeze(self):
        terrain = model(np.zeros((180, 360)))
        start = np.array([terrain.a + 1.001, 0.0, 0.0])
        for end in (start + [0.0, 10.0, 0.0], start + [100.0, 0.0, 0.0]):
            with self.subTest(end=end):
                metrics = {}
                actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain, telemetry=metrics)
                self.assertIsNone(report)
                np.testing.assert_array_equal(actual, end)
                self.assertLess(metrics["intervals"], 5)

    def test_below_sea_level_dry_land_uses_supplied_water_raster(self):
        terrain = model(np.full((180, 360), -100.0))
        terrain.geoid = field(np.zeros((180, 360)))
        start = np.array([terrain.a - 98.0, 0.0, 0.0])
        end = start + [0.0, 10.0, 0.0]
        mask = np.ones((180, 360), dtype=np.uint8)
        actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain, lambda lon, lat: 1, ocean_mask=mask)
        self.assertIsNone(report)
        np.testing.assert_array_equal(actual, end)
        actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain, lambda lon, lat: 1)
        self.assertIsNotNone(report)
        self.assertEqual(report["accepted_fraction"], 0.0)

    def test_tiny_work_budget_clips_safely_and_reports_limit(self):
        heights = np.zeros((180, 360))
        heights[:, 182] = 800.0
        terrain = model(heights)
        start = np.array([100100.0, -10000.0, 0.0])
        end = np.array([100100.0, 10000.0, 0.0])
        with patch.dict(os.environ, {"OBS_CAMERA_GUARD_MAX_INTERVALS": "1", "OBS_CAMERA_GUARD_MAX_SOURCE_SAMPLES": "1"}):
            actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain)
        np.testing.assert_array_equal(actual, start)
        self.assertEqual(report["reason"], "interval budget")
        self.assertLessEqual(report["source_samples"], 1)
        self.assertEqual(report["intervals"], 1)

    def test_missing_elevations_are_not_crossed(self):
        heights = np.zeros((180, 360))
        heights[:, 182] = np.nan
        terrain = model(heights)
        start = np.array([100100.0, -10000.0, 0.0])
        end = np.array([100100.0, 10000.0, 0.0])
        actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain)
        self.assertIsNotNone(report)
        self.assertLess(actual[1], 3000.0)
        self.assertEqual(report["source_coverage"], "local finite raster bounds only")

    def test_missing_initial_elevation_prevents_motion_without_crashing(self):
        heights = np.zeros((180, 360))
        heights[:, 180] = np.nan
        terrain = model(heights)
        start = np.array([100100.0, 0.0, 0.0])
        actual, report = constrain_segment(start, start + [0.0, 100.0, 0.0], [terrain.a] * 3, terrain)
        np.testing.assert_array_equal(actual, start)
        self.assertEqual(report["kind"], "terrain coverage unavailable")

    def test_clipped_raster_bounds_cover_seams_poles_and_negative_units(self):
        rng = np.random.default_rng(50)
        source = field(rng.normal(0, 1, (18, 36)), 1000.0)
        for bounds in ((179.0, -4.0, 181.0, 3.0), (-1.0, 84.0, 8.0, 90.0), (-100.0, -90.0, -80.0, -86.0), (17.01, 2.01, 17.02, 2.02)):
            with self.subTest(bounds=bounds):
                west, south, east, north = bounds
                lon, lat = np.meshgrid(np.linspace(west, east, 101), np.linspace(south, north, 101))
                upper = _field_upper(source, bounds, _SweepBudget())
                self.assertGreaterEqual(upper, float(np.max(source.sample(lon, lat))) - 1e-9)

    def test_subpixel_bound_converges_without_inventing_detail(self):
        heights = np.tile(np.arange(360), (180, 1))
        source = field(heights)
        lon, lat = 2.2, 3.1
        exact = float(source.sample(lon, lat))
        errors = []
        for extent in (1e-2, 1e-4, 1e-6):
            upper = _field_upper(source, (lon - extent, lat - extent, lon + extent, lat + extent), _SweepBudget())
            errors.append(upper - exact)
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[-1], 2e-6)

    def test_oblate_interval_footprints_enclose_independent_geodetic_queries(self):
        rng = np.random.default_rng(50)
        terrain = model(np.zeros((180, 360)))
        terrain.inverse_flattening = 10.0
        for _ in range(50):
            lon = rng.uniform(-180, 180)
            lat = rng.uniform(-90, 90)
            start = geodetic_xyz(lon, lat, rng.uniform(-100, 1000), terrain.a, terrain.inverse_flattening)
            end = start + rng.uniform(-1000, 1000, 3)
            lower, bounds = _interval_geometry(start, end, terrain)
            west, south, east, north = bounds
            center = (west + east) / 2
            for fraction in np.linspace(0, 1, 31):
                longitude, latitude, height = spice.recgeo(start + fraction * (end - start), terrain.a, 0.1)
                longitude = center + (np.degrees(longitude) - center + 180) % 360 - 180
                latitude = np.degrees(latitude)
                self.assertGreaterEqual(longitude, west - 1e-9)
                self.assertLessEqual(longitude, east + 1e-9)
                self.assertGreaterEqual(latitude, south - 1e-9)
                self.assertLessEqual(latitude, north + 1e-9)
                self.assertGreaterEqual(height, lower - 1e-8)

    def test_wholly_water_rectangle_does_not_block_at_submerged_source_relief(self):
        terrain = model(np.full((180, 360), 100.0))
        terrain.geoid = field(np.zeros((180, 360)))
        start = np.array([terrain.a + 2.0, 0.0, 0.0])
        end = start + [0.0, 10.0, 0.0]
        actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain, lambda lon, lat: 0, ocean_mask=np.zeros((180, 360), dtype=np.uint8))
        self.assertIsNone(report)
        np.testing.assert_array_equal(actual, end)

    def test_polar_normal_approach_uses_source_pole_and_makes_progress(self):
        terrain = model(np.full((180, 360), 100.0))
        terrain.elevation.samples[:, 180] = 500.0
        terrain.elevation.poles[:] = float(np.mean(terrain.elevation.samples[0]))
        terrain.elevation.manifest["maximum_source_units"] = 500.0
        pole = terrain.elevation.poles[0]
        start = np.array([0.0, 0.0, terrain.a + pole + 1000.0])
        end = np.array([0.0, 0.0, terrain.a + pole - 10.0])
        actual, report = constrain_segment(start, end, [terrain.a] * 3, terrain)
        self.assertIsNotNone(report)
        self.assertGreater(report["accepted_fraction"], 0.9)
        self.assertGreaterEqual(actual[2], terrain.a + pole + 1.0)
        self.assertLess(actual[2], terrain.a + pole + 1.001)


if __name__ == "__main__":
    unittest.main()
