"""Verify dated full-cycle curves, isolated branch history and pixel annotations."""

import importlib.util
import os
import sys  # noqa: F401  names reached through exec namespaces built from globals()
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from observatory.common import sha256
from observatory.lagrange import l2_fraction, l2_position
from observatory.orbit_context import (
    BranchHistory,
    EncounterHistory,
    TraveledPaths,
    accepted_inspector_position,
    coordinates,
    curve_key,
    dated_parts,
    dated_ranges,
    distance_tolerance,
    frame_coordinates,
    level_indices,
    marker_projection,
    pack_segments,
    path_importance,
    pixel_style,
    simplify_chain,
)
from observatory.paths import cycle_interval
from observatory.presentation import presentation_palette, target_color, target_label


class OrbitContextTests(unittest.TestCase):
    def orbit(self, t):
        return np.array([np.cos(t), np.sin(t), 0.0, -np.sin(t), np.cos(t), 0.0])

    def test_complete_cycle_has_real_time_span(self):
        row = cycle_interval(self.orbit, 0.0, [(-100.0, 100.0)], 1.0, 257, 1.5)
        self.assertTrue(row["complete_revolution"])
        self.assertAlmostEqual(row["end_et"] - row["start_et"], 2 * np.pi, places=9)
        self.assertLess(row["start_et"], 0)
        self.assertGreater(row["end_et"], 0)

    def test_insufficient_coverage_is_explicit_not_closed(self):
        row = cycle_interval(self.orbit, 0.0, [(-1.0, 1.0)], 1.0, 257, 1.5)
        self.assertFalse(row["complete_revolution"])
        self.assertEqual(row["start_et"], -1.0)
        self.assertEqual(row["end_et"], 1.0)
        self.assertFalse(np.array_equal(self.orbit(row["start_et"])[:3], self.orbit(row["end_et"])[:3]))
        with self.assertRaisesRegex(ValueError, "outside"):
            cycle_interval(self.orbit, 2.0, [(-1.0, 1.0)], 1.0, 257, 1.5)

    def test_cycle_near_coverage_boundary_uses_available_history(self):
        row = cycle_interval(self.orbit, 9.0, [(-10.0, 10.0)], 1.0, 257, 1.5)
        self.assertTrue(row["complete_revolution"])
        self.assertLessEqual(row["end_et"], 10.0)
        self.assertLessEqual(row["start_et"], 9.0)
        self.assertGreaterEqual(row["end_et"], 9.0)

    def test_coordinate_cache_does_not_clip_to_calendar(self):
        values = np.arange(15, dtype=float).reshape(5, 3)
        paths = {"et": np.array([2.0, 3.0]), "JWST_et": np.arange(5.0), "JWST": values, "JWST__heliocentric": values - 100}
        np.testing.assert_array_equal(coordinates(paths, "JWST", "heliocentric"), values - 100)
        np.testing.assert_array_equal(coordinates(paths, "JWST", "barycentric"), values)

    def test_legacy_out_of_coverage_origins_fail_without_clamping(self):
        paths = {"et": np.array([2.0, 3.0]), "JWST_et": np.arange(5.0), "JWST": np.zeros((5, 3))}
        with self.assertRaisesRegex(ValueError, "epoch-matched"):
            coordinates(paths, "JWST", "earth")

    def test_moon_context_selects_solar_and_local_intervals(self):
        paths = {"Moon": np.zeros((2, 3)), "Moon_cycle": np.ones((3, 3)), "Moon_solar": np.full((4, 3), 2.0)}
        self.assertEqual(curve_key(paths, "Moon", "earth"), "Moon_cycle")
        self.assertEqual(curve_key(paths, "Moon", "heliocentric"), "Moon_solar")

    def test_per_epoch_rotating_axes_and_origins(self):
        earth = np.array([[1.0, 0, 0, 0, 1, 0], [0, 1.0, 0, -1, 0, 0]])
        sun = np.zeros((2, 6))
        moon = earth.copy()
        points = earth[:, :3] * 2
        np.testing.assert_allclose(frame_coordinates(points, sun, earth, moon, "sun_earth_rotating"), [[1, 0, 0], [1, 0, 0]], atol=1e-15)
        np.testing.assert_array_equal(frame_coordinates(sun[:, :3], sun, earth, moon, "heliocentric"), np.zeros((2, 3)))

    def snapshot(self, et, branch="a"):
        state = np.array([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0], [1.1, 0, 0, 0, 1.1, 0], [1.2, et, 0, 0, 1.2, 0]], dtype=float)
        return {"mode": "dynamics", "branch": branch, "et": et, "states": state, "active": np.ones(4, dtype=bool)}

    def test_branch_history_is_immutable_and_never_predicts(self):
        history = BranchHistory(["Sun", "Earth", "Moon", "Craft"])
        snap = self.snapshot(0.0)
        history.add(snap)
        snap["states"][3, 0] = 9.0
        history.add(self.snapshot(2.0))
        history.add(self.snapshot(1.0))
        history.add(self.snapshot(3.0, "b"))
        points = history.segments("a", "Craft", "heliocentric", 1.0)
        np.testing.assert_array_equal(points[0], [[1.2, 0, 0], [1.2, 1, 0]])
        self.assertEqual(history.segments("b", "Craft", "earth", 5.0), [])
        self.assertEqual(history.state("a")["observed_snapshots"], 3)
        with self.assertRaisesRegex(ValueError, "contradictory"):
            history.add(snap)

    def test_history_segments_cost_stays_flat_as_the_session_ages(self):
        import time

        history = BranchHistory(["Sun", "Earth", "Moon", "Craft"])
        for et in range(20000):
            history.add(self.snapshot(float(et)))
        first = time.perf_counter()
        for _ in range(20):
            history.segments("a", "Craft", "sun_earth_rotating", 1e9)
        warm = time.perf_counter()
        for _ in range(20):
            history.segments("a", "Craft", "sun_earth_rotating", 1e9)
        settled = time.perf_counter() - warm
        self.assertLess(settled / 20, 0.01, "a cached curve must cost milliseconds regardless of history length")
        self.assertGreaterEqual(warm - first, settled)
        # a late out-of-order epoch rebuilds only the tail of the cached curve and keeps the ordering exact
        history.add(self.snapshot(19998.5))
        points = history.segments("a", "Craft", "barycentric", 1e9)[0]
        self.assertEqual(len(points), 20001)
        self.assertEqual(history.state("a")["observed_snapshots"], 20001)
        np.testing.assert_array_equal(points[-2], self.snapshot(19998.5)["states"][3, :3])

    def test_history_does_not_bridge_inactive_epochs_or_replay(self):
        history = BranchHistory(["Sun", "Earth", "Moon", "Craft"])
        for et in range(5):
            snap = self.snapshot(float(et))
            if et == 2:
                snap["active"][3] = False
            history.add(snap)
        self.assertEqual([len(part) for part in history.segments("a", "Craft", "earth", 4.0)], [2, 2])
        snap = self.snapshot(6.0)
        snap["mode"] = "reference"
        self.assertFalse(history.add(snap))

    def test_inspector_history_preserves_world_and_target_relative_motion(self):
        history = EncounterHistory(["Sun", "Earth", "Moon", "Craft"])
        for et in (0.0, 1.0):
            snapshot = self.snapshot(et)
            target = snapshot["states"][3]
            packet = {
                "et": et,
                "environment_branch": "a",
                "branch": "inspector-a",
                "body_state": target + np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                "relative_com_state": [2.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                "body_to_inertial": np.eye(3),
                "center_of_mass_body_m": [0.5, 0.0, 0.0],
            }
            history.add(snapshot, packet, "Craft")
        np.testing.assert_array_equal(history.local_points("inspector-a", 1.0), [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        np.testing.assert_array_equal(history.segments("inspector-a", "heliocentric", 1.0)[0], [[3.2, 0.0, 0.0], [3.2, 1.0, 0.0]])
        self.assertEqual(len(history.local_points("inspector-a", 0.0)), 1)
        self.assertEqual(len(history.local_points("other-branch", 1.0)), 0)
        self.assertEqual(history.state("inspector-a")["target"], "Craft")

    def test_inspector_history_rejects_mixed_epochs_and_changed_relative_state(self):
        history = EncounterHistory(["Sun", "Earth", "Moon", "Craft"])
        snapshot = self.snapshot(0.0)
        packet = {
            "et": 0.0,
            "environment_branch": "a",
            "branch": "inspector-a",
            "body_state": snapshot["states"][3],
            "relative_com_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "body_to_inertial": np.eye(3),
            "center_of_mass_body_m": [0.0, 0.0, 0.0],
        }
        history.add(snapshot, packet, "Craft")
        for changed in ({"et": 1.0}, {"environment_branch": "other"}):
            with self.assertRaisesRegex(ValueError, "synchronized"):
                history.add(snapshot, {**packet, **changed}, "Craft")
        with self.assertRaisesRegex(ValueError, "contradictory"):
            history.add(snapshot, {**packet, "relative_com_state": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, "Craft")
        # a new initialization of the same encounter reuses the branch identity from another initial state and starts a new trail
        version = history.history.version
        history.forget("inspector-a")
        self.assertGreater(history.history.version, version)
        self.assertEqual(len(history.local_points("inspector-a", 0.0)), 0)
        history.add(snapshot, {**packet, "relative_com_state": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, "Craft")
        np.testing.assert_array_equal(history.local_points("inspector-a", 0.0), [[1.0, 0.0, 0.0]])

    def test_a_new_initialization_of_the_same_branch_starts_a_new_trail_even_after_a_recorded_packet(self):
        # session 185ea3de: the directory changed while the recorded mission's packet was still current, so a per-directory check cleared the wrong branch
        import ast

        source = Path(__file__).resolve().parents[2] / "src/observatory/overlay.py"
        definition = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "Overlay")
        method = next(node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == "observe_snapshot")
        namespace = {"np": np}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        snapshot = self.snapshot(0.0)
        live = {
            "et": 0.0,
            "environment_branch": "a",
            "branch": "inspector-a",
            "active": True,
            "body_state": snapshot["states"][3],
            "relative_com_state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "body_to_inertial": np.eye(3),
            "center_of_mass_body_m": [0.0, 0.0, 0.0],
        }
        encounter = SimpleNamespace(directory="first", packet=live, target="Craft")
        overlay = SimpleNamespace(
            history=SimpleNamespace(add=lambda snapshot: False), encounter_history=EncounterHistory(["Sun", "Earth", "Moon", "Craft"]), runtime=SimpleNamespace(encounter=encounter)
        )
        namespace["observe_snapshot"](overlay, snapshot)
        encounter.directory = "second"
        encounter.packet = {**live, "branch": "recorded-mission", "state_kind": "recorded"}
        namespace["observe_snapshot"](overlay, snapshot)
        encounter.packet = {**live, "relative_com_state": [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
        namespace["observe_snapshot"](overlay, snapshot)
        np.testing.assert_array_equal(overlay.encounter_history.local_points("inspector-a", 0.0), [[3.0, 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "contradictory"):
            encounter.packet = {**live, "relative_com_state": [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
            namespace["observe_snapshot"](overlay, snapshot)

    def test_dated_styles_retain_boundary_segment(self):
        times = np.arange(5.0)
        points = np.c_[times, times, times]
        parts = dated_parts(times, points, 2.5)
        self.assertEqual([kind for kind, _ in parts], ["reference_past", "reference_future"])
        np.testing.assert_array_equal(parts[0][1][-1], parts[1][1][0])
        self.assertEqual(sum(len(p) - 1 for _, p in parts), 4)

    def test_dated_ranges_share_the_boundary_sample(self):
        times = np.arange(5.0)
        ranges = dated_ranges(times, 2.5)
        self.assertEqual(ranges, [("reference_past", slice(0, 3)), ("reference_future", slice(2, 5))])
        with self.assertRaises(ValueError):
            dated_ranges([0.0, 0.0, 1.0], 0.5)

    def test_path_importance_keeps_every_level_nested_and_bounds_the_chord_error(self):
        angle = np.linspace(0.0, 2 * np.pi, 20001)
        points = np.column_stack((np.cos(angle), 0.6 * np.sin(angle), 0.1 * np.sin(3 * angle)))
        importance = path_importance(points, 1e-9)
        self.assertTrue(np.isinf(importance[0]) and np.isinf(importance[-1]))
        previous = None
        for tolerance in (1e-2, 1e-3, 1e-4):
            kept = level_indices(importance, tolerance)
            self.assertEqual(kept[0], 0)
            self.assertEqual(kept[-1], len(points) - 1)
            if previous is not None:
                self.assertTrue(set(previous).issubset(kept), "coarser levels nest inside finer ones")
                self.assertGreater(len(kept), len(previous))
            previous = kept
            reduced = points[kept]
            # every dropped vertex lies within the tolerance of its enclosing simplified chord
            worst = 0.0
            for a, b in zip(kept[:-1], kept[1:], strict=False):
                chord = reduced[list(kept).index(b)] - reduced[list(kept).index(a)]
                interior = points[a + 1 : b] - points[a]
                length = float(chord @ chord)
                fraction = np.clip(interior @ chord / length, 0, 1) if length else np.zeros(len(interior))
                if len(interior):
                    worst = max(worst, float(np.max(np.linalg.norm(interior - fraction[:, None] * chord, axis=1))))
            self.assertLessEqual(worst, tolerance * (1 + 1e-9))
        self.assertLess(len(level_indices(importance, 1e-3)), len(points) / 20)
        part = level_indices(importance, 1e-2, slice(100, 5000))
        self.assertEqual((part[0], part[-1]), (100, 4999))
        with self.assertRaises(ValueError):
            path_importance(points, 0.0)
        np.testing.assert_array_equal(path_importance(points[:2], 1e-9), [np.inf, np.inf])

    def test_pyramid_cache_round_trips_by_identity_and_rebuilds_on_changed_bytes(self):
        import tempfile

        from observatory.orbit_context import load_or_build_pyramid, pyramid_identity_for

        angle = np.linspace(0.0, 2 * np.pi, 400)
        circle = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        paths = {"et": angle, "year": np.array(2026), "Sun": np.zeros((400, 3)), "Earth": circle, "Moon": circle * 1.01}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "paths.npz"
            np.savez(source, **paths)
            key, payload = pyramid_identity_for(source)
            self.assertEqual(payload["contract"], "path-pyramid-v1")
            logs = []
            built, origin = load_or_build_pyramid(root / key, payload, paths, 2026, [("barycentric", "Earth"), ("barycentric", "Moon")], log=logs.append)
            self.assertEqual(origin, "built")
            self.assertEqual(set(built), {("barycentric", 2026, "Earth"), ("barycentric", 2026, "Moon")})
            self.assertTrue((root / key / "importance.npz").is_file())
            loaded, origin = load_or_build_pyramid(root / key, payload, paths, 2026, [("barycentric", "Earth")], log=logs.append)
            self.assertEqual(origin, "cache hit")
            np.testing.assert_array_equal(loaded[("barycentric", 2026, "Earth")], built[("barycentric", 2026, "Earth")])
            np.savez(source, **{**paths, "Earth": circle * 2})
            other, _ = pyramid_identity_for(source)
            self.assertNotEqual(key, other)
            # the recording preflight accepts only years whose pyramid is on disk and recorded for that year
            from observatory.common import atomic_json
            from observatory.orbit_context import pyramid_preflight

            manifest = root / "prefetch.json"
            atomic_json(manifest, {"schema": "observatory-path-pyramid-prefetch-v1", "years": [{"year": 2026, "pyramid": str(root / key / "importance.npz")}]})
            verified = pyramid_preflight(manifest, [2026])
            self.assertEqual(verified["years"][0]["curves"], 2)
            with self.assertRaisesRegex(RuntimeError, "no prefetched path pyramid"):
                pyramid_preflight(manifest, [2026, 2027])
            atomic_json(manifest, {"schema": "observatory-path-pyramid-prefetch-v1", "years": [{"year": 2027, "pyramid": str(root / key / "importance.npz")}]})
            with self.assertRaisesRegex(RuntimeError, "records year 2026"):
                pyramid_preflight(manifest, [2027])

    def test_distance_profile_keeps_detail_only_where_the_curve_is_near_the_camera(self):
        # a straight line of 1000 vertices with a tiny sinusoid: importance is uniform, so the kept density follows the tolerance profile alone
        n = 1000
        x = np.linspace(0.0, 1.0e6, n)
        points = np.column_stack((x, 5.0 * np.sin(np.arange(n)), np.zeros(n)))
        importance = path_importance(points, 1e-9)
        sample = np.arange(0, n, 50)
        eye = np.array([0.0, 0.0, 100.0])
        distances = np.linalg.norm(points[sample] - eye, axis=1)
        profile = distance_tolerance(distances, sample, n, 1e-3, 1.0)
        self.assertEqual(profile.shape, (n,))
        self.assertTrue(np.all(np.diff(profile) >= 0))
        kept = level_indices(importance, profile)
        near = np.sum(kept < n // 10)
        far = np.sum(kept >= 9 * n // 10)
        self.assertGreater(near, 5 * far)
        # a scalar tolerance still works and a mismatched sample is refused
        self.assertTrue(len(level_indices(importance, 1e-3)) > 2)
        with self.assertRaisesRegex(ValueError, "one distance per sampled vertex"):
            distance_tolerance(distances[:-1], sample, n, 1e-3, 1.0)
        self.assertEqual(len(distance_tolerance([], [], 0, 1e-3, 1.0)), 0)

    def test_batched_projection_matches_per_curve_projection_and_never_bridges_curves(self):
        from observatory.frames import project_curves, project_segments

        rng = np.random.default_rng(50)
        eye = np.array([0.0, 0.0, 10.0])
        rotation = np.eye(3)
        curves = [rng.normal(scale=4.0, size=(n, 3)) for n in (2, 7, 1, 0, 25)]
        curves[1][3] = [np.nan, 0.0, 0.0]
        curves[4][:, 2] += 30.0
        batched = project_curves(curves, eye, rotation, 1.0, 1.5, 0.01)
        self.assertEqual(len(batched), len(curves))
        total = 0
        for curve, segments in zip(curves, batched, strict=True):
            expected = project_segments(curve, eye, rotation, 1.0, 1.5, 0.01) if len(curve) >= 2 else np.empty((0, 2, 2))
            np.testing.assert_allclose(segments, expected)
            total += len(segments)
        self.assertGreater(total, 0)
        self.assertEqual(len(batched[2]), 0)
        self.assertEqual(len(batched[3]), 0)

    def test_parametric_segment_clipping_keeps_exactly_the_frustum_interior(self):
        from observatory.frames import _clip_project

        rng = np.random.default_rng(50)
        fov, aspect, near = 1.0, 1.5, 0.05
        tan = np.tan(fov / 2)
        a = rng.normal(scale=4.0, size=(400, 3))
        b = a + rng.normal(scale=3.0, size=(400, 3))
        a[:, 2] -= 3.0
        b[:, 2] -= 3.0
        xy, valid = _clip_project(a.copy(), b.copy(), np.ones(400, dtype=bool), fov, aspect, near)

        def inside(p):
            depth = -p[..., 2]
            return (depth >= near - 1e-9) & (np.abs(p[..., 0]) <= tan * aspect * depth + 1e-9) & (np.abs(p[..., 1]) <= tan * depth + 1e-9)

        fractions = np.linspace(0.0, 1.0, 41)
        samples = a[:, None, :] + fractions[None, :, None] * (b - a)[:, None, :]
        touched = inside(samples).any(axis=1)
        # a segment with any sampled interior point survives; a survivor projects to points inside the unit square
        self.assertTrue(np.all(valid[touched]), "segments that pass through the frustum are kept")
        self.assertTrue(np.all(np.abs(xy[valid][:, :, :2]) <= 1.0 + 1e-6), "clipped endpoints project inside the screen")
        self.assertTrue(np.all(xy[valid][:, :, 2] >= near - 1e-9), "clipped endpoints carry their image-plane depth")
        self.assertFalse(np.any(np.isfinite(xy[~valid])), "rejected segments carry no projection")
        # a segment behind the camera or fully off one side is rejected
        _, behind = _clip_project(np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 0.0, 5.0]]), np.ones(1, dtype=bool), fov, aspect, near)
        _, aside = _clip_project(np.array([[50.0, 0.0, -1.0]]), np.array([[60.0, 0.0, -2.0]]), np.ones(1, dtype=bool), fov, aspect, near)
        self.assertFalse(behind[0])
        self.assertFalse(aside[0])

    def test_vectorised_occultation_matches_a_per_body_ray_test(self):
        from observatory.frames import occulting_body

        rng = np.random.default_rng(50)
        names = ["Sun", "Earth", "Moon", "Mars", "JWST"]

        def reference(eye, target, positions, radii, orientations, ignore):
            ray = np.asarray(target) - eye
            nearest = None
            for i, name in enumerate(names):
                if name == ignore or name not in orientations:
                    continue
                basis = np.asarray(orientations[name])
                offset = (np.asarray(eye) - positions[i]) @ basis / radii[i]
                direction = ray @ basis / radii[i]
                a = np.dot(direction, direction)
                b = np.dot(offset, direction)
                c = np.dot(offset, offset) - 1
                discriminant = b * b - a * c
                if not a or discriminant < 0:
                    continue
                enter = max(0.0, (-b - np.sqrt(discriminant)) / a)
                leave = (-b + np.sqrt(discriminant)) / a
                if leave > 0 and enter < 1 and (nearest is None or enter < nearest[0]):
                    nearest = (enter, name)
            return nearest[1] if nearest else None

        hits = 0
        for _ in range(400):
            # bodies cluster between the eye and the target so a good share of rays are blocked
            positions = rng.normal(scale=3.0, size=(5, 3))
            radii = rng.uniform(1.5, 5.0, size=(5, 3))
            orientations = {name: np.linalg.qr(rng.normal(size=(3, 3)))[0] for name in names if rng.random() > 0.2}
            eye, target = rng.normal(scale=15.0, size=3), -rng.normal(scale=10.0, size=3)
            ignore = names[rng.integers(0, 5)]
            expected = reference(eye, target, positions, radii, orientations, ignore)
            self.assertEqual(occulting_body(eye, target, positions, radii, orientations, names, ignore), expected)
            hits += expected is not None
        self.assertGreater(hits, 40, "the comparison exercised real occultations")
        self.assertIsNone(occulting_body(np.zeros(3), np.ones(3), np.zeros((5, 3)), np.ones((5, 3)), {}, names, "Sun"))

    def test_label_layout_selects_the_nearest_free_slot(self):
        from observatory.frames import label_layout

        rng = np.random.default_rng(50)
        canvas = np.array([1800.0, 1200.0])
        padding = 5.0
        for _ in range(60):
            k = int(rng.integers(1, 14))
            anchors = rng.uniform(0.0, 1.0, size=(k, 2)) * canvas
            sizes = np.column_stack((rng.uniform(40.0, 200.0, size=k), np.full(k, 14.0)))
            reserved = [(np.array([50.0, 60.0]), np.array([300.0, 80.0]))]
            placed = label_layout(anchors, sizes, canvas, padding, reserved)
            boxes = [*reserved, *zip(placed, sizes, strict=True)]
            for i, (position, size) in enumerate(boxes):
                self.assertTrue(np.all(position >= padding - 1e-9) and np.all(position + size <= canvas - padding + 1e-9))
                for other, other_size in boxes[:i]:
                    separated = np.any(position >= other + other_size + padding - 1e-9) or np.any(position + size + padding <= other + 1e-9)
                    self.assertTrue(separated, "placed labels never overlap each other or a reserved box")
        # an anchor with nothing nearby is placed exactly at its clipped anchor, the nearest candidate of all
        single = label_layout([[900.0, 600.0]], [[100.0, 14.0]], canvas, padding)
        np.testing.assert_allclose(single[0], [900.0, 600.0])

    def test_a_displaced_label_keeps_its_side_of_a_tie(self):
        from observatory.frames import label_layout

        canvas, padding, size = np.array([1800.0, 1200.0]), 5.0, np.array([[100.0, 14.0], [100.0, 14.0]])
        # the second label's anchor sits under the first, so it is displaced up or down by one slot at nearly equal distance
        first = label_layout([[900.0, 600.0], [900.0, 600.4]], size, canvas, padding)
        offset = first[1] - np.array([900.0, 600.4])
        # the anchor drifts a fraction of a pixel to the other side of the tie; with its previous offset the label stays where it was
        drifted = label_layout([[900.0, 600.0], [900.0, 599.6]], size, canvas, padding, previous=[None, offset], hysteresis=24.0)
        self.assertEqual(np.sign(drifted[1][1] - 599.6), np.sign(offset[1]))
        free = label_layout([[900.0, 600.0], [900.0, 599.6]], size, canvas, padding)
        self.assertNotEqual(np.sign(free[1][1] - 599.6), np.sign(offset[1]), "without the previous offset the tie flips, which is the blink being prevented")

    def test_dashes_are_pixel_sized_and_transparent_connectors_do_not_bridge(self):
        parts = pixel_style(np.array([[-1.0, 0.0], [1.0, 0.0]]), [100.0, 100.0], "reference_future", 8.0, 5.0)
        self.assertAlmostEqual(np.linalg.norm(parts[0][1] - parts[0][0]) * 50, 8.0)
        vertices, opacity = pack_segments(parts)
        for a, b, pa, pb in zip(vertices[:-1], vertices[1:], opacity[:-1], opacity[1:], strict=False):
            if pa != pb:
                self.assertEqual(np.linalg.norm(b - a), 0.0)
            if not pa and not pb:
                self.assertGreaterEqual(np.linalg.norm(b - a), 0.0)
        self.assertEqual(len(vertices), len(opacity))
        self.assertGreater(len(parts), 1)

    def test_screen_simplification_respects_tolerance(self):
        x = np.linspace(-1, 1, 1001)
        chain = np.c_[x, 0.2 * np.sin(8 * x)]
        canvas = np.array([1000.0, 700.0])
        tolerance = 0.5
        simplified = simplify_chain(chain, canvas, tolerance)
        self.assertLess(len(simplified), len(chain))
        pixels = chain * canvas / 2
        kept = simplified * canvas / 2
        for point in pixels:
            starts = kept[:-1]
            delta = np.diff(kept, axis=0)
            fractions = np.clip(np.sum((point - starts) * delta, axis=1) / np.sum(delta * delta, axis=1), 0, 1)
            self.assertLessEqual(np.linalg.norm(point - starts - fractions[:, None] * delta, axis=1).min(), tolerance + 1e-10)


@unittest.skipUnless(os.environ.get("OBS_TEST_PATH_MANIFEST"), "full-cycle fixture requires a prepared reference manifest")
class RetainedEphemerisPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json

        from observatory.ephemeris import Reference

        cls.manifest = json.loads(Path(os.environ["OBS_TEST_PATH_MANIFEST"]).read_text())
        cls.paths = dict(np.load(cls.manifest["path"], allow_pickle=False))
        root = Path(os.environ["OBS_TEST_ATTEMPT"])
        config = json.loads((root / "outputs/config.json").read_text())
        source_paths = {root / "inputs/predecessor" / body["state_file"] for body in config["bodies"] if "state_file" in body}
        original_open = Path.open
        cls.source_handles = []

        def tracked_open(path, *args, **kwargs):
            handle = original_open(path, *args, **kwargs)
            if path in source_paths:
                cls.source_handles.append(handle)
            return handle

        with patch.object(Path, "open", tracked_open):
            cls.reference = Reference(root, config)

    def test_source_csv_handles_close_after_loading(self):
        self.assertEqual(len(self.source_handles), len(self.reference.crafts))
        for handle in self.source_handles:
            self.assertTrue(handle.closed, handle.name)

    def test_source_csv_handle_closes_when_reader_raises(self):
        body = next(body for body in self.reference.bodies if "state_file" in body)
        path = self.reference.root / "inputs/predecessor" / body["state_file"]
        handle = path.open()
        try:
            with patch.object(Path, "open", return_value=handle), patch("observatory.ephemeris.csv.DictReader", side_effect=ValueError("reader failure")):
                with self.assertRaisesRegex(ValueError, "reader failure"):
                    self.reference._load_craft(body, self.reference.indices[body["name"]])
            self.assertTrue(handle.closed)
        finally:
            handle.close()

    def test_every_planet_has_a_complete_dated_cycle(self):
        import spiceypy as spice

        for body in self.reference.bodies:
            if "spice_id" not in body or body["name"] == "Sun":
                continue
            name = body["name"]
            row = self.manifest["curves"][name]
            times = self.paths[name + "_cycle_et"]
            central = "399" if name == "Moon" else "10"
            anchor = row["anchor_et"]
            state = np.asarray(spice.spkezr(str(body["spice_id"]), anchor, "ECLIPJ2000", "NONE", central)[0])
            axis = state[:3] / np.linalg.norm(state[:3])
            normal = np.cross(state[:3], state[3:])
            normal /= np.linalg.norm(normal)
            side = np.cross(normal, axis)
            points = coordinates(self.paths, name, "earth" if name == "Moon" else "heliocentric")
            phase = np.unwrap(np.arctan2(points @ side, points @ axis))
            self.assertTrue(row["complete_revolution"])
            self.assertAlmostEqual(phase[-1] - phase[0], 2 * np.pi, places=8)
            self.assertGreaterEqual(times[0], row["coverage_interval_et"][0])
            self.assertLessEqual(times[-1], row["coverage_interval_et"][1])
            self.assertTrue(np.all(np.diff(times) > 0))
            self.assertFalse(np.array_equal(points[0], points[-1]))

    def test_every_frame_uses_direct_own_epoch_origins(self):
        import spiceypy as spice

        for body in self.reference.bodies:
            name = body["name"]
            for frame in ("barycentric", "heliocentric", "earth", "moon", "sun_earth_rotating"):
                key = curve_key(self.paths, name, frame)
                times = self.paths.get(key + "_et", self.paths["et"])
                points = coordinates(self.paths, name, frame)
                selected = np.unique(np.linspace(0, len(times) - 1, 9).astype(int))
                for index in selected:
                    epoch = float(times[index])
                    sun = np.asarray(spice.spkezr("10", epoch, "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
                    earth = np.asarray(spice.spkezr("399", epoch, "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
                    moon = np.asarray(spice.spkezr("301", epoch, "ECLIPJ2000", "NONE", "0")[0]) * 1000.0
                    point = self.paths[key][index]
                    if frame == "barycentric":
                        expected = point
                    else:
                        expected = point - {"heliocentric": sun, "earth": earth, "moon": moon, "sun_earth_rotating": earth}[frame][:3]
                        if frame == "sun_earth_rotating":
                            radial = earth[:3] - sun[:3]
                            radial /= np.linalg.norm(radial)
                            normal = np.cross(earth[:3] - sun[:3], earth[3:] - sun[3:])
                            normal /= np.linalg.norm(normal)
                            expected = np.array([radial, np.cross(normal, radial), normal]) @ expected
                    np.testing.assert_allclose(points[index], expected, rtol=0, atol=0.001)

    def test_spacecraft_history_matches_complete_source_without_calendar_mask(self):
        for name, source in self.reference.crafts.items():
            np.testing.assert_array_equal(self.paths[name + "_et"], source["et"])
            np.testing.assert_allclose(coordinates(self.paths, name, "heliocentric"), source["position"], rtol=0, atol=0.0001)
        np.testing.assert_array_equal(coordinates(self.paths, "Sun", "heliocentric"), np.zeros_like(self.paths["Sun_cycle"]))


class OverlayRefreshTests(unittest.TestCase):
    def test_context_initialization_is_idempotent_without_replacing_viewport(self):
        import ast
        from types import SimpleNamespace

        source = Path(__file__).resolve().parents[2] / "src/observatory/overlay.py"
        tree = ast.parse(source.read_text())
        methods = [
            node
            for node in next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Overlay").body
            if isinstance(node, ast.FunctionDef) and node.name in ("initialize_contexts", "apply_palette", "forget_geometry")
        ]

        class Widget:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        scope = {
            "target_color": target_color,
            "target_label": target_label,
            "presentation_palette": presentation_palette,
            "l2_fraction": l2_fraction,
            "l2_position": l2_position,
            "np": np,
            "BranchHistory": BranchHistory,
            "EncounterHistory": EncounterHistory,
            "TraveledPaths": TraveledPaths,
            "frame_coordinates": frame_coordinates,
            "knob": lambda name, default: default,
            "sc": SimpleNamespace(Transform=Widget, Label=Widget, Line=Widget),
            "ui": SimpleNamespace(color=lambda *x: x, Alignment=SimpleNamespace(LEFT_BOTTOM="left")),
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), scope)
        ref = SimpleNamespace(names=["Sun", "Earth", "Moon"], indices={"Sun": 0, "Earth": 1, "Moon": 2}, body_mu=np.array([1.0, 0.000003, 1e-8]))
        content = Widget()
        frame = Widget()
        labels = [(Widget(), Widget()) for _ in ref.names]
        leaders = [Widget() for _ in ref.names]
        overlay = SimpleNamespace(
            runtime=SimpleNamespace(ref=ref),
            content=content,
            frame=frame,
            labels=labels,
            leaders=leaders,
            coordinate_cache={"stale": 1},
            last_projection="stale",
            pending=None,
            drain=lambda: None,
            geometry_generation=0,
        )
        overlay.apply_palette = lambda: scope["apply_palette"](overlay)
        overlay.forget_geometry = lambda: scope["forget_geometry"](overlay)
        initialize = scope["initialize_contexts"]
        initialize(overlay)
        self.assertEqual(overlay.geometry_generation, 1, "dropping the prepared geometry invalidates the projector's copy")
        history = overlay.history
        l2 = overlay.labels[len(ref.names)]
        inspector = overlay.labels[-1]
        overlay.solar_context = False
        initialize(overlay)
        self.assertIs(overlay.content, content)
        self.assertIs(overlay.frame, frame)
        self.assertIs(overlay.history, history)
        self.assertIs(overlay.labels[len(ref.names)], l2)
        self.assertIs(overlay.labels[-1], inspector)
        self.assertEqual(inspector[1].args, ("VERITAS H",))
        self.assertEqual(inspector[1].kwargs["color"], (*target_color("VERITAS"), 1.0))
        self.assertFalse(inspector[0].kwargs["visible"])
        self.assertEqual(len(overlay.labels), len(ref.names) + 2)
        self.assertEqual(len(overlay.leaders), len(ref.names) + 2)
        self.assertFalse(overlay.solar_context)
        self.assertEqual(overlay.coordinate_cache, {})
        self.assertIsNone(overlay.last_projection)
        mu = ref.body_mu[1] / sum(ref.body_mu[:2])
        x = overlay.l2_fraction
        self.assertAlmostEqual((1 - mu) / (1 + x) ** 2 + mu / x**2 - (1 + x - mu), 0.0, places=12)


class InspectorMarkerTests(unittest.TestCase):
    def setUp(self):
        from types import MappingProxyType

        self.origin = np.array([1.5e11, -2.5e11, 3.5e10])
        state = np.r_[self.origin + [2.0, 1.0, -10.0], np.zeros(3)]
        self.snapshot = MappingProxyType(
            {
                "et": 123.0,
                "branch": "world-a",
                "mode": "dynamics",
                "states": np.array([np.r_[self.origin + offset, np.zeros(3)] for offset in ([0.0, 0.0, -100.0], [100.0, 0.0, -100.0], [100.0, 10.0, -100.0])]),
                "active": np.ones(3, dtype=bool),
                "orientations": MappingProxyType({}),
            }
        )
        self.packet = MappingProxyType(
            {
                "name": "VERITAS",
                "active": True,
                "et": 123.0,
                "environment_branch": "world-a",
                "branch": "inspector-a",
                "frame": "ECLIPJ2000",
                "origin": "SSB",
                "units": "m,m/s,kg,s,rad",
                "body_state": tuple(state),
                "relative_com_state": tuple(state - self.snapshot["states"][1]),
                "body_to_inertial": np.eye(3),
                "center_of_mass_body_m": (0.0, 0.0, 0.0),
            }
        )
        self.snapshot["states"].flags.writeable = False
        self.snapshot["active"].flags.writeable = False
        self.packet["body_to_inertial"].flags.writeable = False

    def test_position_uses_body_origin_and_preserves_frozen_packet(self):
        position = accepted_inspector_position(self.snapshot, self.packet)
        np.testing.assert_array_equal(position, np.asarray(self.packet["body_state"])[:3])
        position[0] = 0.0
        self.assertNotEqual(self.packet["body_state"][0], 0.0)
        self.assertIsNone(accepted_inspector_position(self.snapshot, None))
        self.assertIsNone(accepted_inspector_position(self.snapshot, {**self.packet, "active": False, "et": 0.0}))

    def test_active_marker_rejects_stale_units_frames_and_invalid_state(self):
        for change in (
            {"et": 124.0},
            {"environment_branch": "world-b"},
            {"frame": "ICRF"},
            {"origin": "Earth"},
            {"units": "km,km/s"},
            {"branch": ""},
            {"body_state": [0.0, 0.0, 0.0]},
            {"body_state": [float("nan")] * 6},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                accepted_inspector_position(self.snapshot, {**self.packet, **change})

    def test_pixel_bearing_keeps_double_precision_across_origin_and_camera_changes(self):
        position = accepted_inspector_position(self.snapshot, self.packet)
        eye = self.origin.copy()
        rotation = np.eye(3)
        fov = np.pi / 2
        aspect = 2.0
        margin = 0.92
        xy, behind = marker_projection(position, eye, rotation, fov, aspect, 1e-6, margin)
        np.testing.assert_allclose(xy, [0.1, 0.1])
        self.assertFalse(behind)
        delta = np.array([1e10, -1e10, 1e10])
        shifted = marker_projection(position + delta, eye + delta, rotation, fov, aspect, 1e-6, margin)
        np.testing.assert_array_equal(shifted[0], xy)
        edge, behind = marker_projection(eye + [100.0, 10.0, -10.0], eye, rotation, fov, aspect, 1e-6, margin)
        self.assertFalse(behind)
        self.assertAlmostEqual(edge[0], margin)
        self.assertAlmostEqual(edge[1], 0.184)
        edge, behind = marker_projection(eye + [0.0, 0.0, 10.0], eye, rotation, fov, aspect, 1e-6, margin)
        self.assertTrue(behind)
        np.testing.assert_array_equal(edge, [margin, 0.0])
        rotated = marker_projection(position, eye, np.diag([-1.0, 1.0, -1.0]), fov, aspect, 1e-6, margin)
        self.assertTrue(rotated[1])
        self.assertLess(rotated[0][0], 0.0)

    def overlay(self, worker=False):
        import ast
        import time
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        from observatory.frames import frame_transform, label_layout, occulting_body, project_curves, segment_chains
        from observatory.orbit_context import year_window

        # the overlay projection is Warp CUDA by design; the scalar oracle lanes carry neither, and the CUDA lane must import it
        if os.environ.get("OBS_ENCOUNTER_ENVIRONMENT_BACKEND") != "cuda" and importlib.util.find_spec("warp") is None:
            self.skipTest("the overlay projection runs on Warp CUDA; this lane has no Warp")
        from observatory.overlay_gpu import OverlayProjection

        source = Path(__file__).resolve().parents[2] / "src/observatory/overlay.py"
        tree = ast.parse(source.read_text())
        definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Overlay")
        methods = [
            node
            for node in definition.body
            if isinstance(node, ast.FunctionDef)
            and node.name
            in (
                "initialize_contexts",
                "apply_palette",
                "forget_geometry",
                "load_paths",
                "observe_snapshot",
                "update",
                "view_state",
                "depth_frame",
                "year_window_et",
                "path_origin_for",
                "compute",
                "apply",
                "drain",
                "_timed_compute",
                "pyramid_ready",
                "history_indices",
                "curve_indices",
                "prepare",
                "matching_depth",
            )
        ]

        class Widget:
            def __init__(self, *args, **kwargs):
                self.visible = True
                self.text = args[0] if args else ""
                self.__dict__.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class Curve(Widget):
            CurveType = SimpleNamespace(LINEAR="linear")

            def __init__(self, positions, **kwargs):
                super().__init__(**kwargs)
                self.positions = positions
                self.history = [tuple(kwargs.get("colors", ()))]

            def __exit__(self, *args):
                return False

        class Matrix:
            @staticmethod
            def get_translation_matrix(*values):
                matrix = np.eye(4)
                matrix[:3, 3] = values
                return matrix

            @staticmethod
            def get_scale_matrix(*values):
                return np.diag([*values, 1.0])

        scope = {
            "target_color": target_color,
            "target_label": target_label,
            "presentation_palette": presentation_palette,
            "l2_fraction": l2_fraction,
            "l2_position": l2_position,
            "np": np,
            "sha256": sha256,
            "time": time,
            "BranchHistory": BranchHistory,
            "EncounterHistory": EncounterHistory,
            "TraveledPaths": TraveledPaths,
            "frame_coordinates": frame_coordinates,
            "accepted_inspector_position": accepted_inspector_position,
            "marker_projection": marker_projection,
            "label_layout": label_layout,
            "occulting_body": occulting_body,
            "frame_transform": frame_transform,
            "distance_tolerance": distance_tolerance,
            "project_curves": project_curves,
            "segment_chains": segment_chains,
            "simplify_chain": simplify_chain,
            "pixel_style": pixel_style,
            "pack_segments": pack_segments,
            "level_indices": level_indices,
            "path_importance": path_importance,
            "curve_key": curve_key,
            "dated_ranges": dated_ranges,
            "year_window": year_window,
            "OverlayProjection": OverlayProjection,
            "threading": __import__("threading"),
            "knob": lambda name, default: int(worker) if name == "OBS_OVERLAY_WORKER" else default,
            "sc": SimpleNamespace(Transform=Widget, Label=Widget, Line=Widget, Curve=Curve, Matrix44=Matrix, Vector2=lambda *xy: xy),
            "ui": SimpleNamespace(color=lambda *x: x, Alignment=SimpleNamespace(LEFT_BOTTOM="left")),
        }
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=[ast.ClassDef(name="Overlay", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
                ),
                str(source),
                "exec",
            ),
            scope,
        )
        names = ["Sun", "Earth", "Moon"]
        ref = SimpleNamespace(
            names=names,
            indices={name: i for i, name in enumerate(names)},
            body_mu=np.array([1.0, 0.000003, 1e-8]),
            bodies=[{"name": name} for name in names],
            radii=np.ones((3, 3)),
            # calendar years as seconds from an arbitrary origin; the overlay windows planet paths to the displayed year in the rotating frame
            epoch=lambda text: (int(text[:4]) - 2026) * 365.25 * 86400.0,
        )
        attr = SimpleNamespace(Get=lambda: 1.0)
        runtime = SimpleNamespace(
            snapshot=self.snapshot,
            eye=self.origin.copy(),
            rotation=np.eye(3),
            frame="heliocentric",
            year=2026,
            paths_visible=False,
            design_paths_visible=False,
            ref=ref,
            view=SimpleNamespace(resolution=(1800, 1200)),
            camera=SimpleNamespace(GetHorizontalApertureAttr=lambda: attr, GetFocalLengthAttr=lambda: attr),
            encounter=SimpleNamespace(packet=self.packet, target="Earth"),
            focus="manual-target",
            activity=SimpleNamespace(emit=lambda *args, **kwargs: None),
            # the projection runs on the allocated device, as in the session
            sky=SimpleNamespace(device="cuda:0"),
            origin=np.zeros(3),
            frame_r=np.eye(3),
            units=1.0,
        )
        overlay = scope["Overlay"]()
        overlay.runtime = runtime
        overlay.content = Widget()
        overlay.labels = [(Widget(), Widget(name)) for name in names]
        overlay.leaders = [Widget() for _ in names]
        overlay.coordinate_cache = {}
        overlay.importance = {}
        overlay.coarse = {}
        overlay.history_pyramid = {}
        overlay.clear_color = (0.0, 0.0, 0.0, 0.0)
        overlay.pyramid_lock = __import__("threading").Lock()
        overlay.last_projection = None
        overlay.pending = None
        overlay.depth_annotator = None
        overlay.settle_pending = False
        overlay.depth_reads = 0
        overlay.depth_empty_reads = 0
        overlay.depth_skipped_reads = 0
        overlay.depth_last_raw = None
        overlay.depth_report = None
        overlay.compute_elapsed = 0.0
        overlay.last_compute_s = 0.0
        overlay.executor = ThreadPoolExecutor(max_workers=1)
        overlay.last = 0.0
        overlay.path_year = 2026
        overlay.path_manifest = {}
        overlay.lines = {}
        overlay.visible_curves = 0
        overlay.legend_transform = Widget()
        overlay.design_legend = Widget()
        overlay.layout_warning = None
        overlay.coarse_tolerance = {}
        overlay.pyramid = {"status": "pending", "path": None, "curves": 0, "elapsed_s": None}
        overlay.prepared = None
        overlay.prepared_key = None
        overlay.geometry_generation = 0
        overlay.gpu_generation = -1
        overlay.projector = None
        overlay.path_backend = "registered_aov"
        overlay.native_lines = None
        # the registered-AOV backend projects curves on the GPU; only the usd_curves backend owns scene ribbon meshes
        overlay.usd_paths = None
        overlay.usd_generation = -1
        overlay.frame_metrics = {"updates": 0, "depth_rejected": 0, "geometry_discarded": 0}
        overlay.design_curve_count = 0
        overlay.frame = Widget()
        overlay.depth_latest = None
        overlay.scene_view = SimpleNamespace(computed_width=1800.0, computed_height=1200.0, get_ray_from_ndc=lambda xy: ([*xy, 1.0], [0.0, 0.0, -1.0]))
        overlay.initialize_contexts()
        return overlay

    def test_history_indices_score_closed_blocks_once_and_draw_the_open_block_raw(self):
        overlay = self.overlay()
        angle = np.linspace(0.0, 2 * np.pi, 1400)
        trail = np.column_stack((np.cos(angle), np.sin(angle), 0.05 * np.sin(5 * angle))) * 1.5e11
        eye = np.array([0.0, 0.0, 6.0e11])
        basis = np.eye(3)
        origin = np.zeros(3)
        scale = 0.25 / 2000.0
        key = ("b", "Earth", "heliocentric", 0)
        # the fixture knob returns defaults, so blocks are 128 vertices long
        first = overlay.history_indices(key, trail[:1000], eye, origin, basis, scale)
        cached = overlay.history_pyramid[key]
        self.assertEqual(cached["count"], 896, "seven blocks of 128 have closed; the eighth is still open")
        self.assertEqual(len(cached["importance"]), 896)
        self.assertLess(len(first), 1000)
        self.assertEqual((first[0], first[-1]), (0, 999))
        self.assertTrue(np.array_equal(first[first >= 896], np.arange(896, 1000)), "the open block is drawn raw")
        scored = cached["importance"].copy()
        grown = overlay.history_indices(key, trail[:1050], eye, origin, basis, scale)
        self.assertEqual(overlay.history_pyramid[key]["count"], 1024, "one more block closed; the earlier blocks are not rescored")
        np.testing.assert_array_equal(overlay.history_pyramid[key]["importance"][:896], scored)
        self.assertTrue(np.array_equal(grown[grown >= 1024], np.arange(1024, 1050)))
        self.assertLess(np.sum(grown < 1024), 1024)
        # a trail that shrank (a branch reset) starts its blocks over
        reset = overlay.history_indices(key, trail[:100], eye, origin, basis, scale)
        self.assertTrue(np.array_equal(reset, np.arange(100)))
        self.assertEqual(overlay.history_pyramid[key]["count"], 0)

    def test_new_calendar_year_invalidates_the_projector_copy_of_last_years_geometry(self):
        overlay = self.overlay()
        overlay.start_pyramid = lambda: None
        overlay.prepared = {"gathered": [], "context_key": None, "geometry_key": "2026"}
        overlay.prepared_key = "2026"
        overlay.gpu_generation = overlay.geometry_generation
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paths_2027.npz"
            np.savez(path, year=np.array(2027))
            overlay.load_paths({"path": str(path), "sha256": sha256(path), "year": 2027})
        self.assertIsNone(overlay.prepared)
        self.assertNotEqual(overlay.gpu_generation, overlay.geometry_generation, "the next frame must replace the projector's records before projecting")

    def test_live_update_places_marker_with_paths_hidden_and_preserves_camera_and_state(self):
        overlay = self.overlay()
        runtime = overlay.runtime
        eye = runtime.eye.copy()
        rotation = runtime.rotation.copy()
        before = self.snapshot["states"].copy()
        overlay.update()
        marker, label = overlay.labels[-1]
        self.assertTrue(marker.visible)
        self.assertEqual(label.text, "VERITAS H")
        self.assertFalse(overlay.labels[len(runtime.ref.names)][0].visible)
        self.assertIs(runtime.snapshot, self.snapshot)
        self.assertIs(runtime.encounter.packet, self.packet)
        self.assertEqual(runtime.focus, "manual-target")
        np.testing.assert_array_equal(runtime.eye, eye)
        np.testing.assert_array_equal(runtime.rotation, rotation)
        np.testing.assert_array_equal(self.snapshot["states"], before)
        leader_visible = overlay.leaders[-1].visible
        transform = marker.transform.copy()
        overlay.last = 0.0
        overlay.update()
        self.assertEqual(overlay.leaders[-1].visible, leader_visible)
        np.testing.assert_array_equal(marker.transform, transform)

    def test_live_update_hides_inactive_stale_marker_and_recovers_coherent_packet(self):
        overlay = self.overlay()
        overlay.update()
        marker = overlay.labels[-1][0]
        overlay.runtime.encounter.packet = {**self.packet, "active": False}
        overlay.last = 0.0
        overlay.update()
        self.assertFalse(marker.visible)
        self.assertFalse(overlay.leaders[-1].visible)
        overlay.runtime.encounter.packet = {**self.packet, "et": 124.0}
        overlay.last = 0.0
        with self.assertRaisesRegex(ValueError, "synchronized"):
            overlay.update()
        self.assertFalse(marker.visible)
        overlay.runtime.encounter.packet = self.packet
        overlay.last = 0.0
        overlay.update()
        self.assertTrue(marker.visible)
        overlay.runtime.encounter.packet = None
        overlay.last = 0.0
        overlay.update()
        self.assertFalse(marker.visible)

    def test_live_update_reprojects_a_new_inspector_branch_without_world_replacement(self):
        overlay = self.overlay()
        overlay.update()
        original = np.array(overlay.leaders[-1].start)
        state = np.asarray(self.packet["body_state"]).copy()
        state[0] += 3.0
        overlay.runtime.encounter.packet = {
            **self.packet,
            "branch": "inspector-b",
            "body_state": tuple(state),
            "relative_com_state": tuple(state - self.snapshot["states"][1]),
        }
        overlay.last = 0.0
        overlay.update()
        self.assertIs(overlay.runtime.snapshot, self.snapshot)
        self.assertGreater(overlay.leaders[-1].start[0], original[0])
        self.assertTrue(overlay.labels[-1][0].visible)

    def test_worker_prepares_path_geometry_while_markers_follow_every_frame_and_drains_before_shared_state_changes(self):
        import time

        overlay = self.overlay(worker=True)
        marker, label = overlay.labels[-1]
        marker.visible = False
        overlay.update()
        self.assertIsNotNone(overlay.pending, "the first frame hands path geometry to the worker")
        self.assertTrue(marker.visible, "the current-state marker is laid out on the presentation update, not after the worker")
        deadline = time.perf_counter() + 5.0
        while overlay.pending is not None and time.perf_counter() < deadline:
            overlay.last = 0.0
            overlay.update()
        self.assertIsNone(overlay.pending)
        self.assertTrue(marker.visible)
        self.assertEqual(label.text, "VERITAS H")
        self.assertGreater(overlay.last_compute_s, 0.0)
        synchronous = self.overlay()
        synchronous.update()
        np.testing.assert_allclose(marker.transform, synchronous.labels[-1][0].transform)
        overlay.last = 0.0
        overlay.runtime.encounter.packet = {**self.packet, "et": 124.0}
        with self.assertRaisesRegex(ValueError, "synchronized"):
            overlay.update()
        overlay.runtime.encounter.packet = self.packet
        overlay.last = 0.0
        # each accepted state arrives as a new snapshot object, whose path geometry the worker prepares again
        overlay.runtime.snapshot = types.MappingProxyType(dict(self.snapshot))
        overlay.update()
        self.assertIsNotNone(overlay.pending)
        overlay.drain()
        self.assertIsNone(overlay.pending, "drain finishes the in-flight frame before path or history state is replaced")

    def test_curves_are_pooled_per_colour_so_a_reused_curve_never_shows_another_body(self):
        overlay = self.overlay()
        overlay.content = overlay.legend_transform
        blue, white = (0.3, 0.4, 0.9, 0.55), (1.0, 1.0, 1.0, 0.55)
        chain2 = np.array([[0.0, 0.0], [0.1, 0.0]])
        chain3 = np.array([[0.0, 0.1], [0.1, 0.1], [0.2, 0.1]])

        def frame(projected):
            return {
                "identity": ("f",),
                "projected": projected,
                "canvas": np.array([100.0, 100.0]),
                "legend_visible": False,
                "legend": "",
                "design_curve_count": 0,
                "drawn_points": 0,
                "active_markers": {},
                "l2_visible": False,
                "texts": {},
                "reserved": [],
                "layout_error": None,
                "visible": [],
                "anchors": [],
                "locations": [],
                "padding": 0.0,
            }

        # frame one: a white two-point Roman dash then a blue Neptune piece; frame two: the white chain is gone and a blue two-point piece takes the first slot
        overlay.apply(frame([(chain2, white, "reference", [1, 1]), (chain3, blue, "reference", [1, 1, 1])]))
        overlay.apply(frame([(chain2, blue, "reference", [1, 1])]))

        def pool(color, capacity):
            # pools are keyed by colour, configured width and capacity; the width is the configured orbit width either way
            return next(curves for (key_color, _, key_capacity), curves in overlay.lines.items() if key_color == color and key_capacity == capacity)

        white_pool = pool(white, 2)
        self.assertEqual(len(white_pool), 1)
        self.assertFalse(white_pool[0].visible, "the white curve is hidden, never recoloured")
        self.assertTrue(all(c == white for c in white_pool[0].colors))
        # the blue three-point curve keeps its power-of-two capacity and is hidden; the blue two-point chain gets its own curve, so no curve ever changes vertex count
        self.assertFalse(pool(blue, 4)[0].visible)
        self.assertEqual(len(pool(blue, 4)[0].positions), 4)
        two = pool(blue, 2)
        self.assertEqual([curve.visible for curve in two], [True])
        self.assertTrue(all(c == blue for c in two[0].colors), "a blue chain only ever lands on a blue curve")
        self.assertEqual(overlay.visible_curves, 1)
        # a leader shown for a displaced label is hidden the frame that label is no longer placed
        overlay.leaders = [types.SimpleNamespace(visible=False) for _ in overlay.labels]
        overlay.leaders[0].visible = True
        overlay.apply(frame([]))
        self.assertFalse(overlay.leaders[0].visible, "a stale leader never outlives its label")

    def test_path_origin_is_the_earliest_epoch_shown_and_a_reset_clears_it(self):
        overlay = self.overlay()
        runtime = overlay.runtime
        runtime.snapshot = {**self.snapshot, "et": 500.0}
        self.assertEqual(overlay.path_origin_for(runtime), 500.0)
        runtime.snapshot = {**self.snapshot, "et": 900.0}
        self.assertEqual(overlay.path_origin_for(runtime), 500.0, "moving forward keeps day zero")
        runtime.snapshot = {**self.snapshot, "et": 100.0}
        self.assertEqual(overlay.path_origin_for(runtime), 100.0, "a rewind moves day zero back to where the clock went")
        runtime.path_origin_clear = True
        runtime.snapshot = {**self.snapshot, "et": 700.0}
        self.assertEqual(overlay.path_origin_for(runtime), 700.0, "a transport reset starts the paths over where it lands")
        self.assertFalse(runtime.path_origin_clear)

    def test_live_update_projects_behind_camera_and_body_occultation(self):
        overlay = self.overlay()
        overlay.runtime.rotation = np.diag([-1.0, 1.0, -1.0])
        overlay.update()
        self.assertEqual(overlay.labels[-1][1].text, "VERITAS H (behind)")
        overlay = self.overlay()
        overlay.runtime.eye = np.asarray(self.packet["body_state"][:3]) + [0.0, 0.0, 20.0]
        bodies = overlay.runtime.ref.bodies
        bodies[1]["spice_id"] = 399
        states = self.snapshot["states"].copy()
        states[1, :3] = np.asarray(self.packet["body_state"][:3]) + [0.0, 0.0, 10.0]
        overlay.runtime.snapshot = {**self.snapshot, "states": states, "orientations": {"Earth": np.eye(3)}}
        overlay.update()
        self.assertEqual(overlay.labels[-1][1].text, "VERITAS H (occulted by Earth)")


if __name__ == "__main__":
    unittest.main()



def test_project_curves_carries_image_plane_depth():
    from observatory.frames import project_curves

    eye = np.zeros(3)
    rotation = np.eye(3)
    curve = np.array([[0.0, 0.0, -2.0], [0.0, 0.0, -8.0]])
    (segments,) = project_curves([curve], eye, rotation, 1.0, 1.0, 0.01, depth=True)
    assert segments.shape == (1, 2, 3)
    assert np.allclose(segments[0, :, 2], [2.0, 8.0])
    (flat,) = project_curves([curve], eye, rotation, 1.0, 1.0, 0.01)
    assert flat.shape == (1, 2, 2)


def test_depth_hidden_chains_cuts_where_rendered_geometry_is_nearer():
    from observatory.frames import depth_bbox, depth_hidden_chains

    height, width = 100, 200
    depth = np.full((height, width), np.inf, dtype=np.float32)
    # a rendered body occupies columns 80..119 at 5 m; everything else is empty sky
    depth[:, 80:120] = 5.0
    box = depth_bbox(depth)
    assert box == (80, 0, 119, height - 1)
    # a horizontal chain at 20 m crossing the whole screen at row 50 (ndc y = 0)
    far = np.array([[-1.0, 0.0, 20.0], [1.0, 0.0, 20.0]])
    chains = depth_hidden_chains(far, depth, box, 1.0, 0.01, 0.0)
    assert len(chains) == 2
    left, right = chains
    assert left[0].tolist() == [-1.0, 0.0] and right[-1].tolist() == [1.0, 0.0]
    # the cut lands at the body's silhouette columns, within one sample step
    assert abs((left[-1][0] + 1) * 0.5 * width - 80) <= 1.0
    assert abs((right[0][0] + 1) * 0.5 * width - 120) <= 1.0
    # the same chain at 2 m sits in front of the body and is not cut
    near = np.array([[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    assert len(depth_hidden_chains(near, depth, box, 1.0, 0.01, 0.0)) == 1
    # a chain entirely behind the body disappears; a chain away from the body box passes untouched
    behind = np.array([[-0.15, 0.0, 20.0], [0.15, 0.0, 20.0]])
    assert depth_hidden_chains(behind, depth, box, 1.0, 0.01, 0.0) == []
    aside = np.array([[-1.0, 0.5, 20.0], [-0.5, 0.5, 20.0]])
    assert len(depth_hidden_chains(aside, depth, box, 1.0, 0.01, 0.0)) == 1
    assert depth_bbox(np.full((4, 4), np.inf)) is None


def test_depth_hidden_chains_interpolates_depth_perspectively():
    from observatory.frames import depth_bbox, depth_hidden_chains

    depth = np.full((100, 200), np.inf, dtype=np.float32)
    depth[:, 100:101] = 6.0
    box = depth_bbox(depth)
    # a chain from 2 m at the left edge to 20 m at the right edge: at screen centre 1/z is the mean of 1/2 and 1/20, so z = 3.64 m, in front of the 6 m body
    chain = np.array([[-1.0, 0.0, 2.0], [1.0, 0.0, 20.0]])
    assert len(depth_hidden_chains(chain, depth, box, 1.0, 0.01, 0.0)) == 1
    # reversed depths put the centre behind the body
    chain = np.array([[-1.0, 0.0, 20.0], [1.0, 0.0, 2.0]])
    assert len(depth_hidden_chains(chain, depth, box, 1.0, 0.01, 0.0)) == 1
    depth[:, 100:101] = 3.0
    chain = np.array([[-1.0, 0.0, 2.0], [1.0, 0.0, 20.0]])
    assert len(depth_hidden_chains(chain, depth, depth_bbox(depth), 1.0, 0.01, 0.0)) == 2


def test_wing_drive_faces_the_sun_within_its_limit_and_reports_area():
    from observatory.array_drive import array_illumination, sun_direction_body, upright_reference, wing_drive_angle, wing_normal_body

    limit = np.radians(80.0)
    # Sun straight ahead (+Y): rest angle, front face fully lit
    assert wing_drive_angle([0.0, 1.0, 0.0], limit) == 0.0
    # Sun to +X: the wing turns so its normal follows; the drive limit clamps the quarter turn
    angle = wing_drive_angle([1.0, 0.0, 0.0], limit)
    assert abs(abs(angle) - limit) < 1e-12
    # Sun at 30 degrees off the boresight toward +X: normal aligns exactly, cosine one
    sun = np.array([np.sin(np.radians(30.0)), np.cos(np.radians(30.0)), 0.0])
    angle = wing_drive_angle(sun, limit)
    assert abs(float(wing_normal_body(angle) @ sun) - 1.0) < 1e-9
    # Sun behind (-Y): either face works, the angle stays inside a quarter turn and the rear arrays light up
    angle = wing_drive_angle([0.0, -1.0, 0.0], limit)
    assert abs(angle) < 1e-12
    report = array_illumination([0.0, -1.0, 0.0], angle, 0.3, 2, 0.2304, 2)
    assert abs(report["wing_area_m2"] - 0.6) < 1e-9 and abs(report["rear_area_m2"] - 0.4608) < 1e-9
    # Sun along the hinge axis: no authority, rest angle, no wing power
    assert wing_drive_angle([0.0, 0.0, 1.0], limit) == 0.0
    assert array_illumination([0.0, 0.0, 1.0], 0.0, 0.3, 2, 0.2304, 2)["total_area_m2"] == 0.0
    # body-frame Sun direction from an inertial pose
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    body = sun_direction_body(rotation, [10.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.allclose(body, rotation.T @ np.array([1.0, 0.0, 0.0]))
    assert upright_reference("ecliptic_north", [1.0, 0.0, 0.0]).tolist() == [0.0, 0.0, 1.0]
    assert upright_reference("target_ring", [1.0, 0.0, 0.0]).tolist() == [1.0, 0.0, 0.0]


def test_cruise_attitude_turns_the_back_to_the_sun_and_stands_the_h_upright():
    from observatory.array_drive import cruise_attitude
    from observatory.encounter import pointing

    sun = np.array([1.0e11, 0.3e11, 0.0])
    rotation = cruise_attitude(sun, "ecliptic_north", pointing)
    unit = sun / np.linalg.norm(sun)
    # body -Y sunward: the rear arrays and the wings' back faces take the Sun, the cameras look away
    assert np.allclose(rotation[:, 1], -unit)
    # body +Z toward ecliptic north: the arm axis stands upright in a north-up view
    assert rotation[2, 2] > 0.999
    assert np.allclose(rotation @ rotation.T, np.eye(3)) and np.linalg.det(rotation) > 0


def test_controlled_spacecraft_follow_their_ephemeris_while_covered_and_coast_after():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from observatory.dynamics import Propagator

    # a propagator shell with two crafts among four bodies; the reference is the flown truth while covered
    p = Propagator.__new__(Propagator)
    p.ref = SimpleNamespace(names=["Sun", "Earth", "JWST", "Roman"], indices={"Sun": 0, "Earth": 1, "JWST": 2, "Roman": 3}, crafts={"JWST": {}, "Roman": {}})
    p.craft_indices = np.array([2, 3])
    p.spacecraft_follow_reference = True
    p.coast_started = {}
    p.activity = Mock()
    state = np.arange(24, dtype=float).reshape(4, 6)
    reference = state + 100.0
    active = np.array([True, True, True, True])
    known = np.array([True, True, True, False])
    p.hold_spacecraft(state, active, known, reference, 10.0)
    assert np.array_equal(state[2], reference[2]), "a covered spacecraft sits on its ephemeris"
    assert np.array_equal(state[3], np.arange(18, 24, dtype=float)), "an uncovered spacecraft keeps its propagated state"
    assert p.coast_started == {"Roman": 10.0}
    p.activity.emit.assert_called_once()
    assert p.activity.emit.call_args.args[0] == "physics.uncontrolled_coast"
    control = p.spacecraft_control(active, known)
    assert control == {"JWST": {"control": "official_ephemeris"}, "Roman": {"control": "uncontrolled_coast", "since_et": 10.0}}
    # coverage returns: the coast record clears and the vehicle is back on its ephemeris
    known[3] = True
    p.hold_spacecraft(state, active, known, reference, 20.0)
    assert p.coast_started == {} and np.array_equal(state[3], reference[3])
    # an inactive spacecraft is neither held nor reported as coasting
    active[2] = False
    assert p.spacecraft_control(active, known)["JWST"] == {"control": "inactive"}


def test_year_window_shares_a_sample_at_each_boundary_of_the_displayed_year():
    from observatory.orbit_context import year_window

    times = np.arange(0.0, 100.0, 10.0)
    window = year_window(times, 25.0, 65.0)
    assert window == slice(2, 8), "the sample before the year start and the one after its end are kept so the arc reaches both edges"
    assert year_window(times, -5.0, 1000.0) == slice(0, 10)
    assert year_window(times, 200.0, 300.0) == slice(9, 10), "a year past the trajectory keeps only the last sample"


class TraveledPathTests(unittest.TestCase):
    names = ["Sun", "Earth", "Moon", "Mercury"]

    def states(self, et):
        # Sun fixed at the origin, Earth on a unit circle with a one-year period, Moon beside Earth, Mercury on a quarter-radius circle four times as fast
        year = 365.25 * 86400.0
        states = np.zeros((4, 6))
        a = 2 * np.pi * et / year
        states[1, :3] = [np.cos(a), np.sin(a), 0.0]
        states[1, 3:] = 2 * np.pi / year * np.array([-np.sin(a), np.cos(a), 0.0])
        states[2] = states[1]
        states[2, 0] += 0.01
        b = 4 * a
        states[3, :3] = 0.25 * np.array([np.cos(b), np.sin(b), 0.0])
        states[3, 3:] = 0.25 * 4 * 2 * np.pi / year * np.array([-np.sin(b), np.cos(b), 0.0])
        return states, np.ones(4, dtype=bool)

    def test_day_zero_shows_nothing_and_ten_years_show_ten_earth_loops(self):
        year = 365.25 * 86400.0
        traveled = TraveledPaths(self.names, 86400.0)
        traveled.reset(0.0)
        self.assertEqual(traveled.extend(self.states, 0.0, 5000), 1, "day zero holds only the origin sample")
        self.assertEqual(traveled.segments("Earth", "heliocentric", 0.0), [], "one sample is not a path")
        added = traveled.extend(self.states, 10 * year, 5000)
        self.assertEqual(added, 3652)
        self.assertEqual(traveled.pending(10 * year), 0)
        earth = traveled.segments("Earth", "heliocentric", 10 * year)[0]
        angle = np.unwrap(np.arctan2(earth[:, 1], earth[:, 0]))
        self.assertAlmostEqual((angle[-1] - angle[0]) / (2 * np.pi), 10.0, delta=0.02, msg="ten years of Earth is ten loops around the Sun")
        mercury = traveled.segments("Mercury", "heliocentric", 10 * year)[0]
        angle = np.unwrap(np.arctan2(mercury[:, 1], mercury[:, 0]))
        self.assertAlmostEqual((angle[-1] - angle[0]) / (2 * np.pi), 40.0, delta=0.1)
        # an earlier epoch shows only the part traveled by then; a new day zero clears everything
        self.assertEqual(len(traveled.segments("Earth", "heliocentric", 100 * 86400.0)[0]), 101)
        traveled.reset(5 * year)
        self.assertIsNone(traveled.filled_to())
        self.assertEqual(traveled.segments("Earth", "heliocentric", 10 * year), [])

    def test_fill_is_bounded_per_call_and_resumes_on_the_grid(self):
        traveled = TraveledPaths(self.names, 3600.0)
        traveled.reset(0.0)
        self.assertEqual(traveled.extend(self.states, 86400.0, 10), 10)
        self.assertEqual(traveled.pending(86400.0), 15)
        self.assertEqual(traveled.extend(self.states, 86400.0, 100), 15)
        self.assertEqual(traveled.filled_to(), 24 * 3600.0)
        self.assertEqual(traveled.extend(self.states, 86400.0, 100), 0, "a filled window adds nothing")
        with self.assertRaises(ValueError):
            TraveledPaths(self.names, 0.0)
