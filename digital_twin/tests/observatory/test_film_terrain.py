"""Check the film terrain prefetch plan, cache status and the recording preflight without building real tiles."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from observatory import film_terrain
from observatory.common import atomic_json, sha256
from observatory.terrain import SurfaceModel
from observatory.terrain_planner import TerrainPlanner
from observatory.terrain_tiles import TileFactory, roots


def script(chapters):
    return {"schema": "observatory-film-v1", "title": "fixture", "chapters": chapters}


class FilmTerrainTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        array = self.root / "elevation.npy"
        np.save(array, np.full((4, 8), 2, dtype=np.float32))
        source = {"array": str(array), "array_sha256": sha256(array), "metadata": {"source_unit_to_m": 1.0}, "minimum_source_units": 2.0}
        model = SurfaceModel({"elevation": source, "reference": {"semi_major_m": 1000.0, "inverse_flattening": 0.0}})
        factory = TileFactory.__new__(TileFactory)
        factory.directory = self.root / "derived"
        factory.key = "fixture-key"
        factory.models = {"Moon": model}
        factory.segments = 2
        factory.texture_size = 4
        factory.gutter = 1
        factory.images = {"Moon": SimpleNamespace(transform=SimpleNamespace(a=45.0, e=-45.0))}
        self.factory = factory
        self.planner = TerrainPlanner(factory)
        self.optics = {"focal_pixels": 3500.0, "tangents": (0.36, 0.2)}

    def test_sphere_directions_are_unit_and_spread(self):
        directions = film_terrain.sphere_directions(64)
        self.assertEqual(directions.shape, (64, 3))
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)
        self.assertLess(abs(directions.mean(axis=0)).max(), 0.1)
        with self.assertRaises(ValueError):
            film_terrain.sphere_directions(0)

    def test_chapter_views_follow_focus_across_chapters(self):
        views = film_terrain.chapter_views(
            script(
                [
                    {"id": "a", "title": "A", "actions": [["focus", {"target": "Sun", "preset": "solar_system"}]]},
                    {"id": "b", "title": "B", "actions": [["focus", {"target": "Moon", "preset": "body"}]]},
                    {"id": "c", "title": "C", "actions": [["preset", {"preset": "limb"}]]},
                    {"id": "d", "title": "D", "actions": [["focus", {"target": "JWST", "preset": "body"}]]},
                ]
            ),
            {"Moon", "Earth"},
        )
        self.assertEqual([(v["chapter"], v["body"], v["preset"]) for v in views], [("b", "Moon", "body"), ("c", "Moon", "limb")])

    def test_requested_tiles_cover_roots_and_refine_only_for_standoff_chapters(self):
        far = film_terrain.requested_tiles(
            self.factory,
            self.planner,
            script([{"id": "a", "title": "A", "actions": [["focus", {"target": "Moon", "preset": "orbit_oblique"}]]}]),
            self.optics,
            samples=8,
        )
        self.assertEqual(far["requests"]["Moon"], sorted(list(key) for key in roots()))
        self.assertEqual(far["standoff_views"], [])
        near = film_terrain.requested_tiles(
            self.factory,
            self.planner,
            script([{"id": "a", "title": "A", "actions": [["focus", {"target": "Moon", "preset": "limb"}]]}]),
            self.optics,
            samples=8,
        )
        self.assertGreaterEqual(len(near["requests"]["Moon"]), len(roots()))
        self.assertEqual(near["standoff_views"][0]["preset"], "limb")
        self.assertAlmostEqual(near["standoff_views"][0]["distance_m"], 1350.0)
        surface = film_terrain.requested_tiles(
            self.factory,
            self.planner,
            script([{"id": "a", "title": "A", "actions": [["focus", {"target": "Moon", "preset": "surface"}]]}]),
            self.optics,
            samples=8,
        )
        self.assertEqual([v["chapter"] for v in surface["surface_views"]], ["a"])

    def test_cache_status_and_preflight_report_missing_tiles_and_key_mismatch(self):
        requests = {"Moon": [[0, 0, 0], [0, 1, 0]]}
        atomic_json(self.factory.directory / "Moon/0_0_0/manifest.json", {"fixture": True})
        rows = film_terrain.cache_status(self.factory.directory, requests)
        self.assertEqual([row["cached"] for row in rows], [True, False])
        manifest = self.root / "prefetch/manifest.json"
        atomic_json(manifest, {"schema": film_terrain.SCHEMA, "cache_key": "fixture-key", "cache_directory": str(self.factory.directory), "requests": requests})
        with self.assertRaisesRegex(RuntimeError, "uncached tile"):
            film_terrain.preflight(manifest, "fixture-key")
        with self.assertRaisesRegex(RuntimeError, "rebuild the prefetch"):
            film_terrain.preflight(manifest, "other-key")
        atomic_json(self.factory.directory / "Moon/0_1_0/manifest.json", {"fixture": True})
        result = film_terrain.preflight(manifest, "fixture-key")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["tiles"], 2)
        # a prefetch is bound to the script bytes it was built from; an edited script needs a fresh prefetch
        script = self.root / "film.json"
        script.write_text("{}")
        atomic_json(
            manifest,
            {
                "schema": film_terrain.SCHEMA,
                "cache_key": "fixture-key",
                "cache_directory": str(self.factory.directory),
                "requests": requests,
                "script": {"sha256": sha256(script)},
            },
        )
        self.assertEqual(film_terrain.preflight(manifest, "fixture-key", script_path=script)["status"], "ready")
        script.write_text('{"edited": true}')
        with self.assertRaisesRegex(RuntimeError, "now hashes"):
            film_terrain.preflight(manifest, "fixture-key", script_path=script)
        atomic_json(manifest, {"schema": "other"})
        with self.assertRaises(ValueError):
            film_terrain.preflight(manifest, "fixture-key")

    def test_camera_optics_refuse_a_calibration_from_another_stage(self):
        stage = self.root / "outputs/solar_system_observatory.usdc"
        stage.parent.mkdir(parents=True)
        stage.write_bytes(b"stage")
        atomic_json(self.root / "outputs/camera.json", {"stage_sha256": "other", "focal_length": 24.0, "horizontal_aperture": 36.0, "vertical_aperture": 20.25})
        with self.assertRaisesRegex(ValueError, "different stage"):
            film_terrain.camera_optics(self.root)
        atomic_json(
            self.root / "outputs/camera.json", {"stage_sha256": sha256(stage), "focal_length": 24.0, "horizontal_aperture": 36.0, "vertical_aperture": 20.25}
        )
        optics = film_terrain.camera_optics(self.root)
        self.assertAlmostEqual(optics["focal_pixels"], 2560 * 24.0 / 36.0)
        self.assertAlmostEqual(optics["tangents"][0], 0.75)
        self.assertEqual(json.loads((self.root / "outputs/camera.json").read_text())["focal_length"], 24.0)


if __name__ == "__main__":
    unittest.main()
