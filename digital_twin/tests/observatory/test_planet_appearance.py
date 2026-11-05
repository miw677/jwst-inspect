"""Planet appearance gate: a textured disc passes, a flat-shaded one fails, and a missing binding fails regardless of the pixels."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from observatory.cli.data.fetch_earth_layers import fetch_epic_reference
from observatory.planet_appearance import (
    binding_source,
    capture_source,
    colour_waivers,
    disc_statistics,
    earth_surface_statistics,
    gate_record,
    judge,
    judge_earth,
    judge_sun,
    texture_statistics,
)


def disc(size, texture):
    yy, xx = np.mgrid[0:size, 0:size]
    radius = size * 0.4
    inside = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < radius**2
    # limb-darkened shading every sphere has; texture adds a deterministic high-frequency pattern
    shade = np.sqrt(np.clip(1 - ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / radius**2, 0, 1))
    rng = np.random.default_rng(50)
    pattern = rng.uniform(0.6, 1.0, size=(size, size)) if texture else np.ones((size, size))
    value = 200 * shade * pattern
    image = np.zeros((size, size, 3))
    for channel, gain in enumerate((1.0, 0.85, 0.6)):
        image[..., channel] = np.where(inside, value * gain, 0.0)
    return image.clip(0, 255)


class PlanetGateTests(unittest.TestCase):
    def test_textured_disc_passes_flat_disc_fails_and_a_featureless_source_is_allowed(self):
        rng = np.random.default_rng(50)
        texture = np.zeros((128, 256, 3))
        pattern = rng.uniform(0.6, 1.0, size=(128, 256))
        for channel, gain in enumerate((1.0, 0.85, 0.6)):
            texture[..., channel] = 200 * pattern * gain
        source = texture_statistics(texture)
        self.assertFalse(source["featureless"])
        textured = disc_statistics(disc(400, texture=True))
        flat = disc_statistics(disc(400, texture=False))
        self.assertEqual(judge(textured, source)["verdict"], "passed", textured)
        verdict = judge(flat, source)
        self.assertEqual(verdict["verdict"], "failed", flat)
        self.assertTrue(any("flat shade" in problem for problem in verdict["problems"]))
        # a featureless source such as Uranus renders flat legitimately and passes on colour alone
        uniform = np.zeros((64, 128, 3))
        for channel, gain in enumerate((1.0, 0.85, 0.6)):
            uniform[..., channel] = 200 * gain
        featureless = texture_statistics(uniform)
        self.assertTrue(featureless["featureless"])
        self.assertEqual(judge(flat, featureless)["verdict"], "passed")
        # the wrong colour fails whatever the detail
        blue = np.zeros((64, 128, 3))
        blue[..., 2] = 200
        self.assertEqual(judge(textured, texture_statistics(blue))["verdict"], "failed")

    def test_empty_frame_is_no_body(self):
        row = disc_statistics(np.zeros((300, 300, 3)))
        self.assertEqual(row["verdict"], "no_body")
        self.assertEqual(judge(row, {"chromaticity": [0.4, 0.35, 0.25], "luminance_std_over_mean": 0.2, "featureless": False})["verdict"], "failed")

    def test_record_requires_a_bound_texture_for_every_body(self):
        good = {"binding": {"textures": [{"file": "/x/Mars.png"}]}, "judgement": {"verdict": "passed"}}
        bare = {"binding": {"textures": []}, "judgement": {"verdict": "passed"}}
        self.assertTrue(gate_record(["Mars"], {"Mars": good}, "/tmp/r")["passed"])
        self.assertFalse(gate_record(["Mars", "Venus"], {"Mars": good, "Venus": bare}, "/tmp/r")["passed"])
        self.assertFalse(gate_record(["Mars", "Venus"], {"Mars": good}, "/tmp/r")["passed"])
        self.assertFalse(gate_record([], {}, "/tmp/r")["passed"])

    def test_flat_sun_fails_in_every_renderer(self):
        rendered = {"saturated_fraction": 0.0, "highpass_residual_over_mean": 0.01, "chromaticity": [1 / 3] * 3}
        for renderer in ("PathTracing", "RealTimePathTracing", "RaytracedLighting"):
            result = judge_sun(rendered, {"limb_over_centre": 1.0}, {"rendermode": renderer})
            self.assertEqual(result["verdict"], "failed")
            self.assertTrue(result["limb_judged"])

    def test_earth_needs_visible_ocean_and_land_beyond_white_clouds(self):
        image = np.zeros((400, 400, 3))
        yy, xx = np.indices(image.shape[:2])
        inside = np.hypot(xx - 200, yy - 200) < 160
        image[inside & (xx < 200)] = [20, 55, 110]
        image[inside & (xx >= 200)] = [100, 125, 45]
        clouds = inside & (yy > 170) & (yy < 230)
        image[clouds] = 240
        binding = {"ocean_meshes": [{"prim": "/Earth/Ocean", "material": "/Earth/Looks/Ocean", "points": 100, "normals": 100, "interpolation": "vertex", "finite": True, "unit_length_max_error": 0.0}]}
        sources = {"land": [{"sha256": "fixture"}], "ocean": [{"sha256": "fixture"}], "terrain_manifests": [{"sha256": "fixture"}]}
        source = {"featureless": True}
        self.assertEqual(judge_earth(image, source, binding, sources)["verdict"], "passed")
        for name, half in (("ocean", xx < 200), ("land", xx >= 200)):
            broken = image.copy()
            broken[inside & half & ~clouds] = [1, 2, 4]
            result = judge_earth(broken, source, binding, sources)
            self.assertEqual(result["verdict"], "failed", name)
            self.assertTrue(any(f"visible {name}" in problem for problem in result["problems"]), result)
        cloud_only = image.copy()
        cloud_only[~clouds] = 0
        self.assertEqual(judge_earth(cloud_only, source, binding, sources)["verdict"], "failed")
        self.assertNotIn("Earth", colour_waivers())
        binding["ocean_meshes"][0]["normals"] = 0
        self.assertEqual(judge_earth(image, source, binding, sources)["verdict"], "failed")
        binding["ocean_meshes"][0]["normals"] = 100
        binding["ocean_meshes"][0]["interpolation"] = "faceVarying"
        self.assertEqual(judge_earth(image, source, binding, sources)["verdict"], "failed")
        self.assertEqual(judge_earth(image, source, binding, {})["verdict"], "failed")

    def test_earth_blue_atmospheric_rim_cannot_stand_in_for_ocean(self):
        image = np.zeros((400, 400, 3))
        yy, xx = np.indices(image.shape[:2])
        radius = np.hypot(xx - 200, yy - 200)
        image[radius < 160] = [100, 125, 45]
        image[(radius > 145) & (radius < 160)] = [20, 55, 110]
        self.assertEqual(earth_surface_statistics(image)["ocean_candidate_pixels"], 0)

    def test_epic_selects_available_date_and_nearest_hour_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def retained_fetch(url, path, metadata):
                path.parent.mkdir(parents=True, exist_ok=True)
                if url.endswith("/all"):
                    payload = [{"date": "2025-09-14"}, {"date": "2025-09-16"}]
                elif "/api/" in url:
                    payload = [{"image": "morning", "date": "2025-09-14 08:00:00"}, {"image": "noon", "date": "2025-09-14 12:30:00"}]
                else:
                    path.write_bytes(b"retained image fixture")
                    return {"url": url, "path": str(path), "sha256": "fixture"}
                path.write_text(json.dumps(payload))
                return {"url": url, "path": str(path), "sha256": "fixture"}
            with patch("observatory.cli.data.fetch_earth_layers.fetch", side_effect=retained_fetch), patch("observatory.cli.data.fetch_earth_layers.read_image", return_value=np.full((100, 100, 3), 128)):
                record = fetch_epic_reference(root, "2025-09-15", hour=12.0)
            self.assertEqual(record["selection"]["date"], "2025-09-14")
            self.assertEqual(record["selection"]["requested_date"], "2025-09-15")
            self.assertTrue(record["image"]["url"].endswith("/2025/09/14/png/noon.png"))
            self.assertEqual(record["audit"]["raw_rows"], 2)
            self.assertTrue((root / "outputs/earth_layers/epic_reference/latest.json").is_file())

    def test_in_session_sources_carry_the_body_and_path(self):
        self.assertIn('name = "Mars"', binding_source("Mars"))
        source = capture_source("/tmp/out.png", stall_s=12.0)
        self.assertIn('path = "/tmp/out.png"', source)
        self.assertIn("12.0", source)
        compile(binding_source("Earth"), "earth_binding", "exec")
        self.assertIn("GetNormalsInterpolation", binding_source("Earth"))


if __name__ == "__main__":
    unittest.main()
