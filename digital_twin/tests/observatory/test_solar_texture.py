"""Verify selection and native precision for source-projected photosphere diagnostics."""

import ast
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates

from observatory.common import knob, sha256
from observatory.solar import surface_probe_directions

STUDY = Path(__file__).resolve().parents[2]


class SolarTextureInputTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        path = STUDY / "src/observatory/cli/validate/analyze_solar_texture.py"
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.scope = {
            "np": np,
            "Path": Path,
            "sha256": sha256,
            "map_coordinates": map_coordinates,
            "json": json,
            "hashlib": hashlib,
            "knob": knob,
            "surface_probe_directions": surface_probe_directions,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), self.scope)

    def test_original_native_precision_survives_half_writer(self):
        data = np.array([[[1.000123, 2.000321, 3.000456, 1.0]]], dtype=np.float32)
        raw = self.root / "pixels.raw"
        raw.write_bytes(data.tobytes())
        npy = self.root / "pixels.npy"
        np.save(npy, data)
        exr = self.root / "pixels.exr"
        exr.write_bytes(b"paired writer identity fixture")
        stored = data.astype(np.float16)

        class Reader:
            def __init__(self, path):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def channels(self):
                return {"RGBA": SimpleNamespace(pixels=stored)}

        self.scope["OpenEXR"] = SimpleNamespace(File=Reader)
        row = {
            "path": str(exr),
            "sha256": sha256(exr),
            "native_hdr": {
                "raw": {"path": str(raw), "sha256": sha256(raw)},
                "npy": {"path": str(npy), "sha256": sha256(npy)},
                "buffer_size": len(data.tobytes()),
                "shape": list(data.shape),
                "dtype": data.dtype.str,
                "pair": {"file_matches_native_after_dtype_conversion": True},
            },
        }
        result, identity = self.scope["capture_pixels"](row, True)
        np.testing.assert_array_equal(result, data[:, :, :3].astype(float))
        self.assertNotEqual(result[0, 0, 0], float(stored[0, 0, 0]))
        self.assertEqual(identity["native_dtype"], data.dtype.str)
        stored[0, 0, 0] += 1.0
        with self.assertRaisesRegex(ValueError, "paired EXR"):
            self.scope["capture_pixels"](row, True)
        stored = data.astype(np.float16)
        raw.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "callback identity"):
            self.scope["capture_pixels"](row, True)

    def test_only_clear_enabled_rows_are_appearance_evidence(self):
        candidate = self.root / "candidate.json"
        candidate.write_text("{}")
        model = {"radius_m": 1.0, "continuum_contrast_map": "source"}
        identity = "source-qualified fixture"
        self.scope["load_appearance"] = lambda path: {"identity": identity, "model": model}
        rows = [
            {
                "renderer": "PathTracing",
                "enabled": enabled,
                "fixture": {"kind": kind, "occulted": occulted},
                "model": {**model, "appearance_identity": identity, "appearance_manifest_sha256": sha256(candidate)},
            }
            for kind, occulted in [("diffuse", False), ("photosphere", False), ("photosphere", True)]
            for enabled in (False, True)
        ]
        manifest = {
            "schema": "observatory-solar-camera-probe-v1",
            "status": "captures complete",
            "restored_at": "fixture",
            "physical_snapshot_preserved": True,
            "sources": [],
            "candidate": {"path": str(candidate), "sha256": sha256(candidate)},
            "captures": rows,
            "renderers": ["PathTracing"],
        }
        self.assertEqual(self.scope["appearance_captures"](self.root, manifest), [rows[3]])
        manifest["captures"].append(dict(rows[3]))
        with self.assertRaisesRegex(ValueError, "missing or duplicated"):
            self.scope["appearance_captures"](self.root, manifest)
        manifest["captures"].pop()
        manifest["physical_snapshot_preserved"] = False
        with self.assertRaisesRegex(ValueError, "restoration"):
            self.scope["appearance_captures"](self.root, manifest)

    def test_surface_requires_all_paired_directions_and_candidate_identity(self):
        candidate = self.root / "candidate.json"
        candidate.write_text("{}")
        model = {"radius_m": 1.0}
        identity = "prepared fixture"
        self.scope["load_appearance"] = lambda path: {"identity": identity, "model": model}
        directions = surface_probe_directions([[1, 1, 0], [0, 1, 1], [1, 0, 1]]).tolist()
        controls = {
            "camera_rotation": np.eye(3).tolist(),
            "camera_to_sun_m": [0, 0, -4],
            "horizontal_aperture": 1.0,
            "vertical_aperture": 1.0,
            "focal_length": 1.0,
            "camera_exposure": {},
            "linear_exposure_scale": 1.0,
            "renderer_settings": {},
            "physical_epoch_tdb_s": 1.0,
        }
        rows = [
            {
                **controls,
                "renderer": "PathTracing",
                "enabled": True,
                "fixture": {"kind": "photosphere", "direction": d, "occulted": o},
                "model": {**model, "appearance_identity": identity, "appearance_manifest_sha256": sha256(candidate)},
            }
            for d in directions
            for o in (False, True)
        ]
        manifest = {
            "schema": "observatory-solar-surface-probe-v1",
            "status": "captures complete",
            "restored_at": "fixture",
            "physical_snapshot_preserved": True,
            "sources": [],
            "scientific_recorder": {"sources": [], "methods": []},
            "candidate": {"path": str(candidate), "sha256": sha256(candidate)},
            "captures": rows,
            "renderers": ["PathTracing"],
            "directions": directions,
        }
        self.assertEqual(len(self.scope["appearance_captures"](self.root, manifest)), 3)
        for mutate, message in (
            (lambda x: x["captures"].pop(), "incomplete"),
            (lambda x: x["captures"][1]["model"].update(radius_m=2.0), "model differs"),
            (lambda x: x["captures"][1].update(focal_length=2.0), "paired controls"),
            (lambda x: x["captures"][1].update(renderer="RealTimePathTracing"), "pairs are incomplete"),
        ):
            changed = copy.deepcopy(manifest)
            mutate(changed)
            with self.assertRaisesRegex(ValueError, message):
                self.scope["appearance_captures"](self.root, changed)

    def scientific_fixture(self):
        camera = {
            "resolution": [4, 4],
            "eye_eclipj2000_m": [0.0, 0.0, 0.0],
            "camera_to_eclipj2000": np.eye(3).tolist(),
            "horizontal_aperture_usd": 1.0,
            "vertical_aperture_usd": 1.0,
            "focal_length_usd": 1.0,
            "meters_per_unit": 1000.0,
            "matrix_stage_units": np.eye(4).tolist(),
            "path": "/Camera",
        }
        params = {"renderProductResolution": np.array([4, 4]), "metersPerSceneUnit": 1000.0, "cameraViewTransform": np.eye(4).ravel()}
        files = []

        def retain(value, stem):
            if isinstance(value, np.ndarray):
                path = self.root / (stem + ".npy")
                np.save(path, value)
                files.append(path)
                return {"array_file": path.name, "shape": list(value.shape), "dtype": str(value.dtype)}
            if isinstance(value, dict):
                return {k: retain(v, stem + "_" + k) for k, v in value.items()}
            return value

        payload = {"annotators": {"distance_to_camera": {"product": {"data": np.ones((4, 4), dtype=np.float32)}}, "CameraParams": {"product": params}}}
        raw = self.root / "replicator.json"
        raw.write_text(json.dumps(retain(payload, "payload")))
        files.append(raw)
        state = self.root / "state.json"
        state.write_text(
            json.dumps(
                {
                    "camera": camera,
                    "body_names": ["Sun"],
                    "snapshot": {"states": [[0.0, 0.0, -3.5, 0, 0, 0]], "et": 42.0},
                    "physical_packet": {"identity": "source"},
                    "renderer": {"mode": "PathTracing"},
                    "render_product": "/Product",
                }
            )
        )
        files.append(state)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]}))
        return {
            "scientific": {"directory": str(self.root), "manifest": str(manifest), "manifest_sha256": sha256(manifest), "synchronization": "held fixture"},
            "native_hdr": {"shape": [4, 4, 4]},
            "fixture": {"eye_m": [0.0, 0.0, 0.0]},
            "camera_rotation": np.eye(3).tolist(),
            "camera_to_sun_m": [0.0, 0.0, -3.5],
            "horizontal_aperture": 1.0,
            "vertical_aperture": 1.0,
            "focal_length": 1.0,
            "renderer": "PathTracing",
            "physical_epoch_tdb_s": 42.0,
        }

    def test_scientific_capture_checks_files_optics_epoch_and_native_camera(self):
        row = self.scientific_fixture()
        depth, identity = self.scope["surface_scientific_capture"](row)
        self.assertEqual(depth.shape, (4, 4))
        self.assertEqual(identity["physical_epoch_tdb_s"], 42.0)
        for key, value, message in (
            ("focal_length", 2.0, "optics"),
            ("physical_epoch_tdb_s", 43.0, "physical center"),
            ("camera_rotation", (-np.eye(3)).tolist(), "camera or resolution"),
        ):
            changed = copy.deepcopy(row)
            changed[key] = value
            with self.assertRaisesRegex(ValueError, message):
                self.scope["surface_scientific_capture"](changed)
        (self.root / "state.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.scope["surface_scientific_capture"](row)

    def test_registered_projection_preserves_longitude_wrap_and_poles(self):
        source = np.arange(32, dtype=float).reshape(4, 8)
        longitude = np.array([0.0, 2 * np.pi, -2 * np.pi])
        latitude = np.zeros(3)
        result = self.scope["projected_contrast"](source, longitude, latitude)
        np.testing.assert_array_equal(result, np.full(3, result[0]))
        north = self.scope["projected_contrast"](source, np.array([np.pi / 8]), np.array([np.pi / 2]))
        south = self.scope["projected_contrast"](source, np.array([np.pi / 8]), np.array([-np.pi / 2]))
        self.assertEqual(north[0], source[0, 0])
        self.assertEqual(south[0], source[-1, 0])


if __name__ == "__main__":
    unittest.main()
