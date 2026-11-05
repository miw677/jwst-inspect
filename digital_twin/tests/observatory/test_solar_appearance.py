"""Check solar source normalization, finite irradiance and reversible light ownership."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdShade

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.common import atomic_json, knob, sha256
from observatory.solar import (
    SolarAppearanceMode,
    author,
    configure_solar_light_visibility,
    contrast_statistics,
    load_appearance,
    matched_appearance_gate,
    reference_irradiance,
    surface_luminance,
)


class SolarSurfaceDepthTests(unittest.TestCase):
    def fixture(self, occulted=False):
        size = 128
        x, y = np.meshgrid((np.arange(size) + 0.5) / size - 0.5, 0.5 - (np.arange(size) + 0.5) / size)
        rays = np.stack([x, y, -np.ones_like(x)], axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        center = np.array([0.0, 0.0, -3.5])
        projection = rays @ center
        disc = projection**2 - (center @ center - 1.0)
        depth = np.where(disc > 0, projection - np.sqrt(np.maximum(0, disc)), np.inf)
        row = {
            "camera_to_sun_m": center.tolist(),
            "horizontal_aperture": 1.0,
            "vertical_aperture": 1.0,
            "focal_length": 1.0,
            "camera_rotation": np.eye(3).tolist(),
            "fixture": {"eye_m": [0.0, 0.0, 0.0], "occulted": occulted},
        }
        if occulted:
            patch = {"center_m": [0.0, 0.0, -1.75], "normal": [0.0, 0.0, 1.0], "half_width_m": 0.25}
            row["fixture"]["foreground_plane"] = patch
            plane = -1.75 / rays[:, :, 2]
            points = rays * plane[:, :, None]
            inside = np.maximum(abs(points[:, :, 0]), abs(points[:, :, 1])) < 0.25
            depth = np.where(inside, plane, depth)
        return depth.astype(np.float32), row, {"inner_radius_m": 1.0, "outer_radius_m": 1.0, "source_radius_m": 1.0}

    def test_full_disc_near_side_and_foreground_depth(self):
        from observatory.solar import solar_surface_depth_metrics

        for occulted in (False, True):
            depth, row, envelope = self.fixture(occulted)
            result = solar_surface_depth_metrics(depth, row, envelope)
            self.assertTrue(result["passed"])
            self.assertGreater(result["body_pixels"], 0)
            self.assertEqual(result["plane_pixels"] > 0, occulted)
            bad = depth.copy()
            bad[np.isfinite(bad)] *= 1000.0
            self.assertFalse(solar_surface_depth_metrics(bad, row, envelope)["passed"])
            bad = depth.copy()
            size = len(depth)
            bad[size // 2, size // 2] = np.inf
            self.assertFalse(solar_surface_depth_metrics(bad, row, envelope)["passed"])

    def test_background_leak_and_false_foreground_are_rejected(self):
        from observatory.solar import solar_surface_depth_metrics

        depth, row, envelope = self.fixture()
        depth[0, 0] = 1.0
        self.assertFalse(solar_surface_depth_metrics(depth, row, envelope)["passed"])
        clean, plain, envelope = self.fixture()
        _, occluded, _ = self.fixture(True)
        result = solar_surface_depth_metrics(clean, occluded, envelope)
        self.assertFalse(result["passed"])
        self.assertGreater(result["invalid_plane_pixels"], 0)
        plain["fixture"]["occulted"] = True
        with self.assertRaisesRegex(ValueError, "foreground fixture"):
            solar_surface_depth_metrics(clean, plain, envelope)

    def test_complete_disc_must_fit_unchanged_optics(self):
        from observatory.solar import solar_surface_depth_metrics, surface_probe_distance

        distance = surface_probe_distance(1.0, [1.0, 0.5], 1.0)
        self.assertGreater(distance, 1 / np.sin(np.arctan(0.25)))
        depth, row, envelope = self.fixture()
        row["horizontal_aperture"] = 0.4
        with self.assertRaisesRegex(ValueError, "beyond the viewport"):
            solar_surface_depth_metrics(depth, row, envelope)
        for optics in ([0.0, 1.0], [np.nan, 1.0]):
            with self.assertRaises(ValueError):
                surface_probe_distance(1.0, optics, 1.0)

    def test_direction_rank_and_source_envelope_preserve_geometry(self):
        from observatory.solar import surface_mesh_envelope, surface_probe_directions

        np.testing.assert_array_equal(surface_probe_directions(np.eye(3) * 2.0), np.eye(3))
        for value in ([[1, 0, 0]] * 3, [[1, 0, 0], [0, 1, 0], [-1, 0, 0]], [[0, 0, 0], [0, 1, 0], [0, 0, 1]]):
            with self.assertRaises(ValueError):
                surface_probe_directions(value)
        points = np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1]], dtype=float) / np.sqrt(3)
        before = points.copy()
        result = surface_mesh_envelope(points, [4], [0, 1, 2, 3], 1.0)
        self.assertAlmostEqual(result["inner_radius_m"], 1 / np.sqrt(3))
        np.testing.assert_array_equal(points, before)


class SolarOpticsTests(unittest.TestCase):
    def test_exact_spherical_area_normalization_and_missing_provenance(self):
        source = np.array([[np.nan, 2.0], [3.0, 4.0]])
        result = contrast_statistics(source, row_chunk=1)
        self.assertEqual(result["sphere_area_mean"], 2.5)
        self.assertEqual(result["covered_pixels"], 3)
        self.assertEqual(result["covered_area_fraction"], 0.75)
        self.assertTrue(np.isnan(source[0, 0]))

    def test_latitude_area_weighting_is_not_image_mean(self):
        source = np.ones((4, 8))
        source[[0, -1]] = 3.0
        expected = 1 + 2 * (1 - np.sqrt(0.5))
        self.assertAlmostEqual(contrast_statistics(source)["sphere_area_mean"], expected)
        self.assertNotAlmostEqual(expected, source.mean())

    def test_invalid_source_and_normalization_fail(self):
        for source in (np.zeros((2, 2)), np.full((2, 2), np.inf), np.full((2, 2), -1.0)):
            with self.assertRaises(ValueError):
                contrast_statistics(source)
        with self.assertRaises(ValueError):
            contrast_statistics(np.ones((2, 2)), 0)
        for scale in (0.0, -1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                author(
                    Usd.Stage.CreateInMemory(),
                    "/Solar",
                    STUDY / "assets/materials/observatory/SolarPhotosphere.mdl",
                    1.0,
                    10.0,
                    1.0,
                    [1, 1, 1],
                    0.6,
                    [0.2, 0.7, 0.1],
                    contrast_normalization=scale,
                )

    def test_finite_uniform_irradiance_matches_analytic_luminosity(self):
        count = knob("OBS_SOLAR_UNIT_QUADRATURE_ROWS", 512)
        source = np.ones((count, count * 2))
        for u in (0.0, 0.6, 1.0):
            model = {
                "radius_m": 1.0,
                "disk_center_luminance_cd_m2": surface_luminance(10.0, 100.0, 1.0, u),
                "limb_coefficient": u,
                "contrast_normalization": 1.0,
            }
            for distance in (4.0, 100.0):
                expected = 10 * (100 / distance) ** 2
                actual = reference_irradiance(model, [0.0, 0.0, distance], source)
                np.testing.assert_allclose(actual, expected, rtol=knob("OBS_SOLAR_UNIT_QUADRATURE_RTOL", 3e-5))

    def test_spatial_contrast_preserves_total_power_but_direction_changes(self):
        count = knob("OBS_SOLAR_UNIT_QUADRATURE_ROWS", 512)
        latitude = np.pi / 2 - (np.arange(count) + 0.5) * np.pi / count
        source = np.broadcast_to((1 + 0.5 * np.sin(latitude))[:, None], (count, count * 2))
        norm = contrast_statistics(source)["sphere_area_mean"]
        self.assertAlmostEqual(norm, 1.0)
        model = {
            "radius_m": 1.0,
            "disk_center_luminance_cd_m2": surface_luminance(10.0, 100.0, 1.0, 0.0),
            "limb_coefficient": 0.0,
            "contrast_normalization": norm,
        }
        near = reference_irradiance(model, [0, 0, 100.0], source)
        far = reference_irradiance(model, [0, 0, -100.0], source)
        self.assertGreater(near, 10.0)
        self.assertLess(far, 10.0)
        np.testing.assert_allclose((near + far) / 2, 10.0, rtol=knob("OBS_SOLAR_UNIT_QUADRATURE_RTOL", 3e-5))


class SolarVisibilityTests(unittest.TestCase):
    def test_invisible_emitter_preserves_authored_photometry_geometry_and_shadow_fields(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1000.0)
        light = UsdLux.SphereLight.Define(stage, "/World/Bodies/Sun/SolarRadiance")
        light.CreateRadiusAttr(695700.0)
        light.CreateTreatAsPointAttr(False)
        light.CreateColorAttr(Gf.Vec3f(1.08, 0.98, 0.95))
        light.GetPrim().CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(134646.0)
        UsdLux.LightAPI(light).GetShadowLinkCollectionAPI().CreateExcludesRel().SetTargets([Sdf.Path("/World/Bodies/Sun")])
        surface = UsdGeom.Mesh.Define(stage, "/World/Bodies/Sun/Surface")
        surface.CreatePointsAttr([Gf.Vec3f(695700, 0, 0)])
        original = stage.GetRootLayer().ExportToString()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            state = configure_solar_light_visibility(stage)
        self.assertFalse(light.GetPrim().GetAttribute("visibleInPrimaryRay").Get())
        self.assertFalse(state["visible_in_primary_ray"])
        self.assertFalse(state["native_appearance_validated"])
        self.assertEqual(state["radius_m"], 695700000.0)
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)
        fields = stage.GetSessionLayer().GetPrimAtPath(str(light.GetPath())).properties
        self.assertEqual([field.name for field in fields], ["visibleInPrimaryRay"])
        self.assertEqual(UsdGeom.Imageable(surface).ComputeVisibility(), "inherited")
        stage.GetSessionLayer().Clear()
        self.assertFalse(light.GetPrim().GetAttribute("visibleInPrimaryRay").HasAuthoredValue())

    def test_visibility_refuses_inactive_point_or_invalid_source_without_writes(self):
        for kind in ("missing", "wrong_type", "point", "zero", "hidden"):
            with self.subTest(kind=kind):
                stage = Usd.Stage.CreateInMemory()
                if kind == "wrong_type":
                    UsdLux.DistantLight.Define(stage, "/World/Bodies/Sun/SolarRadiance")
                elif kind != "missing":
                    light = UsdLux.SphereLight.Define(stage, "/World/Bodies/Sun/SolarRadiance")
                    light.CreateRadiusAttr(0.0 if kind == "zero" else 1.0)
                    light.CreateTreatAsPointAttr(kind == "point")
                    if kind == "hidden":
                        UsdGeom.Imageable(light).MakeInvisible()
                original = stage.GetRootLayer().ExportToString()
                with self.assertRaises(ValueError):
                    configure_solar_light_visibility(stage)
                self.assertEqual(stage.GetRootLayer().ExportToString(), original)


class SolarLayerOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.stage = Usd.Stage.CreateNew(str(root / "base.usda"))
        UsdGeom.SetStageMetersPerUnit(self.stage, 1000.0)
        parent = UsdGeom.Xform.Define(self.stage, "/World/Bodies/Sun")
        self.rotation = parent.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        self.rotation.Set(Gf.Quatd(1.0))
        surface = UsdGeom.Mesh.Define(self.stage, "/World/Bodies/Sun/Surface")
        surface.CreatePointsAttr([Gf.Vec3f(1, 0, 0)])
        light = UsdLux.SphereLight.Define(self.stage, "/World/Bodies/Sun/SolarRadiance")
        light.CreateRadiusAttr(10.0)
        original = UsdShade.Material.Define(self.stage, "/World/Looks/Original")
        UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(original)
        self.stage.GetRootLayer().Save()
        candidate = Usd.Stage.CreateNew(str(root / "candidate.usda"))
        material, model = author(
            candidate,
            "/World/Looks/SolarObservedCandidate",
            STUDY / "assets/materials/observatory/SolarPhotosphere.mdl",
            10.0,
            100.0,
            1.0,
            [1, 1, 1],
            0.6,
            [0.2, 0.7, 0.1],
            contrast_normalization=1.1,
        )
        candidate.OverridePrim(str(surface.GetPath())).CreateRelationship("material:binding").SetTargets([material.GetPath()])
        candidate.OverridePrim(str(surface.GetPath())).CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("inherited")
        candidate.OverridePrim(str(light.GetPath())).CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("invisible")
        candidate.GetRootLayer().Save()
        self.info = {
            "base_stage": str(root / "base.usda"),
            "layer": str(root / "candidate.usda"),
            "material_path": str(material.GetPath()),
            "identity": "test-fixture",
            "mode": "HMI reference fixture",
            "source_observation_start_utc": "source-date",
            "source_observation_end_utc": "source-date",
            "gates": {},
        }
        self.mode = SolarAppearanceMode(self.stage, self.info)

    def test_candidate_owns_emission_and_restores_without_losing_rotation(self):
        root_text = self.stage.GetRootLayer().ExportToString()
        active = self.mode.activate()
        self.assertTrue(active["active"])
        self.assertFalse(active["production_eligible"])
        self.assertEqual(UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")).ComputeVisibility(), "invisible")
        self.rotation.Set(Gf.Quatd(0.5, 0.5, 0.5, 0.5))
        updated = self.rotation.Get()
        self.mode.restore()
        self.assertEqual(self.rotation.Get(), updated)
        self.assertEqual(UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")).ComputeVisibility(), "inherited")
        bound = UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath("/World/Bodies/Sun/Surface")).ComputeBoundMaterial()[0]
        self.assertEqual(str(bound.GetPath()), "/World/Looks/Original")
        self.assertNotEqual(root_text, self.stage.GetRootLayer().ExportToString())

    def test_stronger_light_opinion_rejects_and_removes_only_owned_layer(self):
        other = Sdf.Layer.CreateAnonymous("unrelated")
        self.stage.GetSessionLayer().subLayerPaths.append(other.identifier)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance").GetAttribute("visibility").Set("inherited")
        with self.assertRaisesRegex(RuntimeError, "single-emitter"):
            self.mode.activate()
        self.assertEqual(list(self.stage.GetSessionLayer().subLayerPaths), [other.identifier])
        self.assertFalse(self.mode.active)

    def test_restore_preserves_unrelated_session_authoring(self):
        self.mode.activate()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.stage.DefinePrim("/Unrelated")
        other = Sdf.Layer.CreateAnonymous("other")
        self.stage.GetSessionLayer().subLayerPaths.append(other.identifier)
        self.mode.restore()
        self.mode.restore()
        self.assertTrue(self.stage.GetPrimAtPath("/Unrelated"))
        self.assertEqual(list(self.stage.GetSessionLayer().subLayerPaths), [other.identifier])

    def test_candidate_restores_hidden_surface_and_primary_visibility_exactly(self):
        self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance").CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
        surface = self.stage.GetPrimAtPath("/World/Bodies/Sun/Surface")
        UsdGeom.Imageable(surface).MakeInvisible()
        original = self.stage.GetRootLayer().ExportToString()
        self.mode.activate()
        self.assertEqual(UsdGeom.Imageable(surface).ComputeVisibility(), "inherited")
        self.mode.restore()
        self.assertEqual(UsdGeom.Imageable(surface).ComputeVisibility(), "invisible")
        self.assertTrue(self.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance").GetAttribute("visibleInPrimaryRay").Get())
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), original)

    def test_stronger_hidden_surface_rejects_candidate_without_losing_opinion(self):
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Bodies/Sun/Surface")).MakeInvisible()
        original = self.stage.GetSessionLayer().ExportToString()
        with self.assertRaisesRegex(RuntimeError, "single-emitter"):
            self.mode.activate()
        self.assertFalse(self.mode.active)
        self.assertEqual(self.stage.GetSessionLayer().ExportToString(), original)


class SolarGateTests(unittest.TestCase):
    def test_failed_or_mismatched_native_evidence_cannot_qualify_candidate(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            surface = root / "surface"
            surface.mkdir()
            capture = surface / "image.exr"
            capture.write_bytes(b"unit-test capture identity only")
            candidate = {
                "identity": "candidate-a",
                "manifest_sha256": "candidate-sha",
                "files": [{"path": "source.mdl", "sha256": "mdl-sha"}],
                "model": {
                    "disk_center_luminance_cd_m2": 100.0,
                    "radius_m": 1.0,
                    "reference_distance_m": 10.0,
                    "reference_illuminance_lux": 1.0,
                    "limb_coefficient": 0.6,
                    "contrast_normalization": 1.0,
                    "continuum_contrast_map": "source.exr",
                },
            }
            model = {**candidate["model"], "appearance_identity": "candidate-b", "appearance_manifest_sha256": "candidate-sha"}
            atomic_json(
                surface / "manifest.json",
                {
                    "status": "captures complete",
                    "mdl_sha256": "mdl-sha",
                    "captures": [{"path": str(capture), "sha256": sha256(capture), "model": model, "diagnostic_radiance_scale": 1.0}],
                },
            )
            analysis = {"status": "failed", "manifest_sha256": sha256(surface / "manifest.json"), "cases": [{"passed": False}]}
            atomic_json(surface / "texture_analysis.json", analysis)
            with patch("observatory.solar.load_appearance", return_value=candidate):
                with self.assertRaisesRegex(ValueError, "calibration gate failed"):
                    matched_appearance_gate(root / "candidate.json", surface, [])
                analysis.update(status="passed", cases=[{"passed": True}])
                atomic_json(surface / "texture_analysis.json", analysis)
                with self.assertRaisesRegex(ValueError, "different candidate identities"):
                    matched_appearance_gate(root / "candidate.json", surface, [])


class RetainedSolarCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("OBS_SOLAR_CANDIDATE_MANIFEST")
        if not value:
            raise unittest.SkipTest("Set OBS_SOLAR_CANDIDATE_MANIFEST for retained-source integration")
        cls.candidate = load_appearance(value)

    def test_real_source_stage_single_owner_and_restore(self):
        candidate = self.candidate
        stage = Usd.Stage.Open(candidate["base_stage"])
        original = stage.GetRootLayer().ExportToString()
        mode = SolarAppearanceMode(stage, candidate)
        mode.activate()
        shader = UsdShade.Shader(stage.GetPrimAtPath(candidate["material_path"] + "/Shader"))
        self.assertAlmostEqual(shader.GetInput("contrast_normalization").Get(), candidate["model"]["contrast_normalization"], places=6)
        self.assertEqual(shader.GetInput("continuum_contrast_map").Get().path, candidate["model"]["continuum_contrast_map"])
        mode.restore()
        self.assertEqual(stage.GetRootLayer().ExportToString(), original)

    def test_real_source_camera_probe_preserves_geometry_illumination_and_restores(self):
        from test_solar_diagnostic import scope

        from observatory.solar import SolarCameraAppearanceProbe

        candidate = self.candidate
        stage = Usd.Stage.Open(candidate["base_stage"])
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            configure_solar_light_visibility(stage)
        before = [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())]
        opinions = scope["SolarOpinions"](stage)
        probe = SolarCameraAppearanceProbe(stage, candidate, opinions, "/CpuSolarProbe/Photosphere")
        result = probe.author()
        self.assertFalse(result["enabled"])
        probe.set_enabled(True)
        self.assertGreater(probe.verify()["checked_receivers"], 0)
        opinions.restore()
        self.assertEqual(before, [layer.ExportToString() for layer in (stage.GetRootLayer(), stage.GetSessionLayer())])

    def test_full_source_resolution_and_dates_are_retained(self):
        candidate = self.candidate
        source = json.loads(Path(candidate["source_surface_manifest"]).read_text())
        self.assertEqual(candidate["surface_statistics"]["shape"], source["shape"])
        self.assertEqual(candidate["surface_statistics"]["covered_pixels"], source["covered_pixels"])
        self.assertLess(candidate["source_observation_start_utc"], candidate["source_observation_end_utc"])
        self.assertFalse(candidate["production_eligible"])


class SolarCameraProbeTests(unittest.TestCase):
    def setUp(self):
        from test_solar_diagnostic import scope

        from observatory.solar import SolarCameraAppearanceProbe

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.stage = Usd.Stage.CreateNew(str(root / "source.usda"))
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        surface = UsdGeom.Mesh.Define(self.stage, "/World/Bodies/Sun/Surface")
        surface.CreatePointsAttr([Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0), Gf.Vec3f(0.0, 0.0, 1.0)])
        surface.CreateFaceVertexCountsAttr([3])
        surface.CreateFaceVertexIndicesAttr([0, 1, 2])
        surface.CreateNormalsAttr([Gf.Vec3f(1.0, 0.0, 0.0)] * 3)
        surface.SetNormalsInterpolation("vertex")
        surface.CreateVisibilityAttr("invisible")
        self.surface = surface.GetPrim()
        self.light = UsdLux.SphereLight.Define(self.stage, "/World/Bodies/Sun/SolarRadiance")
        self.light.CreateRadiusAttr(1.0)
        self.light.CreateTreatAsPointAttr(False)
        self.light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        for key, value in (("photometric:illuminance", 10.0), ("photometric:illuminance:distance", 100.0)):
            self.light.GetPrim().CreateAttribute(key, Sdf.ValueTypeNames.Double).Set(value)
        UsdGeom.Mesh.Define(self.stage, "/Receiver")
        mdl = STUDY / "assets/materials/observatory/SolarPhotosphere.mdl"
        contrast = root / "contrast.exr"
        contrast.write_bytes(b"CPU fixture asset identity only")
        self.info = {
            "base_stage": str(root / "source.usda"),
            "meters_per_unit": 1.0,
            "identity": "CPU fixture",
            "manifest_sha256": "fixture manifest",
            "mode": "CPU fixture, no native claim",
            "files": [{"path": str(mdl), "sha256": sha256(mdl)}],
            "luminance_weights": [0.2, 0.7, 0.1],
            "model": {
                "radius_m": 1.0,
                "reference_illuminance_lux": 10.0,
                "reference_distance_m": 100.0,
                "normalized_color": [1.0, 1.0, 1.0],
                "limb_coefficient": 0.6,
                "continuum_contrast_map": str(contrast),
                "contrast_normalization": 1.0,
            },
        }
        self.opinions = scope["SolarOpinions"](self.stage)
        self.probe = SolarCameraAppearanceProbe(self.stage, self.info, self.opinions, "/Probe/Photosphere")

    def text(self):
        return [layer.ExportToString() for layer in (self.stage.GetRootLayer(), self.stage.GetSessionLayer())]

    def test_receiver_exclusion_secondary_opacity_binding_and_exact_restore(self):
        for layered in (False, True):
            with self.subTest(layered=layered):
                if layered:
                    with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                        self.surface.GetAttribute("visibility").Set("invisible", 1.0)
                        self.surface.GetAttribute("visibility").SetCustomDataByKey("source", "preserve")
                        UsdShade.MaterialBindingAPI.Apply(self.surface)
                        link = Usd.CollectionAPI.Apply(self.surface, "lightLink")
                        link.CreateIncludeRootAttr(True)
                        link.CreateIncludesRel().SetTargets(["/Receiver"])
                        link.GetIncludesRel().SetCustomDataByKey("source", "preserve")
                        primvar = UsdGeom.PrimvarsAPI(self.surface).CreatePrimvar("invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool)
                        primvar.Set(False)
                        primvar.Set(False, 2.0)
                        primvar.GetAttr().SetCustomDataByKey("source", "preserve")
                from test_solar_diagnostic import scope

                from observatory.solar import SolarCameraAppearanceProbe

                opinions = scope["SolarOpinions"](self.stage)
                probe = SolarCameraAppearanceProbe(self.stage, self.info, opinions, "/Probe/Photosphere")
                before = self.text()
                probe.author()
                state = probe.set_enabled(True)
                self.assertEqual(self.stage.GetRootLayer().ExportToString(), before[0])
                self.assertFalse(state["production_eligible"])
                self.assertFalse(state["renderer_isolation_proven"])
                self.assertGreater(state["checked_receivers"], 0)
                self.assertFalse(UsdLux.LightAPI(self.surface).GetLightLinkCollectionAPI().ComputeMembershipQuery().IsPathIncluded("/Receiver"))
                self.assertTrue(self.surface.GetAttribute("primvars:invisibleToSecondaryRays").Get())
                self.assertEqual(self.surface.GetAttribute("visibility").Get(1.0), "inherited")
                json.dumps(state)
                opinions.restore()
                self.assertEqual(before, self.text())

    def test_geometry_and_finite_light_are_guarded_but_parent_rotation_is_not_owned(self):
        self.probe.author()
        before = self.probe.light_contract()
        parent = UsdGeom.Xform(self.surface.GetParent())
        rotation = parent.AddOrientOp()
        rotation.Set(Gf.Quatf(0.5, 0.5, 0.5, 0.5))
        self.probe.verify()
        self.assertEqual(before, self.probe.light_contract())
        self.light.CreateRadiusAttr(1.1)
        with self.assertRaisesRegex(RuntimeError, "illumination"):
            self.probe.verify()
        self.light.CreateRadiusAttr(1.0)
        UsdGeom.Mesh(self.surface).GetPointsAttr().Set([Gf.Vec3f(2.0, 0.0, 0.0)])
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            self.probe.verify()
        self.opinions.restore()
        self.assertEqual(rotation.Get(), Gf.Quatf(0.5, 0.5, 0.5, 0.5))

    def test_authorship_failure_restores_existing_metadata_and_no_empty_overs(self):
        for failure in (RuntimeError("material compile fixture"), KeyboardInterrupt()):
            before = self.text()
            with patch("observatory.solar.author_appearance", side_effect=failure), self.assertRaises(type(failure)):
                self.probe.author()
            self.opinions.restore()
            self.assertEqual(before, self.text())

    def test_live_stage_receives_one_complete_light_registration_notice(self):
        observations = []

        def changed(notice, stage):
            link = UsdLux.LightAPI(self.surface).GetLightLinkCollectionAPI()
            observations.append(
                {
                    "mesh_light": self.surface.HasAPI(UsdLux.MeshLightAPI),
                    "include_root": link.GetIncludeRootAttr().Get(),
                    "includes_authored": link.GetIncludesRel().IsAuthored(),
                    "includes": list(link.GetIncludesRel().GetTargets()),
                    "excludes_authored": link.GetExcludesRel().IsAuthored(),
                    "excludes": list(link.GetExcludesRel().GetTargets()),
                    "secondary": self.surface.GetAttribute("primvars:invisibleToSecondaryRays").Get(),
                    "visibility": UsdGeom.Imageable(self.surface).ComputeVisibility(),
                    "material": str(UsdShade.MaterialBindingAPI(self.surface).ComputeBoundMaterial()[0].GetPath()),
                }
            )

        before = self.text()
        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.stage)
        try:
            self.probe.author()
        finally:
            listener.Revoke()
        self.assertEqual(
            observations,
            [
                {
                    "mesh_light": True,
                    "include_root": False,
                    "includes_authored": True,
                    "includes": [],
                    "excludes_authored": True,
                    "excludes": [],
                    "secondary": True,
                    "visibility": "invisible",
                    "material": "/Probe/Photosphere",
                }
            ],
        )
        observations.clear()
        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.stage)
        try:
            self.opinions.restore()
        finally:
            listener.Revoke()
        self.assertEqual(len(observations), 1)
        self.assertFalse(observations[0]["mesh_light"])
        self.assertFalse(observations[0]["includes_authored"])
        self.assertFalse(observations[0]["excludes_authored"])
        self.assertIsNone(observations[0]["secondary"])
        self.assertEqual(observations[0]["visibility"], "invisible")
        self.assertEqual(before, self.text())

    def test_atomic_publication_failure_restores_partial_copied_specs(self):
        original = Sdf.CopySpec
        before = self.text()
        layer = self.stage.GetSessionLayer()

        def failing(source, source_path, target, target_path, *args):
            if target == layer and str(target_path).endswith(".primvars:invisibleToSecondaryRays"):
                raise RuntimeError("injected publication failure")
            return original(source, source_path, target, target_path, *args)

        with patch.object(Sdf, "CopySpec", side_effect=failing), self.assertRaisesRegex(RuntimeError, "publication failure"):
            self.probe.author()
        self.assertFalse(self.probe.authored)
        self.opinions.restore()
        self.assertEqual(before, self.text())

    def test_nonempty_receiver_link_and_secondary_changes_fail_visibly(self):
        self.probe.author()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            UsdLux.LightAPI(self.surface).GetLightLinkCollectionAPI().CreateIncludesRel().SetTargets(["/Receiver"])
        with self.assertRaisesRegex(RuntimeError, "receiver collection"):
            self.probe.verify()
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            UsdLux.LightAPI(self.surface).GetLightLinkCollectionAPI().CreateIncludesRel().SetTargets([])
            self.surface.GetAttribute("primvars:invisibleToSecondaryRays").Set(False)
        with self.assertRaisesRegex(RuntimeError, "secondary"):
            self.probe.verify()
        self.opinions.restore()

    def test_source_ownership_mismatch_fails_before_authoring(self):
        from observatory.solar import SolarCameraAppearanceProbe

        for change in ("radius", "primary", "units", "path"):
            info = {**self.info, "model": dict(self.info["model"])}
            if change == "radius":
                info["model"]["radius_m"] = 2.0
            if change == "units":
                info["meters_per_unit"] = 1000.0
            if change == "path":
                info["base_stage"] = "/another/scene.usda"
            if change == "primary":
                self.light.GetPrim().GetAttribute("visibleInPrimaryRay").Set(True)
            before = self.text()
            with self.assertRaises(ValueError):
                SolarCameraAppearanceProbe(self.stage, info, self.opinions, "/Probe/Photosphere")
            self.assertEqual(before, self.text())

    def test_indirect_fixture_has_illuminated_bounce_facing_receiver_and_blocked_direct_ray(self):
        from observatory.solar import camera_probe_fixture

        fixture = camera_probe_fixture("indirect", [0, 0, 0], 100.0, 0.01)
        receiver, blocker, bounce = fixture["patches"]
        a = np.array(receiver["center_m"])
        b = np.array(bounce["center_m"])
        normal = np.array(bounce["normal"])
        self.assertGreater(np.dot(normal, -b), 0.0)
        self.assertGreater(np.dot(normal, a - b), 0.0)
        direct = a + (np.array(blocker["center_m"])[1] - a[1]) * np.array([0, 1, 0])
        self.assertLess(abs(direct[0] - blocker["center_m"][0]), blocker["half_width_m"])
        line = a + (b - a) * (blocker["center_m"][1] - a[1]) / (b[1] - a[1])
        self.assertGreater(abs(line[0] - blocker["center_m"][0]), blocker["half_width_m"])
        json.dumps(fixture)

    def test_pair_metrics_detect_energy_added_and_invalid_signal(self):
        from observatory.solar import camera_probe_pair_metrics

        a = np.ones((32, 32))
        self.assertTrue(camera_probe_pair_metrics(a, a, 1.0)["passed"])
        self.assertFalse(camera_probe_pair_metrics(a, a * 1.2, 1.0)["passed"])
        for b, scale in ((a, 0.0), (a, np.nan), (a * np.nan, 1.0), (a[0], 1.0)):
            with self.assertRaises(ValueError):
                camera_probe_pair_metrics(a, b, scale)


class SolarCameraProbeAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = {
            "schema": "observatory-solar-camera-probe-v1",
            "status": "captures complete",
            "restored_at": "CPU fixture only",
            "physical_snapshot_preserved": True,
            "sources": [],
            "candidate": {"identity": "fixture", "sha256": "fixture-sha"},
            "model": {"radius_m": 1.0, "reference_illuminance_lux": 10.0, "reference_distance_m": 100.0},
            "renderers": ["PathTracing"],
            "distances_m": [100.0],
            "reflectance": 0.5,
            "captures": [],
        }
        for kind, signal in (("diffuse", 10 * 0.5 / np.pi), ("specular", 10.0), ("indirect", 0.1), ("occluded", 0.0), ("photosphere", 100.0)):
            for occulted in (False, True) if kind == "photosphere" else (False,):
                for enabled in (False, True):
                    value = (0.0 if occulted or not enabled else signal) if kind == "photosphere" else signal
                    data = np.full((32, 32, 4), value, dtype=np.float32)
                    stem = self.root / str(len(self.manifest["captures"]))
                    raw = stem.with_suffix(".raw")
                    npy = stem.with_suffix(".npy")
                    exr = stem.with_suffix(".exr")
                    raw.write_bytes(data.tobytes())
                    np.save(npy, data)
                    exr.write_bytes(b"CPU fixture writer identity only")
                    native = {
                        "npy": {"path": str(npy), "sha256": sha256(npy)},
                        "raw": {"path": str(raw), "sha256": sha256(raw)},
                        "buffer_size": len(data.tobytes()),
                        "shape": list(data.shape),
                        "dtype": data.dtype.str,
                        "pair": {"file_matches_native_after_dtype_conversion": True},
                    }
                    self.manifest["captures"].append(
                        {
                            "renderer": "PathTracing",
                            "fixture": {"kind": kind, "occulted": occulted},
                            "distance_m": 3.5 if kind == "photosphere" else 100.0,
                            "enabled": enabled,
                            "path": str(exr),
                            "sha256": sha256(exr),
                            "native_hdr": native,
                            "model": {"appearance_identity": "fixture", "appearance_manifest_sha256": "fixture-sha"},
                            "probe": {"renderer_isolation_proven": False},
                            "renderer_settings": {},
                            "linear_exposure_scale": 1.0,
                            "camera_to_sun_m": [0.0, 0.0, -3.5],
                            "camera_rotation": np.eye(3).tolist(),
                            "luminance_weights": [0.2, 0.7, 0.1],
                            "horizontal_aperture": 20.0,
                            "vertical_aperture": 20.0,
                            "focal_length": 50.0,
                        }
                    )
        self.save()

    def save(self):
        atomic_json(self.root / "manifest.json", self.manifest)

    def test_subset_has_no_production_or_full_energy_acceptance(self):
        from observatory.solar import analyze_camera_probe

        result = analyze_camera_probe(self.root)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["energy_and_occultation_status"], "incomplete")
        self.assertTrue(result["capability_subset_passed"])
        self.assertFalse(result["production_eligible"])
        self.assertFalse(result["complete_distance_context"])

    def test_missing_state_source_change_and_raw_mismatch_fail(self):
        from observatory.solar import analyze_camera_probe

        row = self.manifest["captures"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "matched pairs"):
            analyze_camera_probe(self.root)
        self.manifest["captures"].append(row)
        source = self.root / "source.py"
        source.write_text("fixture")
        self.manifest["sources"] = [{"path": str(source), "sha256": "wrong"}]
        self.save()
        with self.assertRaisesRegex(ValueError, "source changed"):
            analyze_camera_probe(self.root)
        self.manifest["sources"] = []
        self.save()
        raw = Path(row["native_hdr"]["raw"]["path"])
        raw.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "callback byte"):
            analyze_camera_probe(self.root)

    def test_changed_controls_and_failed_restoration_cannot_pass(self):
        from observatory.solar import analyze_camera_probe

        self.manifest["captures"][1]["renderer_settings"] = {"changed": True}
        self.save()
        with self.assertRaisesRegex(ValueError, "controls differ"):
            analyze_camera_probe(self.root)
        self.manifest["status"] = "restoration failed"
        self.save()
        with self.assertRaisesRegex(ValueError, "restoration"):
            analyze_camera_probe(self.root)

    def test_wrong_absolute_diffuse_calibration_cannot_hide_behind_equal_pairs(self):
        from observatory.solar import analyze_camera_probe

        self.manifest["model"]["reference_illuminance_lux"] = 20.0
        self.save()
        result = analyze_camera_probe(self.root)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(next(row for row in result["cases"] if row["kind"] == "diffuse")["baseline_irradiance"]["passed"])


if __name__ == "__main__":
    unittest.main()
