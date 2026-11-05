"""Skeleton contract, mesh validity, material binding and label coverage of a built inspector_microsat_v2 candidate."""

import json
import os
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdUtils

from observatory import inspector_geometry as ig
from observatory import veritas_asset
from observatory.common import sha256
from programs.semantics import read_label


class InspectorGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("INSPECTOR_ASSET_MANIFEST")
        if not configured:
            raise unittest.SkipTest("INSPECTOR_ASSET_MANIFEST must select a built inspector_microsat_v2 candidate")
        cls.manifest = Path(configured).resolve()
        cls.directory = cls.manifest.parent
        cls.record = json.loads(cls.manifest.read_text())
        cls.design = json.loads((cls.directory / "design.json").read_text())
        cls.materials = json.loads((cls.directory / "materials.json").read_text())
        cls.stage = Usd.Stage.Open(str(cls.directory / cls.record["stage"]))
        cls.baseline = Usd.Stage.Open(str(cls.directory / "baseline" / "veritas_h.usdc"))
        cls.root = cls.record["vehicle_path"]
        cls.tolerance = float(cls.design["skeleton"]["bounds_tolerance_m"])

    def _bounds(self, stage, path):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array(box.GetMin()), np.array(box.GetMax())

    def test_retained_bytes_match_manifest(self):
        self.assertEqual(sha256(self.directory / self.record["stage"]), self.record["stage_sha256"])
        self.assertEqual(sha256(self.directory / self.record["engineering"]), self.record["engineering_sha256"])
        for row in self.record["textures"]:
            self.assertEqual(sha256(self.directory / row["path"]), row["sha256"], row["path"])

    def test_skeleton_bounds_and_root_bounds_preserved(self):
        skeleton = ig.record_skeleton(self.baseline, self.root, tuple(self.design["skeleton"]["exact_bounds_suffixes"]))
        # three structures, 24 bells and throats, 9 lenses and baffles; the four source axial ports are relocated, not preserved
        self.assertGreaterEqual(len(skeleton.bounds), 69)
        self.assertFalse(skeleton.matching("/AxialPort"))
        for rel, (lo, hi) in skeleton.bounds.items():
            nlo, nhi = self._bounds(self.stage, f"{self.root}/{rel}")
            self.assertLessEqual(max(np.abs(nlo - lo).max(), np.abs(nhi - hi).max()), self.tolerance, rel)
        rlo, rhi = self._bounds(self.stage, self.root)
        # the declared envelope grows only by the rear arrays and the lamp keep volumes; the rest pose fills it across X and Y and stays inside it at the arm ends
        grow_lo, grow_hi = ig.envelope_growth(self.design, skeleton)
        declared = np.array([skeleton.root_bounds[0] - grow_lo, skeleton.root_bounds[1] + grow_hi])
        self.assertLessEqual(max(np.abs(rlo[:2] - declared[0][:2]).max(), np.abs(rhi[:2] - declared[1][:2]).max()), self.tolerance)
        self.assertTrue(np.all(rlo >= declared[0] - self.tolerance) and np.all(rhi <= declared[1] + self.tolerance))
        self.assertGreater(grow_lo[1], 0.0)
        self.assertGreater(grow_hi[2], 0.0)
        self.assertEqual(grow_lo[0], 0.0)
        engineering = json.loads((self.directory / self.record["engineering"]).read_text())
        np.testing.assert_allclose(engineering["body_bounds_m"], declared, rtol=0.0, atol=self.tolerance)

    def test_pivot_and_group_transforms_preserved(self):
        before, after = UsdGeom.XformCache(), UsdGeom.XformCache()
        for rel in self.design["skeleton"]["preserved_xform_prims"]:
            a = self.baseline.GetPrimAtPath(f"{self.root}/{rel}")
            b = self.stage.GetPrimAtPath(f"{self.root}/{rel}")
            self.assertTrue(a and b, rel)
            self.assertLessEqual(np.abs(np.asarray(before.GetLocalToWorldTransform(a)) - np.asarray(after.GetLocalToWorldTransform(b))).max(), self.tolerance, rel)
            self.assertEqual([op.GetOpName() for op in UsdGeom.Xformable(a).GetOrderedXformOps()], [op.GetOpName() for op in UsdGeom.Xformable(b).GetOrderedXformOps()], rel)

    def test_every_mesh_is_finite_bound_and_labelled(self):
        transforms = UsdGeom.XformCache()
        materials = 0
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.root)):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            self.assertTrue(np.isfinite(points).all(), str(prim.GetPath()))
            self.assertTrue((counts >= 3).all() and indices.max() < len(points), str(prim.GetPath()))
            self.assertEqual(len(np.asarray(mesh.GetNormalsAttr().Get())), counts.sum(), str(prim.GetPath()))
            self.assertEqual(mesh.GetNormalsInterpolation(), UsdGeom.Tokens.faceVarying, str(prim.GetPath()))
            bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            self.assertTrue(bound, f"unbound mesh {prim.GetPath()}")
            materials += 1
            world = points @ np.asarray(transforms.GetLocalToWorldTransform(prim))[:3, :3] + np.asarray(transforms.GetLocalToWorldTransform(prim))[3, :3]
            lo, hi = np.asarray(self.record["bounds_m"])
            self.assertTrue(np.all(world >= lo - self.tolerance) and np.all(world <= hi + self.tolerance), str(prim.GetPath()))
            label = ""
            cursor = prim
            while cursor and cursor.GetPath() != self.stage.GetPseudoRoot().GetPath():
                label = read_label(cursor)
                if label:
                    break
                cursor = cursor.GetParent()
            self.assertTrue(label, f"unlabelled mesh {prim.GetPath()}")
        self.assertEqual(materials, self.record["mesh_count"])

    def test_dependencies_resolve_except_native_mdl_modules(self):
        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(self.directory / self.record["stage"]))
        for item in unresolved:
            self.assertTrue(str(item).endswith(".mdl") and Path(str(item)).name.startswith(("OmniPBR", "OmniSurface")), str(item))

    def test_camera_mounts_clear_of_geometry(self):
        engineering = json.loads((self.directory / self.record["engineering"]).read_text())
        transforms = UsdGeom.XformCache()
        for mount in engineering["camera"]["mounts"]:
            pupil = np.asarray(mount["position_body_m"])
            axis = np.asarray(mount["optical_axis_body"])
            mount_prim = mount["source_prim"]
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.root)):
                if not prim.IsA(UsdGeom.Mesh) or str(prim.GetPath()).startswith(mount_prim):
                    continue
                mesh = UsdGeom.Mesh(prim)
                pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
                world = pts @ matrix[:3, :3] + matrix[3, :3]
                # no other mesh may have a point ahead of the pupil within a small cylinder around the optical axis
                rel = world - pupil
                ahead = rel @ axis
                lateral = np.linalg.norm(rel - np.outer(ahead, axis), axis=1)
                blocked = (ahead > 0) & (ahead < 0.05) & (lateral < 0.02)
                self.assertFalse(blocked.any(), f"{prim.GetPath()} blocks {mount['name']}")

    def test_engineering_v4_differs_from_baseline_only_by_declared_mass(self):
        comparison = json.loads((self.directory / "engineering_v4_comparison.json").read_text())
        self.assertEqual(comparison["unexpected"], [])
        self.assertTrue(comparison["differences"], "the added arrays and lamps must change the mass record")
        engineering = json.loads((self.directory / self.record["engineering"]).read_text())
        self.assertEqual(engineering["schema"], veritas_asset.DERIVED_SCHEMA)
        provenance = engineering["geometry_provenance"]
        self.assertEqual(provenance["derivation"], "v6")
        self.assertEqual(sorted(provenance["added_lumps"]), sorted(["rear_array_upper", "rear_array_lower", "floodlight_lefttop", "floodlight_leftbottom", "floodlight_righttop", "floodlight_rightbottom"]))
        self.assertEqual(set(provenance["articulation"]["wings"]), {"Left", "Right"})
        self.assertEqual(sorted(row["articulation"] for row in provenance["articulation"]["drives"]), ["drive"] * 2 + ["pan"] * 4 + ["tilt"] * 4)
        self.assertTrue(provenance["articulation"]["clearance"]["passed"])
        self.assertEqual(len(provenance["floodlights"]["lights"]), 4)
        self.assertEqual(len(engineering["propulsion"]["thrusters"]), 28)
        self.assertEqual(engineering["propulsion"]["rank"], 6)
        # only the four embedded axial thrusters move off their source ports; every bell keeps its source mount
        moved = sorted({d.split("]")[0] + "]" for d in comparison["differences"] if d.startswith("engineering.propulsion.thrusters[")})
        axial = [f"engineering.propulsion.thrusters[{i}]" for i, row in enumerate(engineering["propulsion"]["thrusters"]) if row["name"].endswith("/AxialPort")]
        self.assertEqual(len(axial), 4)
        self.assertEqual(moved, sorted(axial))
        self.assertTrue(provenance["plume_clearance"]["passed"])
        baseline = json.loads(Path(comparison["baseline"]).read_text())
        added = sum(row["mass_kg"] for row in engineering["dry"]["components"] if row["name"] in provenance["added_lumps"])
        self.assertAlmostEqual(engineering["dry"]["mass_kg"] - baseline["dry"]["mass_kg"], added, places=6)

    def posable_stage(self):
        """The built stage with edits confined to its session layer, so posing leaves the package layer clean for every later reader."""
        stage = Usd.Stage.Open(str(self.directory / self.record["stage"]))
        stage.SetEditTarget(stage.GetSessionLayer())
        return stage

    def drive(self, stage, path, angle_rad):
        prim = stage.GetPrimAtPath(path)
        op_name = prim.GetAttribute("inspector:driveOp").Get()
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpName() == op_name:
                op.Set(float(prim.GetAttribute("inspector:driveSign").Get()) * np.degrees(angle_rad))

    def test_wings_are_typed_drives_that_move_their_meshes_and_close_aft(self):
        stage = self.posable_stage()
        for side, aft in (("Left", 1.0), ("Right", -1.0)):
            path = f"{self.root}/{side}ArmPivot/Arm/SolarWing"
            prim = stage.GetPrimAtPath(path)
            # a typeless prim composes no transform, which is why the v4 wing drive never moved the wing
            self.assertEqual(prim.GetTypeName(), "Xform")
            self.assertEqual([op.GetOpName() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()], ["xformOp:translate:pivot", "xformOp:rotateZ:drive", "!invert!xformOp:translate:pivot"])
            lo, hi = prim.GetAttribute("inspector:driveLimitsRad").Get()
            closed = prim.GetAttribute("inspector:stowRad").Get()
            self.assertAlmostEqual(closed, aft * np.pi / 2)
            self.assertTrue(lo <= closed <= hi)
            frame = stage.GetPrimAtPath(f"{path}/Frame")
            rest = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(frame))
            self.drive(stage, path, closed)
            moved = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(frame))
            self.assertGreater(np.abs(moved - rest).max(), 0.01)
            points = np.asarray(UsdGeom.Mesh(frame).GetPointsAttr().Get(), dtype=float) @ moved[:3, :3] + moved[3, :3]
            # the closed wing lies aft of its hinge over the outboard face, never ahead of the sandwich it started in
            self.assertLess(points[:, 1].min(), 0.0)
            self.assertLessEqual(points[:, 1].max(), 0.071 + self.tolerance)

    def test_lamps_are_pan_and_tilt_gimbals_whose_beams_follow_the_body_convention(self):
        from pxr import UsdLux

        stage = self.posable_stage()
        lights = [p for p in stage.Traverse() if p.IsA(UsdLux.SphereLight)]
        self.assertEqual(len(lights), 4)
        # a point light is the authoring that keeps the inverse square on the kilometre world (config/observatory/photometric_units.json point_lights)
        self.assertTrue(all(UsdLux.SphereLight(light).GetTreatAsPointAttr().Get() for light in lights))
        self.assertFalse([p for p in stage.Traverse() if p.IsA(UsdLux.DiskLight)])

        def beam(light):
            direction = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(light).TransformDir((0.0, 0.0, -1.0)))
            return direction / np.linalg.norm(direction)

        pan, tilt = np.radians(35.0), np.radians(-25.0)
        expected = np.array([-np.sin(pan) * np.cos(tilt), np.cos(pan) * np.cos(tilt), np.sin(tilt)])
        for light in lights:
            self.assertGreater(light.GetAttribute("photometric:power").Get(), 0.0)
            # the flattened asset carries the schema list as explicit items; stock pxr hides the Kit-only schema from GetAppliedSchemas, so the list op is read directly
            self.assertIn("PhotometricAreaLightAPI", light.GetMetadata("apiSchemas").GetAddedOrExplicitItems())
            # the light carries the beam the LEDs send through the glass and the reflector, and the lamp's electrical input
            photometry = ig.floodlight_photometry(self.design)
            self.assertAlmostEqual(light.GetAttribute("inspector:luminousFluxLm").Get(), photometry["beam_flux_lm"], places=6)
            self.assertAlmostEqual(light.GetAttribute("photometric:power").Get(), photometry["beam_flux_lm"], places=1)
            self.assertAlmostEqual(light.GetAttribute("inspector:electricalPowerW").Get(), photometry["electrical_power_w"], places=6)
            head = light.GetParent()
            fork = head.GetParent()
            self.assertEqual((fork.GetName(), head.GetName()), ("Pan", "Tilt"))
            # both arms emit along the body boresight at rest, whatever their own frame (the v4 left lamps shone backward)
            np.testing.assert_allclose(beam(light), [0.0, 1.0, 0.0], atol=1e-9)
            self.drive(stage, str(fork.GetPath()), pan)
            self.drive(stage, str(head.GetPath()), tilt)
            np.testing.assert_allclose(beam(light), expected, atol=1e-6)
            emitters = stage.GetPrimAtPath(f"{head.GetPath()}/Emitters")
            bound, _ = UsdShade.MaterialBindingAPI(emitters).ComputeBoundMaterial()
            self.assertEqual(bound.GetPath().name, "FloodEmitter")
        looks = stage.GetPrimAtPath(f"{self.root}/Looks")
        self.assertTrue(looks.GetChild("FloodPhosphor") and looks.GetChild("FloodGlass") and looks.GetChild("FloodReflector"))
        glass = looks.GetChild("FloodGlass")
        self.assertEqual(glass.GetAttribute("material:mdlModule").Get(), "OmniSurface.mdl")
        # the flattened asset bakes the mdl variant selection into its shader prims
        shader = UsdShade.Shader(stage.GetPrimAtPath(f"{glass.GetPath()}/MdlSurface"))
        # OmniSurface ignores the transmission weight unless the lobe is enabled, and then the cover renders as an opaque mirror
        self.assertIs(shader.GetInput("enable_specular_transmission").Get(), True)
        # OmniSurface takes an image's alpha as roughness unless told otherwise, and an opaque map's alpha is 1
        self.assertFalse(shader.GetInput("specular_reflection_roughness_image"))
        brushed = UsdShade.Shader(stage.GetPrimAtPath(f"{looks.GetPath()}/BrushedAluminium/MdlSurface"))
        self.assertEqual(brushed.GetInput("specular_reflection_roughness_image_alpha_mode").Get(), 1)
        self.assertEqual(shader.GetInput("specular_transmission_weight").Get(), 1.0)
        self.assertAlmostEqual(shader.GetInput("specular_reflection_ior").Get(), self.materials["families"]["FloodGlass"]["ior"], places=6)
        # a lit cluster emits the declared flux from its dome surfaces
        leds = json.loads((self.directory / "engineering.json").read_text())["geometry_provenance"]["floodlights"]["emitters"]
        glow = UsdShade.Shader(stage.GetPrimAtPath(f"{looks.GetPath()}/FloodEmitter/MdlSurface"))
        self.assertAlmostEqual(glow.GetInput("emissive_intensity").Get() / (np.pi * leds["luminance_cd_m2"]), 1.0, places=6)
        self.assertAlmostEqual(np.pi * leds["luminance_cd_m2"] * leds["emitting_area_m2"], ig.floodlight_photometry(self.design)["led_flux_lm"], places=6)

    def test_articulation_travel_was_swept_clear(self):
        geometry = json.loads((self.directory / "geometry.json").read_text())
        clearance = geometry["articulation_clearance"]
        self.assertTrue(clearance["passed"])
        for side, row in clearance["wings"].items():
            self.assertEqual(row["hits"], [], side)
            self.assertGreater(row["fixed_polygons"], 0, side)
        keep = self.design["floodlights"]["keep_radius_m"] + self.design["floodlights"]["keep_lip_m"]
        for name, row in clearance["lamps"].items():
            self.assertLessEqual(row["head_sweep_radius_m"], keep, name)
            self.assertGreater(row["cheek_clearance_m"], 0.0, name)
            self.assertGreater(row["crossbar_clearance_m"], 0.0, name)
            # the base stands on its cover plate, and the panning lamp misses every other part by the margin
            self.assertGreaterEqual(row["support_margin_m"], 0.0, name)
            self.assertGreaterEqual(row["swept_clearance_m"], clearance["margin_m"], name)
            self.assertLessEqual(row["pan_radius_m"], row["design_pan_radius_m"] + 1e-6, name)
            self.assertEqual(row["failures"], [], name)

    def test_axial_thrusters_exhaust_through_the_side_and_no_plume_reaches_a_lamp(self):
        engineering = json.loads((self.directory / self.record["engineering"]).read_text())
        half = np.radians(engineering["propulsion"]["plume_half_angle_deg"]["value"])
        plume = engineering["geometry_provenance"]["plume_clearance"]
        self.assertTrue(plume["passed"])
        self.assertEqual(set(plume["lamps"]), {"LeftTop", "LeftBottom", "RightTop", "RightBottom"})
        for name, row in plume["lamps"].items():
            self.assertGreater(row["minimum_angular_margin_deg"], 0.0, name)
        # the embedded axial exhausts reach nothing at all; any finding belongs to a source bell
        self.assertEqual(len(plume["strict"]), 4)
        for name in plume["strict"]:
            row = plume["thrusters"][name]
            self.assertEqual((row["rest_hits"], row["wing_hits"], row["lamp_hits"]), ([], [], []), name)
        self.assertTrue(all(finding.split(":")[0].endswith("/Bell") for finding in plume["findings"]))
        self.assertFalse(any(row["lamp_hits"] for row in plume["thrusters"].values()))
        for row in engineering["propulsion"]["thrusters"]:
            if not row["name"].endswith("/AxialPort"):
                continue
            prim = self.stage.GetPrimAtPath(row["source_prim"])
            exhaust = np.asarray(row["exhaust_direction_body"], dtype=float)
            np.testing.assert_allclose(prim.GetAttribute("inspector:exhaustDirectionBody").Get(), exhaust, atol=1e-12)
            np.testing.assert_allclose(prim.GetAttribute("inspector:exitPositionBodyM").Get(), row["position_body_m"], atol=1e-12)
            position = np.asarray(row["position_body_m"], dtype=float)
            # canted by the plume half-angle off the arm axis, away from the vehicle and toward its own arm end
            self.assertAlmostEqual(abs(exhaust[2]), np.cos(half), places=9)
            self.assertAlmostEqual(np.sign(exhaust[0]), np.sign(position[0]))
            self.assertAlmostEqual(np.sign(exhaust[2]), np.sign(position[2]))
            np.testing.assert_allclose(row["thrust_direction_body"], -exhaust, atol=1e-12)
            # the nozzle sits under the lamp's cap plane, outside the arm
            arm = self._bounds(self.stage, row["source_prim"].rsplit("/Thrusters/", 1)[0] + "/Structure")
            self.assertTrue(position[0] < arm[0][0] or position[0] > arm[1][0])
            self.assertLess(abs(position[2]), arm[1][2] + 0.02)


class FloodlightDerivationTests(unittest.TestCase):
    """The v6 inspection floodlight's output, heat, mass and camera requirement follow from its declared parts, without a built candidate."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "config/observatory"
        cls.design = json.loads((root / "inspector_design_v2.json").read_text())
        cls.units = json.loads((root / "photometric_units.json").read_text())
        source = json.loads((root / "veritas_engineering.json").read_text())["camera"]
        width, height = (n * source["pixel_pitch_m"] for n in source["resolution_pixels"])
        cls.camera = {
            **{key: source[key] for key in ("pixel_pitch_m", "focal_length_m", "source_f_number_range", "source_exposure_range_s")},
            "resolved": {"f_number": source["f_number"]["value"], "exposure_s": source["exposure_s"]["value"]},
            "horizontal_fov_rad": 2 * np.arctan(width / (2 * source["focal_length_m"])),
            "vertical_fov_rad": 2 * np.arctan(height / (2 * source["focal_length_m"])),
        }

    def test_the_beam_is_the_datasheet_leds_through_the_cover_glass_and_reflector(self):
        flood = self.design["floodlights"]
        photometry = ig.floodlight_photometry(self.design)
        self.assertEqual(photometry["leds"], flood["emitters"]["ring_count"] + 1)
        self.assertAlmostEqual(photometry["led_flux_lm"], photometry["leds"] * flood["led"]["flux_lm"])
        n = flood["optics"]["cover_glass"]["refractive_index"]
        self.assertAlmostEqual(photometry["cover_glass_transmission"], (1 - ((n - 1) / (n + 1)) ** 2) ** 2)
        self.assertAlmostEqual(photometry["beam_flux_lm"], photometry["led_flux_lm"] * photometry["cover_glass_transmission"] * flood["optics"]["reflector_efficiency"]["value"])
        self.assertAlmostEqual(photometry["electrical_power_w"], photometry["leds"] * flood["led"]["forward_voltage_v"] * flood["led"]["current_a"] / flood["electrical"]["driver_efficiency"]["value"])
        leds = ig.floodlight_led_luminance(self.design)
        self.assertAlmostEqual(np.pi * leds["luminance_cd_m2"] * leds["emitting_area_m2"], photometry["led_flux_lm"])

    def test_the_head_radiates_its_whole_input_at_the_housing_limit(self):
        thermal = ig.floodlight_thermal(self.design)
        self.assertTrue(thermal["passed"])
        self.assertAlmostEqual(thermal["dissipation_w"], ig.floodlight_photometry(self.design)["electrical_power_w"])
        # a head of half the size cannot, so the check constrains the geometry
        small = json.loads(json.dumps(self.design))
        for key in ("housing_radius_m", "fin_radius_m", "bezel_radius_m", "rear_cap_radius_m", "front_m", "rear_m", "fin_span_m"):
            small["floodlights"]["head"][key] *= 0.5
        small["floodlights"]["head"]["aperture_radius_m"] = small["floodlights"]["head"]["bezel_radius_m"] * 0.8
        self.assertFalse(ig.floodlight_thermal(small)["passed"])

    def test_the_lamp_mass_is_the_sum_of_its_parts(self):
        mass = ig.floodlight_mass(self.design)
        self.assertAlmostEqual(mass["mass_kg"], sum(mass["parts_kg"].values()))
        self.assertTrue(all(value > 0 for value in mass["parts_kg"].values()))
        st = self.design["floodlights"]["structure"]
        self.assertEqual(mass["parts_kg"]["drives"], st["drives_kg"]["value"])
        self.assertEqual(mass["parts_kg"]["driver_and_harness"], st["driver_and_harness_kg"]["value"])

    def test_four_lamps_light_a_shadowed_surface_at_the_standoff_for_the_navigation_camera(self):
        factor = self.units["point_lights"]["profile_factor_at_design_cone"]
        requirement = ig.floodlight_requirement(self.design, self.camera, 134646.27633444197, profile_factor=factor)
        self.assertTrue(requirement["passed"], requirement)
        # the exposure is the longest the survey rate allows for half a pixel of blur, inside the camera's range
        self.assertAlmostEqual(requirement["shadow_exposure_s"], 0.5 * 3.45e-6 / 0.016 / 0.00054, places=9)
        self.assertGreaterEqual(requirement["cone_half_angle_deg"], requirement["required_cone_half_angle_deg"])
        # the nineteen-LED head meets the requirement even as a uniform hard cone; the measured beam profile scales the on-axis intensity by its factor
        hard = ig.floodlight_requirement(self.design, self.camera, 134646.27633444197, profile_factor=1.0)
        self.assertTrue(hard["passed"], hard)
        self.assertGreater(hard["intensity_margin"], 1.0)
        self.assertAlmostEqual(requirement["on_axis_intensity_cd"], hard["on_axis_intensity_cd"] * factor, places=6)
        self.assertAlmostEqual(requirement["intensity_margin"], hard["intensity_margin"] * factor, places=9)
        with self.assertRaisesRegex(ValueError, "outside the reference lens range"):
            bad = json.loads(json.dumps(self.design))
            bad["floodlights"]["requirement"]["shadow_f_number"]["value"] = 1.2
            ig.floodlight_requirement(bad, self.camera, 134646.27633444197, profile_factor=factor)


class AxialExhaustTests(unittest.TestCase):
    """The embedded axial thrusters exhaust through the arm side clear of the lamps on the arm-end cover plates, from the design alone."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "config/observatory"
        cls.design = json.loads((root / "inspector_design_v2.json").read_text())
        cls.half_angle = json.loads((root / "veritas_engineering.json").read_text())["propulsion"]["plume_half_angle_deg"]["value"]
        # an arm envelope of the source's proportions on each side of the bus, ends at the source cap height
        left = (np.array([-0.7885, -0.128, -0.865]), np.array([-0.6035, 0.128, 0.865]))
        right = (np.array([0.6035, -0.128, -0.865]), np.array([0.7885, 0.128, 0.865]))
        cls.arms = {"Left": left, "Right": right}
        cls.skeleton = ig.Skeleton(root="/V", bounds={f"{side}ArmPivot/Arm/Structure": box for side, box in cls.arms.items()}, root_bounds=(np.array([-0.972, -0.2735, -0.891]), np.array([0.972, 0.422, 0.891])))

    def test_the_cant_is_the_plume_half_angle_so_the_cone_edge_runs_along_the_arm(self):
        self.assertEqual(self.design["thruster_cluster"]["axial_exhaust"]["cant_deg"], self.half_angle)

    def test_the_exit_rim_stands_outboard_of_the_lamp_sweep_at_every_arm_end(self):
        ax = self.design["thruster_cluster"]["axial_exhaust"]
        radius = ig.floodlight_pan_radius(self.design)
        for side, (lo, hi) in self.arms.items():
            axis_x = (lo[0] + hi[0]) / 2
            for top in (True, False):
                lay = ig.axial_exhaust_layout(self.design, lo, hi, top)
                out, s = lay["outboard"], lay["sign"]
                self.assertEqual(out, np.sign(axis_x))
                np.testing.assert_allclose(lay["direction"], [out * np.sin(np.radians(self.half_angle)), 0.0, s * np.cos(np.radians(self.half_angle))], atol=1e-12)
                self.assertAlmostEqual(out * (lay["exit"][0] - axis_x) - ax["exit_radius_m"] - radius, ax["plume_clearance_m"], places=12)
                # the cone from the inboard rim has a vertical inner edge, so every lamp height stays the clearance away
                rim = lay["exit"] - out * ax["exit_radius_m"] * np.array([np.cos(np.radians(self.half_angle)), 0.0, 0.0]) + s * ax["exit_radius_m"] * np.array([0.0, 0.0, np.sin(np.radians(self.half_angle))])
                self.assertGreater(out * (rim[0] - axis_x) - radius, 0.0)
                blocks = ig.cluster_blocks(lo, hi, top)
                self.assertLess(s * (lay["exit"][2] - blocks["face_z"]), 0.0, "the exit sits below the cap plane the lamp stands on")

    def test_the_tailpipe_runs_inside_the_manifold_and_leaves_through_the_outboard_face(self):
        for side, (lo, hi) in self.arms.items():
            for top in (True, False):
                lay = ig.axial_exhaust_layout(self.design, lo, hi, top)
                mlo, mhi = ig.cluster_blocks(lo, hi, top)["manifold"]
                self.assertTrue(np.all(lay["entry"] > mlo) and np.all(lay["entry"] < mhi), (side, top))
                self.assertAlmostEqual(lay["entry"][2], lay["corner"][2])
                self.assertGreater(lay["outboard"] * (lay["corner"][0] - lay["face_x"]), 0.0)
                np.testing.assert_allclose(lay["exit"] - lay["elbow"], lay["direction"] * self.design["thruster_cluster"]["axial_exhaust"]["nozzle_length_m"], atol=1e-12)

    def test_each_lamp_base_bolts_inside_its_arm_end_cover_plate(self):
        px, py = self.design["floodlights"]["base"]["plate_half_extent_m"]
        for name, lamp in ig.floodlight_layout(self.design, self.skeleton).items():
            (slo, shi), centre = lamp["support_xy_m"], lamp["gimbal_centre_body_m"]
            self.assertLessEqual(max(slo[0] - (centre[0] - px), (centre[0] + px) - shi[0]), 0.0, name)
            self.assertLessEqual(max(slo[1] - (centre[1] - py), (centre[1] + py) - shi[1]), 0.0, name)
            face = ig.cluster_blocks(*self.arms[lamp["side"]], lamp["sign"] > 0)["face_z"]
            self.assertAlmostEqual(lamp["cap_plane_z_m"], face + lamp["sign"] * self.design["floodlights"]["cap_clearance_m"])

    def test_the_envelope_grows_past_each_arm_end_to_the_lamp_keep_from_its_cover_plate(self):
        flood = self.design["floodlights"]
        grow_lo, grow_hi = ig.envelope_growth(self.design, self.skeleton)
        face = ig.cluster_blocks(*self.arms["Left"], True)["face_z"]
        reach = flood["cap_clearance_m"] + flood["gimbal_height_m"] + flood["keep_radius_m"] + flood["keep_lip_m"]
        self.assertAlmostEqual(self.skeleton.root_bounds[1][2] + grow_hi[2], face + reach, places=12)
        self.assertAlmostEqual(grow_lo[2], grow_hi[2], places=12)

    def test_a_plume_cone_catches_what_is_ahead_of_the_exit_and_ignores_what_is_behind(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/V")
        cube = UsdGeom.Mesh.Define(stage, "/V/Box")
        corners = [(x, y, z) for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0.95, 1.05)]
        cube.CreatePointsAttr(corners)
        cube.CreateFaceVertexCountsAttr([4])
        cube.CreateFaceVertexIndicesAttr([0, 1, 3, 2])

        def run(direction, position=(0.0, 0.0, 0.0)):
            thrusters = [{"name": "T", "position_body_m": list(position), "exhaust_direction_body": list(direction)}]
            return ig.plume_clearance(stage, "/V", thrusters, np.radians(30.0), {}, {}, {}, step_rad=np.radians(1.0), spacing=0.01, chunk=3, strict={"T"})

        self.assertEqual(run([0.0, 0.0, 1.0])["thrusters"]["T"]["rest_hits"], ["Box"])
        self.assertFalse(run([0.0, 0.0, 1.0])["passed"])
        self.assertEqual(run([0.0, 0.0, -1.0])["thrusters"]["T"]["rest_hits"], [])
        self.assertEqual(run([1.0, 0.0, 0.0])["thrusters"]["T"]["rest_hits"], [])
        # two lamps: the one ahead of the exit is caught, the one beside the cone is measured with its angular margin
        lamps = {"Near": {"group": "Near"}, "Far": {"group": "Far"}}
        cylinders = {"Near": {"axis_xy_m": [0.0, 0.0], "radius_m": 0.05, "z_m": [2.0, 2.2]}, "Far": {"axis_xy_m": [3.0, 0.0], "radius_m": 0.05, "z_m": [0.4, 0.6]}}
        both = ig.plume_clearance(stage, "/V", [{"name": "T", "position_body_m": [0.0, 0.0, 0.0], "exhaust_direction_body": [0.0, 0.0, 1.0]}], np.radians(30.0), lamps, cylinders, {}, step_rad=np.radians(1.0), spacing=0.01, chunk=50, strict=set())
        self.assertEqual(both["thrusters"]["T"]["lamp_hits"], ["Near"])
        self.assertFalse(both["passed"])
        self.assertGreater(both["lamps"]["Far"]["minimum_angular_margin_deg"], 0.0)
        self.assertLess(both["lamps"]["Near"]["minimum_angular_margin_deg"], 0.0)
        # a cone whose edge passes beside the box misses it
        self.assertEqual(run([np.sin(np.radians(45.0)), 0.0, np.cos(np.radians(45.0))], position=(0.3, 0.0, 0.0))["thrusters"]["T"]["rest_hits"], [])

    def test_the_swept_cylinder_samples_its_whole_boundary(self):
        points = ig.cylinder_boundary(np.array([0.2, -0.1]), 0.15, (0.9, 1.25), 0.003)
        radial = np.hypot(points[:, 0] - 0.2, points[:, 1] + 0.1)
        wall = np.isclose(radial, 0.15)
        caps = np.isclose(points[:, 2], 0.9) | np.isclose(points[:, 2], 1.25)
        self.assertTrue(np.all(wall | caps))
        self.assertLessEqual(np.diff(np.unique(points[wall, 2])).max(), 0.003 + 1e-12)
        self.assertAlmostEqual(points[:, 2].min(), 0.9)
        self.assertAlmostEqual(points[:, 2].max(), 1.25)


class PhotometricUnitCorrectionTests(unittest.TestCase):
    def rig(self, power=5000.0):
        from pxr import Gf, Sdf, UsdLux

        stage = Usd.Stage.CreateInMemory()
        vehicle = UsdGeom.Xform.Define(stage, "/Vehicle")
        # the world composes the metre asset under a 1/1000 scale, as /World/Inspector/MetersToStage does
        vehicle.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1e-3))
        light = UsdLux.DiskLight.Define(stage, "/Vehicle/Lamp/Light")
        light.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(power)
        light.CreateRadiusAttr(0.05)
        UsdLux.DiskLight.Define(stage, "/Vehicle/Other/Light")
        return stage

    def clean_environment(self):
        return {key: value for key, value in os.environ.items() if not key.startswith("OBS_PHOTOMETRIC")}

    def test_the_package_record_scales_power_at_the_survey_clearance_with_its_evidence(self):
        units = veritas_asset.photometric_units()
        self.assertEqual(units["mode"], "scaled")
        self.assertEqual(units["calibration_distance_m"], 25.0)
        self.assertEqual(units["stage_units_m"], 1000.0)
        self.assertTrue(0 < units["power_scale"] < 1e-4)
        self.assertTrue(all(len(row["sha256"]) == 64 and row["attempt_relative_path"].startswith("outputs/validation/photometric_units/") for row in units["evidence"]))
        stage = self.rig()
        with unittest.mock.patch.dict(os.environ, self.clean_environment(), clear=True):
            record = veritas_asset.correct_photometric_power(stage, "/Vehicle", 1000.0)
        light = stage.GetPrimAtPath("/Vehicle/Lamp/Light")
        self.assertAlmostEqual(light.GetAttribute("photometric:power").Get(), 5000.0 * units["power_scale"], places=6)
        self.assertEqual(light.GetAttribute("observatory:photometricPowerSourceLm").Get(), 5000.0)
        self.assertEqual(light.GetAttribute("observatory:photometricCalibrationDistanceM").Get(), 25.0)
        self.assertEqual(light.GetAttribute("observatory:photometricLightMode").Get(), "scaled")
        # the shape and the transform are the published authoring; only the power changes
        self.assertAlmostEqual(light.GetAttribute("inputs:radius").Get(), 0.05, places=6)
        self.assertFalse(UsdGeom.Xformable(light).GetOrderedXformOps())
        other = stage.GetPrimAtPath("/Vehicle/Other/Light")
        self.assertFalse(other.GetAttribute("observatory:photometricPowerScale"))
        self.assertEqual([row["path"] for row in record["lights"]], ["/Vehicle/Lamp/Light", "/Vehicle/Other/Light"])
        self.assertEqual(record["mode"], "scaled")
        self.assertEqual(len(record["evidence"]), len(units["evidence"]))

    def test_a_point_light_composes_as_authored_on_the_kilometre_world(self):
        from pxr import Gf, Sdf, UsdLux

        stage = Usd.Stage.CreateInMemory()
        vehicle = UsdGeom.Xform.Define(stage, "/Vehicle")
        vehicle.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1e-3))
        point = UsdLux.SphereLight.Define(stage, "/Vehicle/Lamp/Light")
        point.CreateTreatAsPointAttr(True)
        point.GetPrim().CreateAttribute("photometric:power", Sdf.ValueTypeNames.Float).Set(8100.0)
        with unittest.mock.patch.dict(os.environ, self.clean_environment(), clear=True):
            record = veritas_asset.correct_photometric_power(stage, "/Vehicle", 1000.0)
            # a vehicle of point lights needs no scale measured for its stage unit
            veritas_asset.correct_photometric_power(stage, "/Vehicle", 100.0)
        self.assertEqual(record["mode"], "point")
        self.assertEqual(record["power_scale"], 1.0)
        self.assertEqual(point.GetPrim().GetAttribute("photometric:power").Get(), 8100.0)
        self.assertEqual(point.GetPrim().GetAttribute("observatory:photometricLightMode").Get(), "point")
        self.assertFalse(point.GetPrim().GetAttribute("observatory:photometricPowerScale"))

    def test_published_mode_and_the_metre_stage_leave_every_light_as_authored(self):
        with unittest.mock.patch.dict(os.environ, {**self.clean_environment(), "OBS_PHOTOMETRIC_LIGHT_MODE": "published"}, clear=True):
            stage = self.rig()
            record = veritas_asset.correct_photometric_power(stage, "/Vehicle", 1000.0)
            self.assertEqual(record["mode"], "published")
            self.assertEqual(stage.GetPrimAtPath("/Vehicle/Lamp/Light").GetAttribute("photometric:power").Get(), 5000.0)
        with unittest.mock.patch.dict(os.environ, self.clean_environment(), clear=True):
            stage = self.rig()
            record = veritas_asset.correct_photometric_power(stage, "/Vehicle", 1.0)
            self.assertEqual(record["mode"], "published")
            self.assertEqual(stage.GetPrimAtPath("/Vehicle/Lamp/Light").GetAttribute("photometric:power").Get(), 5000.0)

    def test_an_unmeasured_stage_unit_an_unknown_mode_and_a_bad_scale_are_refused(self):
        with unittest.mock.patch.dict(os.environ, self.clean_environment(), clear=True):
            with self.assertRaisesRegex(ValueError, "measured on 1000.0 m per unit"):
                veritas_asset.correct_photometric_power(self.rig(), "/Vehicle", 100.0)
        with unittest.mock.patch.dict(os.environ, {**self.clean_environment(), "OBS_PHOTOMETRIC_LIGHT_MODE": "counterscaled"}, clear=True):
            with self.assertRaisesRegex(ValueError, "unknown photometric light mode"):
                veritas_asset.correct_photometric_power(self.rig(), "/Vehicle", 1000.0)
        with unittest.mock.patch.dict(os.environ, {**self.clean_environment(), "OBS_PHOTOMETRIC_POWER_SCALE": "-1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "finite and positive"):
                veritas_asset.correct_photometric_power(self.rig(), "/Vehicle", 1000.0)


if __name__ == "__main__":
    unittest.main()
