"""Check telescope framing against independent corner projections and reconstructed release points."""

import ast
import asyncio
import copy
import json
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

STUDY = Path(__file__).resolve().parents[2]
import sys  # noqa: F401  names reached through exec namespaces built from globals()

from observatory.camera_continuity import CameraOrientation
from observatory.common import PendingAction, knob, sha256
from observatory.frames import look_rotation, unit
from observatory.telescope_views import PRESETS, bounds_corners, describe_target, encounter_pose, telescope_pose, telescope_sky_pose, tracking_basis


def framing_targets():
    """The runtime's framing target table read from its source, since importing runtime.py needs Kit."""
    tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
    node = next(item for item in tree.body if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", None) == "FRAMING_TARGETS")
    return ast.literal_eval(node.value)

class TelescopeViewTests(unittest.TestCase):
    def setUp(self):
        self.description = {
            "minimum_m": [-12.0, -3.0, -2.0],
            "maximum_m": [2.0, 4.0, 8.0],
            "axes": {"boresight": [0.0, 0.0, 1.0], "sunward": [1.0, 0.0, 0.0]},
            "geometry_path": "/GeometryAlignment",
        }
        self.center = np.array([1.4e11, -2e10, 7e8])
        self.orientation = Rotation.from_euler("xyz", [23.0, -37.0, 63.0], degrees=True).as_matrix()
        self.position = np.array([1.5e11, 0.0, 0.0])
        self.velocity = np.array([0.0, 30000.0, 0.0])
        self.fov = np.radians(41.0)

    def pose(self, preset, aspect=1.6, **kwargs):
        values = {
            "description": self.description,
            "center": self.center,
            "orientation": self.orientation,
            "relative_position": self.position,
            "relative_velocity": self.velocity,
            "vertical_fov_rad": self.fov,
            "aspect": aspect,
        }
        values.update(kwargs)
        return telescope_pose(preset, **values)

    def test_every_bound_corner_fits_portrait_and_landscape_at_large_coordinates(self):
        corners = bounds_corners(self.description)
        for preset in PRESETS:
            for aspect in (0.3, 1.0, 2.5):
                with self.subTest(preset=preset, aspect=aspect):
                    pose = self.pose(preset, aspect)
                    world = self.center + corners @ self.orientation.T
                    camera = (world - pose["eye"]) @ pose["rotation"]
                    depth = -camera[:, 2]
                    self.assertTrue((depth > 0).all())
                    self.assertLessEqual(float((abs(camera[:, 0]) / depth / np.tan(self.fov / 2) / aspect).max()), 1 / 1.1 + 1e-5)
                    self.assertLessEqual(float((abs(camera[:, 1]) / depth / np.tan(self.fov / 2)).max()), 1 / 1.1 + 1e-5)
                    np.testing.assert_allclose(pose["target"] - self.center, self.orientation @ np.array([-5.0, 0.5, 3.0]), atol=2e-5)

    def test_inspection_views_have_distinct_geometry_meanings_and_no_input_mutation(self):
        before = copy.deepcopy(self.description)
        eyes = {name: self.pose(name, orientation=np.eye(3), center=np.zeros(3)) for name in PRESETS}
        directions = {name: (pose["eye"] - pose["target"]) / pose["distance_m"] for name, pose in eyes.items()}
        self.assertGreater(directions["sunward_three_quarter"][0], 0)
        self.assertGreater(directions["optics_three_quarter"][2], 0)
        self.assertLess(directions["optics_three_quarter"][0], 0)
        self.assertAlmostEqual(directions["shield_edge"][0], 0)
        self.assertAlmostEqual(directions["shield_edge"][2], 0)
        self.assertLess(directions["body_inspection"][0], 0)
        self.assertLess(directions["orbital_follow"][1], 0)
        self.assertEqual(before, self.description)

    def test_narrow_field_increases_distance_without_rescaling_geometry(self):
        wide = self.pose("body_inspection")
        narrow = self.pose("body_inspection", vertical_fov_rad=self.fov / 2)
        self.assertGreater(narrow["distance_m"], wide["distance_m"])
        np.testing.assert_array_equal(narrow["target"], wide["target"])
        self.assertEqual(narrow["metadata"]["bound_maximum_m"], wide["metadata"]["bound_maximum_m"])

    def test_sky_view_uses_registered_boresight_roll_and_keeps_target_behind_camera(self):
        before = copy.deepcopy(self.description)
        pose = telescope_sky_pose(self.description, self.center, self.orientation)
        np.testing.assert_allclose(-pose["rotation"][:, 2], self.orientation[:, 2], atol=1e-12)
        np.testing.assert_allclose(pose["rotation"][:, 1], self.orientation[:, 0], atol=1e-12)
        world = self.center + bounds_corners(self.description) @ self.orientation.T
        depth = -(world - pose["eye"]) @ pose["rotation"][:, 2]
        self.assertTrue((depth < 0).all())
        np.testing.assert_allclose((pose["target"] - pose["eye"]) / pose["distance_m"], self.orientation[:, 2], atol=3e-8)
        self.assertFalse(pose["metadata"]["physical_state_changed"])
        self.assertFalse(pose["metadata"]["lighting_changed"])
        self.assertIn("no science-instrument", pose["metadata"]["qualification"])
        self.assertEqual(before, self.description)

    def test_sky_view_rejects_unresolved_roll_and_invalid_clearance(self):
        description = copy.deepcopy(self.description)
        description["axes"]["sunward"] = description["axes"]["boresight"]
        with self.assertRaisesRegex(ValueError, "roll"):
            telescope_sky_pose(description, self.center, self.orientation)
        for key in ("OBS_TELESCOPE_CAMERA_CLEARANCE_M", "OBS_TELESCOPE_SKY_LOOK_DISTANCE_M"):
            with patch.dict(os.environ, {key: "0"}), self.assertRaises(ValueError):
                telescope_sky_pose(self.description, self.center, self.orientation)

    def test_roll_of_target_rotates_attached_views_but_not_orbital_follow(self):
        rotation = Rotation.from_euler("z", 71, degrees=True).as_matrix()
        for preset in PRESETS:
            a = self.pose(preset, center=np.zeros(3), orientation=np.eye(3))
            b = self.pose(preset, center=np.zeros(3), orientation=rotation)
            left = (a["eye"] - a["target"]) / a["distance_m"]
            right = (b["eye"] - b["target"]) / b["distance_m"]
            np.testing.assert_allclose(right, left if preset == "orbital_follow" else rotation @ left, atol=1e-12)

    def test_follow_basis_transports_a_circular_orbit_quarter_turn(self):
        a = tracking_basis("orbital_follow", self.orientation, [1.0, 0.0, 0.0], [0.0, 2.0, 0.0])
        b = tracking_basis("orbital_follow", self.orientation, [0.0, 1.0, 0.0], [-2.0, 0.0, 0.0])
        np.testing.assert_allclose(b @ a.T @ [-1.0, -3.0, 2.0], [3.0, -1.0, 2.0], atol=1e-12)
        np.testing.assert_allclose(tracking_basis("shield_edge", self.orientation, self.position, self.velocity), self.orientation)

    def test_degenerate_inputs_and_cropping_knobs_are_rejected(self):
        for kwargs in (
            {"aspect": 0.0},
            {"vertical_fov_rad": np.nan},
            {"orientation": np.diag([1.0, 1.0, -1.0])},
            {"center": [0.0, np.nan, 0.0]},
            {"relative_velocity": self.position},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.pose("orbital_follow", **kwargs)
        for name, value in (("OBS_TELESCOPE_FRAME_MARGIN", "0.9"), ("OBS_TELESCOPE_THREE_QUARTER_DEG", "90"), ("OBS_TELESCOPE_CAMERA_CLEARANCE_M", "0")):
            with patch.dict(os.environ, {name: value}), self.assertRaises(ValueError):
                self.pose("shield_edge")

    def test_registered_axes_and_bounds_exclude_guide_and_invisible_geometry(self):
        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, "/Parent")
        parent.AddTranslateOp().Set(Gf.Vec3d(1e9, 2e9, 3e9))
        root = UsdGeom.Xform.Define(stage, "/Parent/GeometryAlignment")
        root.AddRotateZOp().Set(90.0)
        root.AddTranslateOp().Set(Gf.Vec3d(3.0, 4.0, 5.0))
        for key, value in (("boresightAsset", (0.0, 0.0, 1.0)), ("sunwardAsset", (1.0, 0.0, 0.0))):
            root.GetPrim().CreateAttribute("alignment:" + key, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*value))
        UsdGeom.Cube.Define(stage, "/Parent/GeometryAlignment/Visible").CreateSizeAttr(2.0)
        guide = UsdGeom.Cube.Define(stage, "/Parent/GeometryAlignment/Guide")
        guide.CreateSizeAttr(1e6)
        guide.CreatePurposeAttr(UsdGeom.Tokens.guide)
        hidden = UsdGeom.Cube.Define(stage, "/Parent/GeometryAlignment/Hidden")
        hidden.CreateSizeAttr(1e6)
        hidden.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        # a subtree the asset hides stays hidden for every descendant, even one that authors inherited
        folded = UsdGeom.Xform.Define(stage, "/Parent/GeometryAlignment/Folded")
        folded.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdGeom.Cube.Define(stage, "/Parent/GeometryAlignment/Folded/Inner").CreateSizeAttr(1e6)
        source = stage.GetRootLayer().ExportToString()
        description = describe_target(stage, str(root.GetPath()))
        np.testing.assert_allclose(description["minimum_m"], [-5.0, 2.0, 4.0], atol=1e-8)
        np.testing.assert_allclose(description["maximum_m"], [-3.0, 4.0, 6.0], atol=1e-8)
        np.testing.assert_allclose(description["axes"]["sunward"], [0.0, 1.0, 0.0], atol=1e-12)
        self.assertEqual(source, stage.GetRootLayer().ExportToString())
        # the runtime's apparent-size LOD hides the asset from above its root; the description of the asset does not change
        UsdGeom.Imageable(parent).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        again = describe_target(stage, str(root.GetPath()))
        np.testing.assert_allclose(again["minimum_m"], description["minimum_m"], atol=1e-8)
        np.testing.assert_allclose(again["maximum_m"], description["maximum_m"], atol=1e-8)

    def test_native_parent_pose_and_meters_conversion_do_not_pollute_target_descriptor(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1000.0)
        parent = UsdGeom.Xform.Define(stage, "/MetersToStage")
        parent.AddTranslateOp().Set(Gf.Vec3d(1e10, -2e10, 3e10))
        parent.AddRotateXOp().Set(47.0)
        parent.AddScaleOp().Set(Gf.Vec3f(0.001, 0.001, 0.001))
        root = UsdGeom.Xform.Define(stage, "/MetersToStage/GeometryAlignment")
        for key, value in (("boresightAsset", (0.0, 0.0, 1.0)), ("sunwardAsset", (1.0, 0.0, 0.0))):
            root.GetPrim().CreateAttribute("alignment:" + key, Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*value))
        UsdGeom.Cube.Define(stage, "/MetersToStage/GeometryAlignment/Visible").CreateSizeAttr(2.0)
        description = describe_target(stage, str(root.GetPath()))
        np.testing.assert_allclose(description["minimum_m"], [-1.0, -1.0, -1.0], atol=1e-8)
        np.testing.assert_allclose(description["maximum_m"], [1.0, 1.0, 1.0], atol=1e-8)
        np.testing.assert_allclose(description["axes"]["sunward"], [1.0, 0.0, 0.0], atol=1e-12)


class EncounterOverviewTests(unittest.TestCase):
    def setUp(self):
        self.description = {
            "minimum_m": [-12.0, -3.0, -2.0],
            "maximum_m": [2.0, 4.0, 8.0],
            "axes": {"boresight": [0.0, 0.0, 1.0], "sunward": [1.0, 0.0, 0.0]},
            "geometry_path": "/GeometryAlignment",
        }
        self.center = np.array([1.4e11, -2e10, 7e8])
        self.orientation = Rotation.from_euler("xyz", [23.0, -37.0, 63.0], degrees=True).as_matrix()
        self.fov = np.radians(41.0)
        self.inspector = {
            "body_state": [*self.center, 0.0, 0.0, 0.0],
            "body_to_inertial": np.eye(3).tolist(),
            "body_bounds_m": [[-2.0, -3.0, -1.0], [1.0, 4.0, 2.0]],
        }
        self.inspector["body_state"][:3] = (self.center + self.orientation @ [120.0, 0.0, 0.0]).tolist()

    def pose(self, aspect=1.6, **kwargs):
        values = {
            "description": self.description,
            "center": self.center,
            "orientation": self.orientation,
            "inspector": self.inspector,
            "vertical_fov_rad": self.fov,
            "aspect": aspect,
        }
        values.update(kwargs)
        return encounter_pose(**values)

    def test_both_actual_bounds_fit_each_aspect_and_viewpoint(self):
        for aspect in (0.3, 1.0, 2.5):
            for position in ([120.0, 0.0, 0.0], [0.0, -50.0, 40.0], [-200.0, 30.0, -90.0]):
                inspector = copy.deepcopy(self.inspector)
                inspector["body_state"][:3] = (self.center + self.orientation @ position).tolist()
                pose = self.pose(aspect, inspector=inspector)
                vehicle = bounds_corners({"minimum_m": inspector["body_bounds_m"][0], "maximum_m": inspector["body_bounds_m"][1]})
                world = np.vstack(
                    (
                        self.center + bounds_corners(self.description) @ self.orientation.T,
                        np.asarray(inspector["body_state"][:3]) + vehicle @ np.asarray(inspector["body_to_inertial"]).T,
                    )
                )
                camera = (world - pose["eye"]) @ pose["rotation"]
                depth = -camera[:, 2]
                self.assertTrue((depth > 0).all())
                self.assertLessEqual(float((abs(camera[:, 0]) / depth / np.tan(self.fov / 2) / aspect).max()), 1 / 1.15 + 1e-5)
                self.assertLessEqual(float((abs(camera[:, 1]) / depth / np.tan(self.fov / 2)).max()), 1 / 1.15 + 1e-5)

    def test_inspector_attitude_never_rotates_the_overview(self):
        before = copy.deepcopy(self.inspector)
        initial = self.pose()
        inspector = copy.deepcopy(self.inspector)
        inspector["body_to_inertial"] = Rotation.from_euler("xyz", [86.0, -41.0, 133.0], degrees=True).as_matrix().tolist()
        changed = self.pose(inspector=inspector)
        np.testing.assert_array_equal(initial["rotation"], changed["rotation"])
        self.assertEqual(before, self.inspector)

    def test_target_rotation_and_astronomical_translation_preserve_framing(self):
        initial = self.pose()
        delta = Rotation.from_euler("xyz", [20.0, 50.0, 70.0], degrees=True).as_matrix()
        translation = np.array([1e12, -2e12, 3e12])
        center = translation + self.center
        inspector = copy.deepcopy(self.inspector)
        inspector["body_state"][:3] = (center + delta @ (np.asarray(inspector["body_state"][:3]) - self.center)).tolist()
        inspector["body_to_inertial"] = (delta @ np.asarray(inspector["body_to_inertial"])).tolist()
        actual = self.pose(center=center, orientation=delta @ self.orientation, inspector=inspector)
        for key in ("eye", "target"):
            np.testing.assert_allclose(actual[key] - center, delta @ (initial[key] - self.center), rtol=0, atol=0.002)
        np.testing.assert_allclose(actual["rotation"], delta @ initial["rotation"], rtol=0, atol=1e-12)

    def test_degenerate_bounds_and_cropping_are_refused(self):
        for key, value in (("body_bounds_m", [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]), ("body_to_inertial", np.diag([1.0, 1.0, -1.0]))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.pose(inspector={**self.inspector, key: value})
        for name, value in (("OBS_ENCOUNTER_VIEW_MARGIN", ".9"), ("OBS_ENCOUNTER_VIEW_CLEARANCE_M", "0"), ("OBS_ENCOUNTER_VIEW_ELEVATION_DEG", "90")):
            with patch.dict(os.environ, {name: value}), self.assertRaises(ValueError):
                self.pose()


class PublishedTelescopeViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("OBS_TELESCOPE_VIEW_ASSET_MANIFEST")
        if not path:
            raise unittest.SkipTest("Set OBS_TELESCOPE_VIEW_ASSET_MANIFEST to a verified reconstructed-target manifest")
        cls.records = json.loads(Path(path).read_text())

    def test_registered_render_bounds_contain_every_visible_source_mesh_point(self):
        for record in self.records:
            with self.subTest(body=record["body"]):
                self.assertEqual(sha256(record["output"]), record["sha256"])
                stage = Usd.Stage.Open(record["output"])
                root = stage.GetDefaultPrim()
                description = describe_target(stage, str(root.GetPath()))
                cache = UsdGeom.XformCache()
                minima = []
                maxima = []
                count = 0
                for prim in Usd.PrimRange(root):
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    geometry = UsdGeom.Imageable(prim)
                    if (
                        geometry.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
                        or geometry.ComputeVisibility() == UsdGeom.Tokens.invisible
                    ):
                        continue
                    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                    if not len(points):
                        continue
                    matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
                    transformed = points @ matrix[:3, :3] + matrix[3, :3]
                    minima.append(transformed.min(axis=0))
                    maxima.append(transformed.max(axis=0))
                    count += len(points)
                self.assertGreater(count, 0)
                low = np.min(minima, axis=0)
                high = np.max(maxima, axis=0)
                self.assertTrue((low >= np.asarray(description["minimum_m"]) - 1e-5).all())
                self.assertTrue((high <= np.asarray(description["maximum_m"]) + 1e-5).all())
                for preset in PRESETS:
                    pose = telescope_pose(preset, description, np.zeros(3), np.eye(3), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], np.radians(45.0), 1.6)
                    self.assertGreater(pose["nearest_bound_depth_m"], 0)
                print(
                    f"Telescope source geometry body={record['body']} points={count} bounds={description['minimum_m']},{description['maximum_m']} axes={description['axes']} asset_sha256={record['sha256']}",
                    flush=True,
                )

    @unittest.skipUnless(
        os.environ.get("OBS_ENCOUNTER_VIEW_ENVIRONMENT") and os.environ.get("OBS_ENCOUNTER_VIEW_PACKET"),
        "retained encounter overview requires source environment and inspector packet",
    )
    def test_retained_encounter_fits_reconstructed_target_and_vehicle_bounds(self):
        environment_path = Path(os.environ["OBS_ENCOUNTER_VIEW_ENVIRONMENT"])
        packet_path = Path(os.environ["OBS_ENCOUNTER_VIEW_PACKET"])
        environment = json.loads(environment_path.read_text())
        packet = json.loads(packet_path.read_text())
        target = environment["target"]
        self.assertEqual(environment["et"], packet["et"])
        record = next(row for row in self.records if row["body"] == target["name"])
        self.assertEqual(sha256(record["output"]), record["sha256"])
        stage = Usd.Stage.Open(record["output"])
        description = describe_target(stage, str(stage.GetDefaultPrim().GetPath()))
        center = np.asarray(target["state"][:3])
        basis = np.asarray(target["body_to_inertial"])
        vehicle = bounds_corners({"minimum_m": packet["body_bounds_m"][0], "maximum_m": packet["body_bounds_m"][1]})
        world = np.vstack(
            (center + bounds_corners(description) @ basis.T, np.asarray(packet["body_state"][:3]) + vehicle @ np.asarray(packet["body_to_inertial"]).T)
        )
        fov = np.radians(40.0)
        aspect = 1.6
        pose = encounter_pose(description, center, basis, packet, fov, aspect)
        camera = (world - pose["eye"]) @ pose["rotation"]
        depth = -camera[:, 2]
        self.assertTrue((depth > 0).all())
        self.assertLessEqual(
            float(np.max(np.abs(camera[:, :2]) / (depth[:, None] * np.tan(fov / 2) * [aspect, 1.0]))), 1 / pose["metadata"]["frame_margin"] + 1e-5
        )
        print(
            f"Encounter retained geometry target={target['name']} separation_m={pose['metadata']['origin_separation_m']} camera_distance_m={pose['distance_m']} environment_sha256={sha256(environment_path)} packet_sha256={sha256(packet_path)} metadata={json.dumps(pose['metadata'], sort_keys=True)}",
            flush=True,
        )


class RuntimeTelescopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_focus_and_side_changes_route_outside_source_bound(self):
        tree = ast.parse((STUDY / "src/observatory/runtime.py").read_text())
        runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
        methods = [
            node
            for node in runtime.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ("set_focus", "body_scale_view", "camera_presets", "set_preset", "cancel_transition", "encounter_camera_pose", "transition_duration", "transition_start_pose")
        ]
        namespace = {
            "__name__": "observatory.runtime_fixture",
            "__package__": "observatory",
            "FRAMING_TARGETS": framing_targets(),
            "np": np,
            "asyncio": asyncio,
            "time": time,
            "knob": knob,
            "math": __import__("math"),
            "unit": unit,
            "look_rotation": look_rotation,
            "PendingAction": PendingAction,
            "CameraOrientation": CameraOrientation,
        }
        stub = ast.ClassDef(name="Runtime", bases=[], keywords=[], body=methods, decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[stub], type_ignores=[])), str(STUDY / "src/observatory/runtime.py"), "exec"), namespace)
        r = namespace["Runtime"]()
        r.focus = "Sun"
        # body-scale views leave the star exposure for daylight; the stub records the mode switch the routing does not depend on
        r.exposure_mode = "dark_sky"

        def set_exposure(mode, *args):
            r.exposure_mode = mode
            return {"seconds": 1 / 200.0, "focus_distance_au": 1.0, "linear_scale": 1.0}

        r.set_exposure = set_exposure
        r.config = {"presets": ["body"], "physical_constants": {"au_m": 1.5e11}}
        names = ("Sun", "JWST")
        center = np.array([1.5e11, 0.0, 0.0])
        states = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [*center, 0.0, 30000.0, 0.0]])
        r.ref = SimpleNamespace(
            indices=dict(zip(names, range(len(names)), strict=False)),
            crafts={"JWST": {}},
            radii=np.array([[7e8] * 3, [0.01] * 3]),
            bodies=[{"name": "Sun", "spice_id": "10"}, {"name": "JWST"}],
        )
        r.targets = lambda: [*names, "VERITAS"]
        r.snapshot = {"states": states, "active": np.ones(2, dtype=bool), "orientations": {"JWST": np.eye(3)}}
        description = {
            "minimum_m": [-12.0, -3.0, -2.0],
            "maximum_m": [2.0, 4.0, 8.0],
            "axes": {"boresight": [0.0, 0.0, 1.0], "sunward": [1.0, 0.0, 0.0]},
            "geometry_path": "/GeometryAlignment",
        }
        r.telescope_geometry = lambda name: description
        r.terrain = SimpleNamespace(ready=False)
        r.film = None
        r.view = SimpleNamespace(resolution=(2560, 1440))
        r.camera = SimpleNamespace(
            GetHorizontalApertureAttr=lambda: SimpleNamespace(Get=lambda: 36.0), GetFocalLengthAttr=lambda: SimpleNamespace(Get=lambda: 50.0)
        )
        events = []
        r.activity = SimpleNamespace(emit=lambda event, **kwargs: events.append((event, kwargs)))
        r.transition = None
        r.rotation = np.eye(3)
        r.eye = center + np.array([0.0, 0.0, 100.0])
        r.target = center.copy()
        before = states.copy()
        for preset in ("body", *PRESETS):
            result = r.set_focus("JWST", preset=preset)
            self.assertIsInstance(result, PendingAction)
            self.assertEqual(r.preset, "body_inspection" if preset == "body" else preset)
            self.assertGreater(result.details["distance_m"], 1.0)
            tr = r.transition
            bound_center = center + np.array([-5.0, 0.5, 3.0])
            radius = np.linalg.norm(np.array([7.0, 3.5, 5.0]))
            self.assertGreaterEqual(tr["route"].minimum_distance(bound_center), radius)
            self.assertIn("up1", tr)
            r.eye = tr["eye1"].copy()
            r.target = tr["target1"].copy()
            r.rotation = look_rotation(r.eye, r.target, tr["up1"])
            tr["future"].set_result({})
            r.transition = None
        np.testing.assert_array_equal(states, before)
        self.assertEqual(len([event for event, _ in events if event == "camera.telescope_framing"]), len(PRESETS) + 1)
        r.config["presets"].append("sky")
        r.ref.sky_rotation = lambda: np.eye(3)
        for coordinates, expected_tracking in (({}, "registered_boresight"), ({"ra_deg": 90.0, "dec_deg": 0.0}, None)):
            result = r.set_preset("sky", **coordinates)
            self.assertIsInstance(result, PendingAction)
            self.assertEqual(r.sky_tracking, expected_tracking)
            tr = r.transition
            direction = unit(tr["target1"] - tr["eye1"])
            np.testing.assert_allclose(direction, [0.0, 0.0, 1.0] if expected_tracking else [0.0, 1.0, 0.0], atol=2e-6)
            self.assertGreaterEqual(tr["route"].minimum_distance(center + np.array([-5.0, 0.5, 3.0])), np.linalg.norm([7.0, 3.5, 5.0]))
            r.eye = tr["eye1"].copy()
            r.target = tr["target1"].copy()
            tr["future"].set_result({})
            r.transition = None
        np.testing.assert_array_equal(states, before)
        r.snapshot.update(et=0.0, branch="fixture")
        packet = {
            "name": "VERITAS",
            "et": 0.0,
            "environment_branch": "fixture",
            "body_state": (np.r_[center + [120.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).tolist(),
            "body_to_inertial": np.eye(3).tolist(),
            "body_bounds_m": [[-2.0, -3.0, -1.0], [1.0, 4.0, 2.0]],
        }
        r.encounter = SimpleNamespace(target="JWST", packet=packet, target_state=lambda: copy.deepcopy(packet))
        before_focus = len(events)
        action = r.set_focus("VERITAS", preset="inspector_overview")
        self.assertIsInstance(action, PendingAction)
        self.assertTrue(r.encounter_overview_autofit)
        self.assertEqual(action.details["distance_m"], r.encounter_camera_pose()["distance_m"])
        emitted = [event for event, _ in events[before_focus:]]
        self.assertIn("camera.encounter_framing", emitted)
        # a new focus under the daylight camera re-derives the shutter for the body it now looks at
        self.assertEqual(emitted[-1], "camera.daylight_exposure")
        self.assertTrue(set(PRESETS).issubset(r.camera_presets()))
        np.testing.assert_array_equal(states, before)
        r.cancel_transition()


if __name__ == "__main__":
    unittest.main()
