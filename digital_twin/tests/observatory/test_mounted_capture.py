"""Check sourced mounted calibration, held viewport restoration and forward sequence ownership."""

import ast
import asyncio
import contextlib
import copy
import json
import os
import re
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from pxr import Gf, Usd, UsdGeom

from observatory.capture_contract import (
    accepted_inspector,
    camera_sample,
    configuration,
    pin_mounted_calibration,
    prepare_camera_calibration,
    prepare_camera_mount,
    require_same,
    validate_payload_camera,
)
from observatory.common import PendingAction, atomic_json, knob, sha256, utc
from observatory.sequence_grid import frame_indices
from observatory.veritas_asset import author_cameras, author_payload_cameras, camera_engineering

STUDY = Path(__file__).resolve().parents[2]
ATTEMPT = Path(os.environ["OBS_ATTEMPT"]) if os.environ.get("OBS_ATTEMPT") else None
if ATTEMPT is None:
    # the source-backed tests read retained inputs of one attempt; the component suite runner exports its root, a bare run skips them
    raise unittest.SkipTest("OBS_ATTEMPT names the attempt root whose retained inputs these tests read")


def extracted(name, filename, namespace):
    tree = ast.parse((STUDY / "src/observatory" / filename).read_text())
    node = next(row for row in tree.body if isinstance(row, ast.ClassDef) and row.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


def fixture(directory, units=1.0, telephoto=False):
    paths = list((ATTEMPT / "outputs/assets/veritas").glob("*/manifest.json"))
    if telephoto:
        # only a v3 adapter carries the payload telephotos
        paths = [path for path in paths if (json.loads((path.parent / json.loads(path.read_text())["engineering"]).read_text()).get("payload_v3") or {}).get("cameras")]
    if not paths:
        raise RuntimeError("source-backed mounted capture tests require the retained VERITAS adapter manifest")
    manifest_path = sorted(paths)[-1]
    manifest = json.loads(manifest_path.read_text())
    engineering_path = manifest_path.parent / manifest["engineering"]
    if sha256(engineering_path) != manifest["engineering_sha256"]:
        raise ValueError("retained VERITAS engineering identity changed")
    engineering = json.loads(engineering_path.read_text())
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, units)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/World/Inspector")
    position = np.array([1.5e11, 2e10, -1e9])
    origin = position - np.array([1000.0, 2000.0, 3000.0])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    frame = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    transform = np.eye(4)
    transform[:3, :3] = (frame.T @ rotation).T
    transform[3, :3] = (position - origin) @ frame / units
    body.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(*transform.ravel().tolist()))
    cameras = author_cameras(stage, "/World/Inspector", engineering)
    if telephoto:
        cameras += author_payload_cameras(stage, "/World/Inspector", engineering)
    packet = {
        "et": 100.0,
        "environment_branch": "world",
        "branch": "inspector",
        "step_id": 0,
        "status": "running",
        "source": {"engineering_sha256": manifest["engineering_sha256"]},
        "solver_owner": "fixture-owner",
        "body_state": np.r_[position, [0.0, 0.0, 0.0]].tolist(),
        "body_to_inertial": rotation.tolist(),
        "angular_velocity_body_rad_s": [0.0, 0.0, 0.0],
    }
    encounter = SimpleNamespace(
        active=True,
        busy=False,
        packet=packet,
        target="JWST",
        maximum_step_s=0.25,
        receipt={"cameras": cameras, "engineering": {"path": str(engineering_path), "sha256": manifest["engineering_sha256"]}},
    )
    encounter.target_state = lambda: copy.deepcopy(encounter.packet)
    main = UsdGeom.Camera.Define(stage, "/Main")
    op = main.AddTransformOp()
    op.Set(Gf.Matrix4d(1))
    directory = Path(directory)
    (directory / "outputs").mkdir()
    (directory / "outputs/config.json").write_text("{}")
    (directory / "sky.json").write_text("{}")
    runtime = SimpleNamespace(
        root=directory,
        session="fixture",
        stage=stage,
        units=units,
        frame_r=frame,
        origin=origin,
        encounter=encounter,
        snapshot={"et": 100.0, "branch": "world"},
        physics=SimpleNamespace(future=None, mode="dynamics"),
        camera=main,
        camera_op=op,
        eye=position,
        target=position + 1,
        rotation=np.eye(3),
        view=SimpleNamespace(resolution=(800, 600)),
        sky=SimpleNamespace(manifest_path=directory / "sky.json", suspended=False, update=Mock()),
        sky_enhanced=False,
    )
    return runtime, next(path for path in cameras if path.endswith("Telephoto")) if telephoto else cameras[0], engineering


class MountedCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.runtime, self.path, self.engineering = fixture(self.temp.name)

    def test_source_mount_and_optics_follow_accepted_body(self):
        sample = camera_sample(self.runtime, self.path)
        mount = sample["mount"]
        packet = self.runtime.encounter.packet
        expected = np.array(packet["body_state"][:3]) + np.array(packet["body_to_inertial"]) @ mount["position_body_m"]
        np.testing.assert_allclose(sample["eye_eclipj2000_m"], expected, rtol=0, atol=0)
        np.testing.assert_allclose(sample["intrinsics_pixels"], self.engineering["camera"]["intrinsics_pixels"], rtol=1e-6)
        self.assertEqual(sample["resolution"], self.engineering["camera"]["resolution_pixels"])
        self.assertEqual(sample["composite_epoch"]["inspector_step_id"], packet["step_id"])
        self.assertIn("pending", sample["observer_convention"])

    def test_camera_geometry_is_invariant_to_stage_units_and_render_frame(self):
        left = camera_sample(self.runtime, self.path)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            r, path, _ = fixture(directory, 1000.0)
            right = camera_sample(r, path)
        np.testing.assert_allclose(left["eye_eclipj2000_m"], right["eye_eclipj2000_m"], rtol=0, atol=0)
        np.testing.assert_allclose(left["intrinsics_pixels"], right["intrinsics_pixels"], rtol=1e-6)
        np.testing.assert_allclose(left["camera_to_eclipj2000"], right["camera_to_eclipj2000"], rtol=0, atol=0)

    def test_a_payload_telephoto_samples_with_its_own_mount_and_optics(self):
        directory = Path(self.temp.name) / "telephoto"
        directory.mkdir()
        runtime, path, engineering = fixture(directory, telephoto=True)
        view = camera_engineering(engineering, path)["camera"]
        sample = camera_sample(runtime, path)
        self.assertEqual(sample["mount"]["name"], path.rsplit("/", 1)[-1])
        self.assertEqual(sample["resolution"], view["resolution_pixels"])
        self.assertNotEqual(view["focal_length_m"], engineering["camera"]["focal_length_m"])
        packet = runtime.encounter.packet
        expected = np.array(packet["body_state"][:3]) + np.array(packet["body_to_inertial"]) @ view["mounts"][0]["position_body_m"]
        np.testing.assert_allclose(sample["eye_eclipj2000_m"], expected, rtol=0, atol=0)

    def test_unpublished_camera_and_mismatched_epoch_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "published mounted"):
            camera_sample(self.runtime, "/Main")
        self.runtime.encounter.packet["et"] += 1
        with self.assertRaisesRegex(RuntimeError, "epoch and branch"):
            camera_sample(self.runtime, self.path)

    def test_staged_or_pending_physics_is_never_sampled(self):
        self.runtime.encounter.staged_packet = copy.deepcopy(self.runtime.encounter.packet)
        self.runtime.encounter.staged_packet["et"] += 1
        self.runtime.encounter.busy = True
        with self.assertRaisesRegex(RuntimeError, "pending composed"):
            accepted_inspector(self.runtime)
        self.runtime.encounter.busy = False
        self.runtime.physics.future = object()
        with self.assertRaisesRegex(RuntimeError, "pending composed"):
            accepted_inspector(self.runtime)

    def test_pose_and_optics_corruption_are_rejected(self):
        camera = UsdGeom.Camera.Get(self.runtime.stage, self.path)
        camera.GetFocalLengthAttr().Set(camera.GetFocalLengthAttr().Get() * 2)
        with self.assertRaisesRegex(ValueError, "optics differ"):
            camera_sample(self.runtime, self.path)
        camera.GetFocalLengthAttr().Set(self.engineering["camera"]["focal_length_m"] / 0.1)
        camera.GetOrderedXformOps()[0].Set(Gf.Matrix4d(1))
        with self.assertRaisesRegex(ValueError, "pose differs"):
            camera_sample(self.runtime, self.path)

    def test_engineering_hash_and_exposure_changes_are_rejected(self):
        receipt = self.runtime.encounter.receipt
        receipt["engineering"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum"):
            camera_sample(self.runtime, self.path)
        receipt["engineering"]["sha256"] = sha256(receipt["engineering"]["path"])
        UsdGeom.Camera.Get(self.runtime.stage, self.path).GetExposureTimeAttr().Set(1.0)
        with self.assertRaisesRegex(ValueError, "exposure differs"):
            camera_sample(self.runtime, self.path)

    def test_configuration_ignores_body_motion_but_binds_mount_and_source(self):
        settings = SimpleNamespace(get=lambda key: {"spp": 1, "totalSpp": 16} if key == "/rtx/pathtracing" else {})
        with patch.dict("sys.modules", {"carb": SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: settings))}):
            before = configuration(self.runtime, self.path)
            self.runtime.encounter.packet["step_id"] += 1
            require_same(before, configuration(self.runtime, self.path))
            self.assertEqual(before["mounted_camera"]["engineering"]["sha256"], self.runtime.encounter.receipt["engineering"]["sha256"])
            self.assertEqual(before["renderer"]["/rtx/pathtracing"], {"totalSpp": 16})

    def test_payload_camera_rejects_stale_resolution_and_pose(self):
        camera = camera_sample(self.runtime, self.path)
        width, height = camera["resolution"]
        payload = {
            "annotators": {
                name: {"product": {"data": np.broadcast_to(np.zeros((), dtype=np.uint8), (height, width))}}
                for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation")
            }
        }
        params = {
            "renderProductResolution": camera["resolution"],
            "metersPerSceneUnit": camera["meters_per_unit"],
            "cameraViewTransform": np.linalg.inv(camera["matrix_stage_units"]),
        }
        projection = np.eye(4)
        projection[0, 0] = 2 * camera["focal_length_usd"] / camera["horizontal_aperture_usd"]
        projection[1, 1] = 2 * camera["focal_length_usd"] / camera["vertical_aperture_usd"]
        params.update(
            cameraModel="pinhole",
            cameraAperture=[camera["horizontal_aperture_usd"], camera["vertical_aperture_usd"]],
            cameraApertureOffset=np.zeros(2),
            cameraFocalLength=camera["focal_length_usd"],
            cameraProjection=projection,
        )
        payload["annotators"]["CameraParams"] = {"product": params}
        validate_payload_camera(payload, camera)
        params["cameraViewTransform"] = np.eye(4)
        with self.assertRaisesRegex(ValueError, "view transform"):
            validate_payload_camera(payload, camera)
        params["renderProductResolution"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "resolution"):
            validate_payload_camera(payload, camera)

    def test_explicit_camera_repair_preserves_source_values_without_global_setting_copy(self):
        r = self.runtime
        camera = UsdGeom.Camera.Get(r.stage, self.path)
        camera.GetExposureFStopAttr().Set(16.0)
        camera.CreateExposureResponsivityAttr(1.102670908)
        apply = Mock()
        with Usd.EditContext(r.stage, r.stage.GetSessionLayer()):
            receipt = prepare_camera_calibration(r.stage, self.path, self.engineering, apply)
        apply.assert_called_once_with(camera.GetPrim(), synch_carb_settings=False, stage=r.stage)
        self.assertEqual(camera.GetExposureFStopAttr().Get(), self.engineering["camera"]["resolved"]["f_number"])
        self.assertEqual(camera.GetExposureResponsivityAttr().Get(), 1.0)
        self.assertTrue(camera.GetProjectionAttr().HasAuthoredValue())
        self.assertFalse(camera.GetPrim().GetAttribute("omni:rtx:autoExposure:enabled").Get())
        self.assertTrue(receipt["changed_fields"])
        self.assertEqual(receipt["before"]["exposure:fStop"]["value"], 16.0)
        camera_sample(r, self.path)
        with Usd.EditContext(r.stage, r.stage.GetSessionLayer()):
            second = prepare_camera_calibration(r.stage, self.path, self.engineering, Mock())
        self.assertFalse(second["changed_fields"])

    def test_camera_repair_failure_rolls_back_only_its_edit_layer(self):
        r = self.runtime
        before = r.stage.GetRootLayer().ExportToString()
        session = r.stage.GetSessionLayer().ExportToString()

        def failed(prim, **kwargs):
            prim.CreateAttribute("repair:temporary", __import__("pxr", fromlist=["Sdf"]).Sdf.ValueTypeNames.Bool).Set(True)
            raise RuntimeError("schema initialization failed")

        with Usd.EditContext(r.stage, r.stage.GetSessionLayer()), self.assertRaisesRegex(RuntimeError, "schema initialization failed"):
            prepare_camera_calibration(r.stage, self.path, self.engineering, failed)
        self.assertEqual(r.stage.GetRootLayer().ExportToString(), before)
        self.assertFalse(r.stage.GetSessionLayer().GetPrimAtPath(self.path))
        self.assertFalse(r.stage.GetPrimAtPath(self.path).GetAttribute("repair:temporary"))

    def test_camera_repair_failure_restores_existing_session_camera_spec(self):
        r = self.runtime
        with Usd.EditContext(r.stage, r.stage.GetSessionLayer()):
            camera = UsdGeom.Camera.Get(r.stage, self.path)
            camera.CreateExposureFStopAttr(16.0)
            before = r.stage.GetSessionLayer().ExportToString()

            def failed(prim, **kwargs):
                UsdGeom.Camera(prim).CreateExposureFStopAttr(32.0)
                raise RuntimeError("schema initialization failed")

            with self.assertRaisesRegex(RuntimeError, "schema initialization failed"):
                prepare_camera_calibration(r.stage, self.path, self.engineering, failed)
        self.assertEqual(r.stage.GetSessionLayer().ExportToString(), before)
        self.assertEqual(camera.GetExposureFStopAttr().Get(), 16.0)

    def test_sky_raster_uses_mounted_pose_and_both_physical_apertures(self):
        r = self.runtime
        sample = camera_sample(r, self.path)
        calls = []
        r.ref = SimpleNamespace(sky_rotation=lambda: np.eye(3))
        r.snapshot["clock"] = {"jd_tdb": 2451545.0}
        wp = SimpleNamespace(
            float64=float,
            vec3d=lambda *v: np.array(v),
            mat33d=lambda v: np.array(v).reshape(3, 3),
            launch=lambda kernel, **kw: calls.append((kernel, kw)),
            synchronize_device=Mock(),
            synchronize_stream=Mock(),
            ScopedStream=lambda stream: contextlib.nullcontext(),
            empty=lambda *a, **k: SimpleNamespace(ptr=1),
            float32=float,
        )
        kind = extracted(
            "AstronomicalSky",
            "sky.py",
            {
                "np": np,
                "time": time,
                "knob": knob,
                "wp": wp,
                "clear_sky": "clear",
                "raster_stars": "stars",
                "ui": SimpleNamespace(TextureFormat=SimpleNamespace(RGBA32_SFLOAT="float")),
            },
        )
        sky = kind.__new__(kind)
        sky.runtime = r
        sky.suspended = False
        sky.resolution = None
        sky.last_identity = None
        sky.constants = {"au_m": 1.0, "au_light_time_jyear": 0.0, "j2000_jd": 2451545.0, "jyear_days": 365.25, "j2000_year": 2000.0}
        sky.device = "mock"
        sky.stream = "fixture-stream"
        sky.rows = 0
        sky.parameters = sky.flux = None
        sky.provider = SimpleNamespace(set_bytes_data_from_gpu=Mock())
        sky.name = "fixture"
        sky.settings = SimpleNamespace(set=Mock())
        sky.updated = 0
        sky.update(camera_sample=sample)
        inputs = calls[-1][1]["inputs"]
        np.testing.assert_array_equal(inputs[3], sample["eye_eclipj2000_m"])
        np.testing.assert_array_equal(inputs[5], np.array(sample["camera_to_eclipj2000"]).T)
        self.assertEqual(inputs[7], sample["vertical_aperture_usd"] / sample["focal_length_usd"] / 2)
        self.assertEqual(tuple(inputs[8:10]), tuple(sample["resolution"]))

    def test_viewport_binding_restores_camera_resolution_sky_and_lock(self):
        r = self.runtime

        class View:
            camera_path = "/Main"
            resolution_scale = 0.5
            fill_frame = True
            full_resolution = (1600, 1200)

            @property
            def resolution(self):
                return tuple(int(v * self.resolution_scale) for v in self.full_resolution)

            @resolution.setter
            def resolution(self, value):
                self.full_resolution = tuple(value)

            def get_render_product_path(self):
                return "/Render/Existing"

        r.view = View()
        r.activity = SimpleNamespace(emit=Mock())
        kind = extracted("ScientificRecorder", "recorder.py", {"np": np, "__name__": "observatory.recorder_fixture", "__package__": "observatory"})
        recorder = kind.__new__(kind)
        recorder.runtime = r
        sample = camera_sample(r, self.path)
        recorder.bind_camera(sample)
        self.assertEqual(r.view.camera_path, self.path)
        self.assertEqual(r.view.resolution, tuple(sample["resolution"]))
        self.assertTrue(r.stage.GetPrimAtPath(self.path).GetAttribute("omni:kit:cameraLock").Get())
        recorder.restore_camera()
        self.assertEqual(r.view.camera_path, "/Main")
        self.assertEqual(r.view.resolution, (800, 600))
        self.assertTrue(r.view.fill_frame)
        self.assertTrue(r.stage.GetSessionLayer().GetAttributeAtPath(self.path + ".omni:kit:cameraLock").default)
        r.sky.update.assert_called_with(force=True)

    def test_rebinding_the_bound_sensor_writes_no_resolution_and_restores_the_operator_view_once(self):
        """A sequence keeps the viewport bound between frames: the second bind of the same sensor must not reallocate the render targets, and the single restore returns the operator view."""
        r = self.runtime
        writes = []

        class View:
            camera_path = "/Main"
            resolution_scale = 0.5
            fill_frame = True
            full_resolution = (1600, 1200)

            @property
            def resolution(self):
                return tuple(int(v * self.resolution_scale) for v in self.full_resolution)

            @resolution.setter
            def resolution(self, value):
                writes.append(tuple(value))
                self.full_resolution = tuple(value)

            def get_render_product_path(self):
                return "/Render/Existing"

        r.view = View()
        r.activity = SimpleNamespace(emit=Mock())
        kind = extracted("ScientificRecorder", "recorder.py", {"np": np, "__name__": "observatory.recorder_fixture", "__package__": "observatory"})
        recorder = kind.__new__(kind)
        recorder.runtime = r
        sample = camera_sample(r, self.path)
        recorder.bind_camera(sample)
        self.assertEqual(writes, [tuple(sample["resolution"])])
        saved = recorder.viewport_restore
        recorder.bind_camera(camera_sample(r, self.path))
        self.assertEqual(writes, [tuple(sample["resolution"])])
        self.assertIs(recorder.viewport_restore, saved)
        self.assertEqual(r.view.camera_path, self.path)
        # a drifted resolution on the still-bound sensor is written back in place, never through a restore and a second full bind
        r.view.full_resolution = (2560, 1440)
        recorder.bind_camera(camera_sample(r, self.path))
        self.assertEqual(writes, [tuple(sample["resolution"]), tuple(sample["resolution"])])
        self.assertIs(recorder.viewport_restore, saved)
        self.assertEqual(r.view.camera_path, self.path)
        recorder.restore_camera()
        self.assertEqual(writes, [tuple(sample["resolution"]), tuple(sample["resolution"]), (1600, 1200)])
        self.assertEqual(r.view.camera_path, "/Main")
        self.assertIsNone(recorder.viewport_restore)

    def test_mount_pin_survives_stale_outgoing_viewport_transform_write(self):
        r = self.runtime
        path = self.path
        sample = camera_sample(r, path)
        camera = UsdGeom.Camera.Get(r.stage, path)

        class View:
            _camera_path = "/Main"
            resolution_scale = 1.0
            fill_frame = True
            full_resolution = (800, 600)

            @property
            def camera_path(self):
                return self._camera_path

            @camera_path.setter
            def camera_path(self, value):
                previous = self._camera_path
                self._camera_path = value
                if previous == path:
                    with Usd.EditContext(r.stage, r.stage.GetRootLayer()):
                        camera.GetOrderedXformOps()[0].Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(6000.0, -300.0, 1500.0)))

            @property
            def resolution(self):
                return tuple(int(v * self.resolution_scale) for v in self.full_resolution)

            @resolution.setter
            def resolution(self, value):
                self.full_resolution = tuple(value)

            def get_render_product_path(self):
                return "/Render/Existing"

        r.view = View()
        r.activity = SimpleNamespace(emit=Mock())
        kind = extracted("ScientificRecorder", "recorder.py", {"np": np, "__name__": "observatory.recorder_fixture", "__package__": "observatory"})
        recorder = kind.__new__(kind)
        recorder.runtime = r
        for capture in range(2):
            recorder.bind_camera(sample)
            recorder.restore_camera()
            require_same(sample, camera_sample(r, path))
            self.assertTrue(camera.GetPrim().GetAttribute("omni:kit:cameraLock").Get())
            self.assertEqual(r.view.camera_path, "/Main")
        self.assertNotEqual(
            r.stage.GetRootLayer().GetAttributeAtPath(path + ".xformOp:transform").default,
            r.stage.GetSessionLayer().GetAttributeAtPath(path + ".xformOp:transform").default,
        )

    def test_mount_corruption_requires_explicit_source_restoration(self):
        r = self.runtime
        camera = UsdGeom.Camera.Get(r.stage, self.path)
        sample = camera_sample(r, self.path)
        camera.GetOrderedXformOps()[0].Set(Gf.Matrix4d(1))
        root = r.stage.GetRootLayer().ExportToString()
        session = r.stage.GetSessionLayer().ExportToString()
        with self.assertRaisesRegex(ValueError, "pose differs"):
            pin_mounted_calibration(r, sample)
        self.assertEqual(r.stage.GetSessionLayer().ExportToString(), session)
        with Usd.EditContext(r.stage, r.stage.GetSessionLayer()):
            receipt = prepare_camera_mount(r.stage, self.path, self.engineering)
        self.assertNotEqual(receipt["before"], receipt["after"])
        require_same(sample, camera_sample(r, self.path))
        self.assertEqual(r.stage.GetRootLayer().ExportToString(), root)
        self.assertTrue(camera.GetPrim().GetAttribute("omni:kit:cameraLock").Get())

    def test_invalid_source_mount_never_changes_scene(self):
        r = self.runtime
        engineering = copy.deepcopy(self.engineering)
        engineering["camera"]["mounts"][0]["camera_to_body_rotation"][0][0] = float("nan")
        before = r.stage.GetRootLayer().ExportToString()
        with self.assertRaisesRegex(ValueError, "finite and rigid"):
            prepare_camera_mount(r.stage, self.path, engineering)
        self.assertEqual(r.stage.GetRootLayer().ExportToString(), before)

    def test_first_viewport_activation_cannot_migrate_global_exposure_into_sensor(self):
        r = self.runtime
        path = self.path
        sample = camera_sample(r, path)
        camera = UsdGeom.Camera.Get(r.stage, path)

        class View:
            _camera_path = "/Main"
            resolution_scale = 1.0
            fill_frame = True
            full_resolution = (800, 600)

            @property
            def camera_path(self):
                return self._camera_path

            @camera_path.setter
            def camera_path(self, value):
                self._camera_path = value
                if value == path:
                    with Usd.EditContext(r.stage, r.stage.GetRootLayer()):
                        camera.GetExposureFStopAttr().Set(16.0)

            @property
            def resolution(self):
                return tuple(int(v * self.resolution_scale) for v in self.full_resolution)

            @resolution.setter
            def resolution(self, value):
                self.full_resolution = tuple(value)

            def get_render_product_path(self):
                return "/Render/Existing"

        r.view = View()
        r.activity = SimpleNamespace(emit=Mock())
        kind = extracted("ScientificRecorder", "recorder.py", {"np": np, "__name__": "observatory.recorder_fixture", "__package__": "observatory"})
        recorder = kind.__new__(kind)
        recorder.runtime = r
        for capture in range(2):
            recorder.bind_camera(sample)
            require_same(sample, camera_sample(r, path))
            self.assertEqual(camera.GetExposureFStopAttr().Get(), self.engineering["camera"]["resolved"]["f_number"])
            recorder.restore_camera()
            require_same(sample, camera_sample(r, path))
            self.assertEqual(r.view.camera_path, "/Main")
            self.assertEqual(r.view.resolution, (800, 600))
            self.assertTrue(r.view.fill_frame)
        self.assertEqual(r.stage.GetRootLayer().GetAttributeAtPath(path + ".exposure:fStop").default, 16.0)
        self.assertEqual(r.stage.GetSessionLayer().GetAttributeAtPath(path + ".exposure:fStop").default, sample["exposure_fstop"])
        self.assertEqual(recorder.camera_calibration_preparation["status"], "verified existing session calibration")
        receipts = list((r.root / "outputs/scientific" / r.session / "calibration").glob("*.json"))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(json.loads(receipts[0].read_text())["settings_sync"], False)

    def test_pin_never_repairs_preexisting_mismatched_calibration(self):
        r = self.runtime
        sample = camera_sample(r, self.path)
        UsdGeom.Camera.Get(r.stage, self.path).GetExposureFStopAttr().Set(16.0)
        before = r.stage.GetSessionLayer().ExportToString()
        with self.assertRaisesRegex(ValueError, "exposure differs"):
            pin_mounted_calibration(r, sample)
        self.assertEqual(r.stage.GetSessionLayer().ExportToString(), before)
        self.assertFalse((r.root / "outputs/scientific").exists())

    def test_pin_readback_failure_rolls_back_the_session_camera(self):
        r = self.runtime
        sample = camera_sample(r, self.path)
        before = r.stage.GetSessionLayer().ExportToString()
        root = r.stage.GetRootLayer().ExportToString()
        with (
            patch("observatory.capture_contract.camera_sample", side_effect=[sample, {**sample, "exposure_fstop": 16.0}]),
            self.assertRaisesRegex(ValueError, "configuration changed"),
        ):
            pin_mounted_calibration(r, sample)
        self.assertFalse(r.stage.GetSessionLayer().GetPrimAtPath(self.path))
        self.assertEqual(r.stage.GetRootLayer().ExportToString(), root)
        self.assertFalse((r.root / "outputs/scientific").exists())


class OperatorCameraOwnershipTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((STUDY / "src/observatory/runtime.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in ("operator_model_ready", "write_camera")]
        self.writes = []
        self.flags = {}
        self.manipulator = SimpleNamespace()
        m = self.manipulator
        m._UsdCameraManipulator__prim_path = "/Sensor"
        m._UsdCameraManipulator__usd_context_name = ""
        m.model = SimpleNamespace(
            get_as_ints=lambda n: self.flags.get(n, []),
            get_as_floats=lambda n: [],
            set_floats=lambda n, v: self.writes.append((n, str(m._UsdCameraManipulator__prim_path))),
        )
        m._restart_undoable_commands = Mock()

        def bind(context, path):
            m._UsdCameraManipulator__prim_path = path
            m._UsdCameraManipulator__usd_context_name = context

        m._set_context = Mock(side_effect=bind)
        window = SimpleNamespace(_find_viewport_layer=lambda *a: SimpleNamespace(layer=SimpleNamespace(manipulator=m)))
        namespace = {
            "np": np,
            "Gf": Gf,
            "Sdf": __import__("pxr", fromlist=["Sdf"]).Sdf,
            "get_active_viewport_window": lambda: window,
            "set_changed": lambda a, v: a.Set(v),
            "__package__": "observatory",
        }
        exec(compile(ast.Module(body=[node], type_ignores=[]), "runtime.py", "exec"), namespace)
        self.r = namespace["Runtime"]()
        r = self.r
        r.stage = Usd.Stage.CreateInMemory()
        r.camera = UsdGeom.Camera.Define(r.stage, "/Main")
        r.camera_op = r.camera.AddTransformOp()
        r.camera_op.Set(Gf.Matrix4d(1))
        r.view = SimpleNamespace(camera_path="/Main", usd_context_name="")
        r.camera_owned = True
        r.activity = SimpleNamespace(emit=Mock())
        r.camera_adapter = SimpleNamespace(pending={}, before_rebase=Mock())
        r.ensure_camera_adapter = lambda m: r.camera_adapter
        self.matrix = Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(1, 2, 3))

    def test_stale_sensor_context_is_rebound_before_operator_model_writes(self):
        r = self.r
        r.write_camera(self.matrix, np.array([0.0, 0.0, -10.0]), np.zeros(3))
        self.assertTrue(self.writes)
        self.assertTrue(all(path == "/Main" for name, path in self.writes))
        self.assertEqual(r.camera_op.Get(), self.matrix)
        self.manipulator._restart_undoable_commands.assert_called_once()
        r.activity.emit.assert_called_once()

    def test_active_or_pending_sensor_context_never_receives_operator_matrix(self):
        r = self.r
        for active, pending in ((True, False), (False, True)):
            self.flags["interaction_active"] = [int(active)]
            r.camera_adapter.pending = {"query": True} if pending else {}
            r.write_camera(self.matrix, np.array([0.0, 0.0, -10.0]), np.array([20.0, 30.0, 40.0]))
            self.assertFalse(self.writes)
            self.manipulator._set_context.assert_not_called()
            self.assertEqual(r.camera_op.Get(), self.matrix)
            r.camera_adapter.before_rebase.assert_not_called()

    def test_selected_sensor_never_receives_operator_model_updates(self):
        self.r.view.camera_path = "/Sensor"
        self.r.write_camera(self.matrix, np.array([0.0, 0.0, -10.0]), np.array([20.0, 30.0, 40.0]))
        self.assertFalse(self.writes)
        self.manipulator._set_context.assert_not_called()
        self.r.camera_adapter.before_rebase.assert_not_called()

    def test_missing_native_ownership_surface_fails_before_any_write(self):
        delattr(self.manipulator, "_UsdCameraManipulator__prim_path")
        with self.assertRaisesRegex(RuntimeError, "ownership API"):
            self.r.write_camera(self.matrix, np.array([0.0, 0.0, -10.0]), np.zeros(3))
        self.assertFalse(self.writes)
        self.assertEqual(self.r.camera_op.Get(), Gf.Matrix4d(1))


class EncounterSequenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self.temp.cleanup)
        self.r, self.path, self.engineering = fixture(self.temp.name)
        self.calls = []
        app = SimpleNamespace(next_update_async=lambda: asyncio.sleep(0))
        namespace = {
            "asyncio": asyncio,
            "copy": copy,
            "json": json,
            "re": re,
            "time": time,
            "uuid": uuid,
            "Path": Path,
            "np": np,
            "knob": knob,
            "utc": utc,
            "PendingAction": PendingAction,
            "accepted_inspector": accepted_inspector,
            "camera_sample": camera_sample,
            "configuration": lambda *a: {},
            "require_same": require_same,
            "atomic_json": atomic_json,
            "sha256": sha256,
            "verify_frames": lambda record: None,
            "omni": SimpleNamespace(kit=SimpleNamespace(app=SimpleNamespace(get_app=lambda: app))),
        }
        kind = extracted("RecordingSequence", "recording_sequence.py", namespace)
        self.sequence = kind(self.r)
        self.sequence.record = {}

        async def action(name, **params):
            self.calls.append((name, params))
            self.r.snapshot["et"] += params["seconds"]
            self.r.encounter.packet["et"] = self.r.snapshot["et"]
            self.r.encounter.packet["step_id"] += 1

        self.sequence.action = action
        self.sequence.record["encounter_identity"] = self.sequence.require_encounter()

    async def test_forward_sampling_dispatches_one_chained_step_per_cadence(self):
        # the runtime chains the sub-steps inside one worker exchange, so the recorder asks for the whole cadence at once
        self.r.playing = True
        self.assertTrue(await self.sequence.advance_encounter(100.8))
        self.assertEqual([name for name, _ in self.calls], ["step"])
        self.assertAlmostEqual(self.calls[0][1]["seconds"], 0.8)
        self.assertEqual(self.r.snapshot["et"], 100.8)
        self.assertTrue(self.r.playing)
        self.assertEqual(self.r.encounter.packet["branch"], "inspector")

    async def test_forward_sampling_dispatches_only_bounded_steps_when_chaining_is_off(self):
        with patch.dict(os.environ, {"OBS_ENCOUNTER_CHAIN_STEPS": "0"}):
            self.assertTrue(await self.sequence.advance_encounter(100.8))
        self.assertGreater(len(self.calls), 1)
        self.assertTrue(all(name == "step" and 0 < params["seconds"] <= self.r.encounter.maximum_step_s for name, params in self.calls))
        self.assertEqual(self.r.snapshot["et"], 100.8)

    async def test_resume_rejects_rewind_without_mutation(self):
        with self.assertRaisesRegex(ValueError, "cannot rewind"):
            await self.sequence.advance_encounter(99.0)
        self.assertFalse(self.calls)
        self.assertEqual(self.r.snapshot["et"], 100.0)

    async def test_completed_encounter_records_terminal_proof_but_manual_stop_does_not(self):
        self.sequence.record.update(id="fixture", frames=[])
        self.r.activity = SimpleNamespace(emit=Mock())
        self.r.encounter.packet["status"] = "complete"
        self.assertFalse(await self.sequence.advance_encounter(101.0))
        completion = self.sequence.record.pop("completion")
        self.assertEqual(completion["reason"], "encounter_complete")
        self.assertEqual(completion["packet"], self.r.encounter.packet)
        self.r.encounter.packet["status"] = "running"
        self.assertEqual(completion["packet"]["status"], "complete")
        self.sequence.stop_requested = True
        self.assertFalse(await self.sequence.advance_encounter(101.0))
        self.assertNotIn("completion", self.sequence.record)
        self.assertFalse(self.calls)

    async def test_branch_change_or_terminal_encounter_stops_without_retry(self):
        self.r.encounter.packet["branch"] = "other"
        with self.assertRaisesRegex(RuntimeError, "branch changed"):
            await self.sequence.advance_encounter(101.0)
        self.r.encounter.packet["branch"] = "inspector"
        self.r.encounter.packet["status"] = "aborted"
        with self.assertRaisesRegex(RuntimeError, "terminal safety"):
            await self.sequence.advance_encounter(101.0)
        self.assertFalse(self.calls)

    async def test_start_from_play_preserves_intent_and_acquires_hold(self):
        r = self.r
        r.playing = True
        r.recorder = SimpleNamespace(busy=False)
        r.transition = r.tour = r.flyover = r.calendar_task = None
        r.session = "fixture"
        r.identity = lambda: {"source_sha256": "source"}
        r.acquire_transport_hold = Mock(return_value="hold")
        r.release_transport_hold = Mock()
        coroutines = []

        def track(coro, label):
            coroutines.append(coro)
            return SimpleNamespace(done=lambda: False)

        r.track_task = track
        result = self.sequence.start(frames=2, step_seconds=1.0, camera_path=self.path, sampling="encounter")
        self.assertTrue(r.playing)
        self.assertTrue(r.recorder.busy)
        r.acquire_transport_hold.assert_called_once()
        self.assertEqual(result.details["frames"], 2)
        coroutines[0].close()

    async def test_scheduling_failure_releases_hold_and_busy(self):
        r = self.r
        r.playing = True
        r.recorder = SimpleNamespace(busy=False)
        r.transition = r.tour = r.flyover = r.calendar_task = None
        r.session = "fixture"
        r.identity = lambda: {"source_sha256": "source"}
        r.acquire_transport_hold = Mock(return_value="hold")
        r.release_transport_hold = Mock()
        r.track_task = Mock(side_effect=RuntimeError("scheduler failure"))
        with self.assertRaisesRegex(RuntimeError, "scheduler failure"):
            self.sequence.start(frames=2, step_seconds=1.0, camera_path=self.path, sampling="encounter")
        self.assertFalse(r.recorder.busy)
        self.assertTrue(r.playing)
        r.release_transport_hold.assert_called_once_with("hold")

    def full_runtime(self):
        r = self.r
        r.playing = True
        r.transition = r.tour = r.flyover = r.calendar_task = None
        r.session = "fixture"
        r.identity = lambda: {"source_sha256": "source"}
        r.snapshot["clock"] = {"et": r.snapshot["et"]}
        r.acquire_transport_hold = Mock(return_value="sequence-hold")
        r.release_transport_hold = Mock()
        r.track_task = lambda coro, label: asyncio.create_task(coro)
        r.activity = SimpleNamespace(emit=Mock(), progress=Mock())
        r.recorder = SimpleNamespace(busy=False, settle_physics=AsyncMock(), release=AsyncMock(), restore_camera=Mock(), writer=object(), product="/Render/Existing", discard_idle_writer=Mock(return_value=False))
        self.sequence.settle = AsyncMock(return_value=True)
        self.samples = []

        async def capture(**params):
            self.samples.append((r.snapshot["et"], r.encounter.packet["et"], id(r.recorder.writer)))
            directory = r.root / f"frame-{len(self.samples)}"
            directory.mkdir()
            atomic_json(directory / "state.json", {"snapshot": r.snapshot, "camera": camera_sample(r, self.path)})
            atomic_json(directory / "manifest.json", {"files": []})
            r.capture_hold = None
            return {"directory": str(directory), "manifest": str(directory / "manifest.json")}

        r.recorder.capture = capture
        return r

    async def test_complete_sequence_uses_coherent_epochs_and_persistent_writer(self):
        r = self.full_runtime()
        self.sequence.start(frames=3, step_seconds=0.5, camera_path=self.path, sampling="encounter")
        result = await self.sequence.future
        self.assertEqual(result["frames_written"], 3)
        self.assertEqual([row[0] for row in self.samples], [100.0, 100.5, 101.0])
        self.assertTrue(all(row[0] == row[1] for row in self.samples))
        self.assertEqual(len({row[2] for row in self.samples}), 1)
        self.assertTrue(r.playing)
        self.assertFalse(r.recorder.busy)
        self.assertEqual(self.sequence.record["status"], "completed")
        r.release_transport_hold.assert_called_once_with("sequence-hold")
        r.recorder.release.assert_awaited_once()

    async def test_stop_finishes_current_frame_and_retains_it(self):
        r = self.full_runtime()
        capture = r.recorder.capture

        async def stopping(**params):
            result = await capture(**params)
            self.sequence.stop("fixture operator stop")
            return result

        r.recorder.capture = stopping
        self.sequence.start(frames=3, step_seconds=0.5, camera_path=self.path, sampling="encounter")
        result = await self.sequence.future
        self.assertEqual(result["frames_written"], 1)
        self.assertEqual(self.sequence.record["status"], "stopped")
        self.assertFalse(self.calls)
        self.assertTrue(r.playing)

    async def test_capture_window_photographs_only_survey_frames_facing_the_target(self):
        r = self.full_runtime()
        script = {100.0: ("approach", False), 100.5: ("survey", True), 101.0: ("survey", False), 101.5: ("survey", True), 102.0: ("retreat", False)}
        step = self.sequence.action

        def apply():
            phase, facing = script[round(r.snapshot["et"], 6)]
            r.encounter.packet["phase"] = phase
            r.encounter.packet.setdefault("safety", {})["camera_target_center_in_frame"] = facing

        async def scripted(name, **params):
            await step(name, **params)
            apply()

        apply()
        self.sequence.action = scripted
        self.sequence.start(frames=6, step_seconds=0.5, camera_path=self.path, sampling="encounter", capture_phases=["survey"], require_target_in_frame=True)
        result = await self.sequence.future
        record = self.sequence.record
        self.assertEqual(result["frames_written"], 2)
        self.assertEqual([row[0] for row in self.samples], [100.5, 101.5])
        self.assertEqual([row["index"] for row in record["skipped"]], [0, 2])
        self.assertEqual(record["completion"]["reason"], "capture_window_closed")
        self.assertEqual((record["completion"]["frames"], record["completion"]["packet"]["phase"]), (2, "retreat"))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["next_index"], 4)
        self.assertEqual(frame_indices(record), [1, 3])
        with self.assertRaisesRegex(ValueError, "requires encounter sampling"):
            self.sequence.start(frames=2, step_seconds=0.5, capture_phases=["survey"])

    async def test_failed_render_propagates_and_releases_without_next_step(self):
        r = self.full_runtime()
        r.recorder.capture = AsyncMock(side_effect=RuntimeError("fixture render failure"))
        self.sequence.start(frames=3, step_seconds=0.5, camera_path=self.path, sampling="encounter")
        with self.assertRaisesRegex(RuntimeError, "render failure"):
            await self.sequence.future
        self.assertEqual(self.sequence.record["status"], "failed")
        self.assertFalse(self.calls)
        self.assertFalse(r.recorder.busy)
        self.assertIsNone(r.capture_hold)
        r.release_transport_hold.assert_called_once()


if __name__ == "__main__":
    unittest.main()
