"""Verify truthful camera feedback using retained source engineering and real USD mounts."""

import ast
import copy
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pxr import Gf, UsdGeom
from test_mounted_capture import fixture

from observatory.capture_contract import camera_sample, prepare_camera_mount
from observatory.capture_status import camera_check_status
from observatory.presentation import encounter_status


def framing_targets():
    """The runtime's framing target table read from its source, since importing runtime.py needs Kit."""
    tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
    node = next(item for item in tree.body if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", None) == "FRAMING_TARGETS")
    return ast.literal_eval(node.value)

class CameraCheckStatusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.r, self.path, self.engineering = fixture(self.temp.name)
        self.r.encounter.packet.update(
            phase="survey",
            resources={"propellant_kg": 1.0, "battery_fraction": 1.0},
            safety={
                "camera_valid": True,
                "camera_sun_safe": True,
                "camera_target_center_in_frame": True,
                "surface_clearance_bound_m": 25.0,
                "relative_speed_m_s": 0.02,
            },
        )

    def value(self, path=None):
        return camera_check_status(self.r)["cameras"][path or self.path]

    def corrupt_mount(self, path=None):
        camera = UsdGeom.Camera.Get(self.r.stage, path or self.path)
        matrix = Gf.Matrix4d(camera.GetLocalTransformation())
        matrix.SetTranslateOnly(Gf.Vec3d(1.0, 2.0, 3.0))
        camera.GetOrderedXformOps()[0].Set(matrix)

    def text(self):
        return encounter_status(self.r.encounter.packet, self.r.snapshot["et"], False, camera_check_status(self.r))

    def test_pointing_eligibility_does_not_claim_unchecked_calibration(self):
        self.assertEqual(self.value()["status"], "not_checked")
        self.assertIn("Modeled pointing eligible", self.text())
        self.assertIn("not checked", self.text())
        self.assertNotIn("Camera valid", self.text())
        self.assertFalse(camera_check_status(self.r)["continuously_monitored"])

    def test_mount_failure_remains_visible_despite_eligible_pointing(self):
        physical = copy.deepcopy(self.r.encounter.packet)
        snapshot = copy.deepcopy(self.r.snapshot)
        self.corrupt_mount()
        usd = self.r.stage.GetRootLayer().ExportToString()
        with self.assertRaisesRegex(ValueError, "pose differs"):
            camera_sample(self.r, self.path)
        status = self.value()
        self.assertEqual(status["status"], "last_check_failed")
        self.assertTrue(status["same_physical_state"])
        self.assertIn("pose differs", status["last_integrity_check"]["error"]["message"])
        self.assertIn("last check failed", self.text())
        self.assertIn("Modeled pointing eligible", self.text())
        self.assertEqual(self.r.encounter.packet, physical)
        self.assertEqual(self.r.snapshot, snapshot)
        self.assertEqual(self.r.stage.GetRootLayer().ExportToString(), usd)
        self.assertEqual(json.loads(json.dumps(camera_check_status(self.r)))["cameras"][self.path]["last_integrity_check"], status["last_integrity_check"])

    def test_pending_world_does_not_erase_integrity_failure(self):
        self.corrupt_mount()
        with self.assertRaises(ValueError):
            camera_sample(self.r, self.path)
        failed = copy.deepcopy(self.value()["last_integrity_check"])
        self.r.physics.future = object()
        with self.assertRaisesRegex(RuntimeError, "pending"):
            camera_sample(self.r, self.path)
        status = self.value()
        self.assertEqual(status["last_integrity_check"], failed)
        self.assertEqual(status["last_attempt"]["outcome"], "unavailable")
        self.assertIn("latest attempt unavailable", self.text())
        self.assertIn("last check failed", self.text())

    def test_new_explicit_check_replaces_only_the_same_camera_failure(self):
        other = self.r.encounter.receipt["cameras"][1]
        for path in (self.path, other):
            self.corrupt_mount(path)
            with self.assertRaises(ValueError):
                camera_sample(self.r, path)
        prepare_camera_mount(self.r.stage, self.path, self.engineering)
        first = camera_sample(self.r, self.path)
        second = camera_sample(self.r, self.path)
        self.assertEqual(first, second)
        self.assertEqual(self.value()["status"], "last_check_passed")
        self.assertEqual(self.value(other)["status"], "last_check_failed")
        self.assertIn("point-in-time", self.text())

    def test_changed_epoch_and_branch_are_explicitly_historical(self):
        camera_sample(self.r, self.path)
        self.r.encounter.packet["step_id"] += 1
        self.r.encounter.packet["et"] += 1
        self.r.snapshot["et"] += 1
        status = self.value()
        self.assertEqual(status["status"], "last_check_passed")
        self.assertFalse(status["same_physical_state"])
        self.assertIn("earlier physical state", self.text())
        self.r.encounter.packet["branch"] = "new-branch"
        self.assertEqual(self.value()["status"], "historical")
        self.assertFalse(self.value()["identity_matches"])
        self.assertIn("historical identity", self.text())

    def test_retained_pass_is_never_presented_as_continuous_monitoring(self):
        camera_sample(self.r, self.path)
        self.corrupt_mount()
        self.assertEqual(self.value()["status"], "last_check_passed")
        self.assertIn("last check passed", self.text())
        self.assertNotIn("Camera valid", self.text())
        self.assertIn("not proof that USD stayed unchanged", camera_check_status(self.r)["qualification"])
        with self.assertRaises(ValueError):
            camera_sample(self.r, self.path)
        self.assertEqual(self.value()["status"], "last_check_failed")

    def test_operator_sample_and_unknown_paths_cannot_clear_or_grow_checks(self):
        self.corrupt_mount()
        with self.assertRaises(ValueError):
            camera_sample(self.r, self.path)
        previous = copy.deepcopy(self.r.mounted_camera_checks)
        camera_sample(self.r)
        with self.assertRaisesRegex(ValueError, "published"):
            camera_sample(self.r, "/Unpublished")
        self.assertEqual(self.r.mounted_camera_checks, previous)

    def test_status_copies_cannot_change_retained_evidence(self):
        camera_sample(self.r, self.path)
        status = camera_check_status(self.r)
        status["cameras"][self.path]["last_integrity_check"]["identity"]["engineering"]["sha256"] = "modified"
        self.assertNotEqual(self.value()["last_integrity_check"]["identity"]["engineering"]["sha256"], "modified")
        self.r.encounter.receipt["engineering"] = {**self.r.encounter.receipt["engineering"], "sha256": "new-source"}
        self.assertEqual(self.value()["status"], "historical")

    def test_secondary_reporting_failure_keeps_the_original_mount_error(self):
        self.corrupt_mount()
        with patch("observatory.capture_status.record_camera_check", side_effect=OSError("status unavailable")):
            with self.assertRaisesRegex(ValueError, "pose differs") as caught:
                camera_sample(self.r, self.path)
        self.assertTrue(any("status unavailable" in note for note in caught.exception.__notes__))

    def test_director_updates_failure_text_without_control_context_change(self):
        from observatory.director import update_director

        self.r.mission_label = SimpleNamespace(text="", visible=False)
        self.r.playing = False
        self.r.director_last_context = {"unchanged": True}
        with patch("observatory.director.resize_director"), patch("observatory.director.director_context", return_value=self.r.director_last_context):
            update_director(self.r)
            self.assertIn("not checked", self.r.mission_label.text)
            self.corrupt_mount()
            with self.assertRaises(ValueError):
                camera_sample(self.r, self.path)
            update_director(self.r)
            self.assertIn("last check failed", self.r.mission_label.text)

    def test_changed_results_are_ledgered_without_repeating_identical_checks(self):
        self.r.activity = Mock()
        camera_sample(self.r, self.path)
        camera_sample(self.r, self.path)
        self.assertEqual(self.r.activity.emit.call_count, 1)
        self.corrupt_mount()
        with self.assertRaises(ValueError):
            camera_sample(self.r, self.path)
        self.assertEqual(self.r.activity.emit.call_count, 2)
        self.assertEqual(self.r.activity.emit.call_args.kwargs["outcome"], "failed")
        self.assertIn("pose differs", self.r.activity.emit.call_args.kwargs["error"]["message"])

    def test_console_failure_keeps_original_capture_failure_and_cached_result(self):
        self.r.activity = Mock()
        self.r.activity.emit.side_effect = OSError("console append failure")
        self.corrupt_mount()
        with self.assertRaisesRegex(ValueError, "pose differs") as caught:
            camera_sample(self.r, self.path)
        self.assertEqual(self.value()["status"], "last_check_failed")
        self.assertTrue(any("console append failure" in note for note in caught.exception.__notes__))

    def test_runtime_state_serializes_the_same_failed_check_without_reaudit(self):
        r = self.r
        self.corrupt_mount()
        with self.assertRaises(ValueError):
            camera_sample(r, self.path)
        tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "state")
        namespace = {
            "__name__": "observatory.runtime",
            "__package__": "observatory",
            "FRAMING_TARGETS": framing_targets(),
            "np": np,
            "os": os,
            "time": time,
            "serializable": lambda x: json.loads(json.dumps(x)),
            "coordinate": lambda *a: {},
            "relative_state": lambda *a: np.zeros(6),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), "runtime.py", "exec"), namespace)
        r.snapshot.update(
            states=np.zeros((1, 6)), active=[True], frame_kinematics={"sun_earth_rotating": {"angular_velocity_inertial_rad_s": [0, 0, 0]}}, clock={}
        )
        r.ref = SimpleNamespace(indices={"Earth": 0}, names=["Earth"])
        r.focus = "Earth"
        r.frame = "heliocentric"
        r.et = r.snapshot["et"]
        r.year = 2026
        r.playing = False
        r.rate = 1.0
        r.preset = "body"
        r.tour = r.film = r.flyover = r.transition = r.calendar_task = r.sub = None
        r.last_update = time.perf_counter()
        r.stage_path = "fixture"
        r.camera_owned = True
        r.paths_visible = r.design_paths_visible = True
        r.sky_enhanced = False
        r.activity = SimpleNamespace(last=None)
        r.encounter.state = lambda: {"active": True}
        r.provider_status = lambda: {}
        r.transport_status = lambda: {}
        r.framing_active = lambda name, snapshot=None: False
        r.render_diagnostics = lambda: {"fps": 58.0, "resolution": [2560, 1440], "phase_wall_s": {"scene": 0.001}, "last_update_age_s": 0.0}
        with patch("observatory.capture_contract._camera_sample", side_effect=AssertionError("state must not audit USD")):
            state = namespace["state"](r)
        self.assertEqual(state["camera_checks"]["cameras"][self.path]["last_integrity_check"]["outcome"], "failed")
        self.assertEqual(state["et"], r.snapshot["et"])
        self.assertEqual(state["diagnostics"]["render"]["fps"], 58.0)

    def test_refresh_helper_replaces_legacy_bound_update_telemetry_once(self):
        r = self.r
        self.corrupt_mount()
        with self.assertRaises(ValueError):
            camera_sample(r, self.path)
        tree = ast.parse((Path(__file__).resolve().parents[2] / "src/observatory/runtime.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "refresh_activity_display")
        namespace = {"__name__": "observatory.runtime", "__package__": "observatory", "FRAMING_TARGETS": framing_targets()}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "runtime.py", "exec"), namespace)
        r.telemetry_label = SimpleNamespace(text="Existing orbital telemetry\nVERITAS encounter test: survey\nCamera valid: True | epoch synchronized.")
        r.playing = False
        r.activity = SimpleNamespace(last_action=None)
        with patch("observatory.director.update_director"):
            namespace["refresh_activity_display"](r)
            namespace["refresh_activity_display"](r)
        self.assertTrue(r.telemetry_label.text.startswith("Existing orbital telemetry\n"))
        self.assertEqual(r.telemetry_label.text.count("VERITAS local encounter test"), 1)
        self.assertIn("last check failed", r.telemetry_label.text)
        self.assertNotIn("Camera valid", r.telemetry_label.text)
