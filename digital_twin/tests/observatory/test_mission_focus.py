"""Focus VERITAS survives the recorded mission's coverage boundary: state() reports the focus inactive and the camera follow stops instead of the update loop halting."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from observatory.kinematics import relative_state
from observatory.provider_runtime import serializable

SOURCE = Path(__file__).resolve().parents[2] / "src/observatory/runtime.py"


def framing_targets():
    """The module constant read from the source, since importing runtime.py needs Kit."""
    tree = ast.parse(SOURCE.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.Assign) and item.targets[0].id == "FRAMING_TARGETS")
    return ast.literal_eval(node.value)


def runtime_method(name):
    """The named Runtime method compiled from the source file, free of the Kit imports the module carries."""
    tree = ast.parse(SOURCE.read_text())
    runtime = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    node = next(item for item in runtime.body if isinstance(item, ast.FunctionDef) and item.name == name)
    # the method's relative import of capture_status needs a package context
    namespace = {
        "__name__": "observatory.runtime",
        "__package__": "observatory",
        "np": np,
        "os": __import__("os"),
        "time": __import__("time"),
        "FRAMING_TARGETS": framing_targets(),
        "relative_state": relative_state,
        "serializable": serializable,
        # the calendar coordinate needs loaded SPICE kernels; the stub returns the day fields the state carries
        "coordinate": lambda reference, et: {"year": 2026, "day": 0.0, "days": 365},
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class Reference:
    names = ("Sun", "Earth", "JWST")
    indices = {"Sun": 0, "Earth": 1, "JWST": 2}
    crafts = ("JWST",)

    def clock(self, et):
        return {"utc": "test", "tdb": "test", "jd_tdb": 0.0}


def stub_runtime(packet):
    states = np.array([[0.0] * 6, [1.5e11, 0.0, 0.0, 0.0, 3.0e4, 0.0], [1.5015e11, 0.0, 0.0, 0.0, 3.0e4, 0.0]])
    snapshot = {
        "et": 1.0e9,
        "branch": "b",
        "states": states,
        "active": np.array([True, True, True]),
        "clock": {"utc": "test"},
        "frame_kinematics": {"sun_earth_rotating": {"angular_velocity_inertial_rad_s": [0.0, 0.0, 2.0e-7]}},
        "orientations": {},
    }
    return SimpleNamespace(
        snapshot=snapshot,
        ref=Reference(),
        focus="VERITAS",
        frame="heliocentric",
        preset="body",
        playing=False,
        rate=1.0,
        year=2026,
        et=1.0e9,
        session="s",
        stage_path="stage",
        sub=object(),
        last_update=0.0,
        calendar_task=None,
        transition=None,
        camera_owned=True,
        follow_enabled=True,
        eye=np.array([1.5015e11, 10.0, 0.0]),
        target=np.zeros(3),
        tour=None,
        film=None,
        flyover=None,
        physics=SimpleNamespace(mode="dynamics", future=None),
        sky_enhanced=False,
        paths_visible=True,
        design_paths_visible=True,
        activity=Mock(last=None, last_action=None),
        encounter=SimpleNamespace(packet=packet, previous_packet=None, target="JWST", state=lambda: {"active": True, "recorded": True}),
        provider_status=lambda: {},
        render_diagnostics=lambda: {},
        transport_status=lambda: {},
        framing_active=lambda name, snapshot=None: True,
        cancel_transition=Mock(),
        overlay=SimpleNamespace(observe_snapshot=Mock()),
    )


class MissionFocusTests(unittest.TestCase):
    def test_state_reports_an_uncovered_veritas_focus_as_inactive(self):
        r = stub_runtime(packet=None)
        # camera_check_status is imported inside the method; the stub answers with an empty census
        import observatory.capture_status as capture_status

        original = capture_status.camera_check_status
        capture_status.camera_check_status = lambda runtime: {}
        try:
            state = runtime_method("state")(r)
        finally:
            capture_status.camera_check_status = original
        self.assertEqual(state["focus"], "VERITAS")
        self.assertIsNone(state["position_m"])
        self.assertIsNone(state["camera_distance_m"])
        self.assertNotIn("VERITAS", state["active"])
        # with a packet the same call reports the inspector's relative state
        r = stub_runtime(packet={"body_state": [1.5015e11, 50.0, 0.0, 0.0, 3.0e4, 0.0]})
        capture_status.camera_check_status = lambda runtime: {}
        try:
            state = runtime_method("state")(r)
        finally:
            capture_status.camera_check_status = original
        self.assertTrue(state["active"]["VERITAS"])
        self.assertAlmostEqual(state["camera_distance_m"], 40.0, places=6)

    def test_camera_follow_stops_when_veritas_leaves_the_archive_coverage(self):
        # session 8de5ecb8 halted here with TypeError NoneType is not subscriptable after seeking past the archive end
        r = stub_runtime(packet=None)
        r.encounter.previous_packet = {"body_state": [1.5015e11, 50.0, 0.0, 0.0, 3.0e4, 0.0]}
        incoming = {**r.snapshot, "et": r.snapshot["et"] + 3600.0}
        runtime_method("apply_snapshot")(r, incoming)
        self.assertFalse(r.follow_enabled)
        r.cancel_transition.assert_called_once()
        self.assertIs(r.snapshot, incoming)
        r.overlay.observe_snapshot.assert_called_once_with(incoming)
        reason = r.activity.emit.call_args.kwargs["reason"]
        self.assertIn("coverage boundary", reason)


if __name__ == "__main__":
    unittest.main()
