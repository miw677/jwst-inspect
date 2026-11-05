"""The body write gate judges apparent size from the sensor while a scientific capture owns the render origin, so a target the operator viewport cannot resolve is still posed and shown for the frame."""

import ast
import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

SOURCE = Path(__file__).resolve().parents[2] / "src/observatory/runtime.py"


def runtime_method(name):
    """The named Runtime method compiled from the source file, free of the Kit imports the module carries."""
    tree = ast.parse(SOURCE.read_text())
    runtime = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    node = next(item for item in runtime.body if isinstance(item, ast.FunctionDef) and item.name == name)
    namespace = {
        "np": np,
        "Sdf": Sdf,
        "Usd": Usd,
        "UsdGeom": UsdGeom,
        "Gf": Gf,
        "knob": lambda key, default: default,
        "set_changed": lambda attribute, value: attribute.Get() == value or attribute.Set(value),
        "quat": lambda rotation: Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0)),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[name]


class Reference:
    names = ("Earth", "JWST")
    crafts = ("JWST",)
    radii = np.array([[6.371e6] * 3, [21.0] * 3])


def stub_runtime(stage, eye, origin):
    """A runtime with one planet and one heavy spacecraft hierarchy, the operator eye far away, and no sensor token."""
    ops = {}
    for name in Reference.names:
        body = UsdGeom.Xform.Define(stage, f"/World/Bodies/{name}")
        ops[name] = (body.AddTranslateOp(), body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))
        asset = UsdGeom.Xform.Define(stage, f"/World/Bodies/{name}/MetersToStage")
        for index in range(120 if name == "JWST" else 2):
            UsdGeom.Mesh.Define(stage, f"/World/Bodies/{name}/MetersToStage/Part{index}")
        del asset
    return SimpleNamespace(
        stage=stage,
        ref=Reference(),
        eye=np.asarray(eye, dtype=float),
        origin=np.asarray(origin, dtype=float),
        frame_r=np.eye(3),
        units=1000.0,
        body_ops=ops,
        view=SimpleNamespace(resolution=(2560, 1440)),
        pixels_per_radian=lambda: 1440 / (2 * np.tan(np.radians(60.0) / 2)),
        capture_origin_token=None,
    )


class SensorGate(unittest.TestCase):
    def setUp(self):
        self.write_bodies = runtime_method("write_bodies")
        self.stage = Usd.Stage.CreateInMemory()
        # Earth at the origin of the frame, JWST 1.5 million kilometres sunward of it, the operator eye a further 2.4 million kilometres out
        self.states = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.5e9, 0.0, 0.0, 0.0, 0.0, 0.0]])
        self.snapshot = {"active": np.array([True, True]), "states": self.states, "orientations": {}}
        self.runtime = stub_runtime(self.stage, eye=[-2.4e9, 0.0, 0.0], origin=[-2.4e9, 0.0, 0.0])

    def asset_visible(self, name):
        return UsdGeom.Imageable(self.stage.GetPrimAtPath(f"/World/Bodies/{name}/MetersToStage")).GetVisibilityAttr().Get() != "invisible"

    def test_operator_view_hides_the_sub_pixel_spacecraft(self):
        report = self.write_bodies(self.runtime, self.snapshot)
        self.assertEqual(report["viewer"], "operator")
        self.assertEqual(report["hidden"], 1)
        self.assertFalse(self.asset_visible("JWST"))
        self.assertTrue(self.asset_visible("Earth"))

    def test_sensor_token_shows_and_poses_the_target_from_the_sensor_eye(self):
        self.write_bodies(self.runtime, self.snapshot)
        self.assertFalse(self.asset_visible("JWST"))
        # the sensor sits 77 m from JWST with a 25 degree vertical field over 2056 rows
        sensor_eye = self.states[1, :3] + np.array([-77.0, 0.0, 0.0])
        self.runtime.origin = sensor_eye.copy()
        self.runtime.capture_origin_token = {"eye": sensor_eye, "pixels_per_radian": 2056 / (2 * np.tan(np.radians(25.0) / 2))}
        report = self.write_bodies(self.runtime, self.snapshot)
        self.assertEqual(report["viewer"], "sensor")
        self.assertEqual(report["hidden"], 0)
        self.assertTrue(self.asset_visible("JWST"))
        translate = np.asarray(self.runtime.body_ops["JWST"][0].Get())
        np.testing.assert_allclose(translate * self.runtime.units, [77.0, 0.0, 0.0], atol=1e-6)

    def test_releasing_the_token_returns_to_the_operator_rule(self):
        self.runtime.capture_origin_token = {"eye": self.states[1, :3] + np.array([-77.0, 0.0, 0.0]), "pixels_per_radian": 1000.0}
        self.write_bodies(self.runtime, self.snapshot)
        self.assertTrue(self.asset_visible("JWST"))
        self.runtime.capture_origin_token = None
        with contextlib.suppress(KeyError):
            del self.runtime.body_written["JWST"]
        report = self.write_bodies(self.runtime, self.snapshot)
        self.assertEqual(report["viewer"], "operator")
        self.assertFalse(self.asset_visible("JWST"))


class ResolutionContract(unittest.TestCase):
    """The render resolution contract yields to a bound sensor so a sequence does not toggle the render targets between frames."""

    def runtime(self, resolution, binding):
        emitted = []
        return SimpleNamespace(
            view=SimpleNamespace(resolution=resolution),
            sensor_viewport_binding=binding,
            activity=SimpleNamespace(emit=lambda event, **values: emitted.append((event, values))),
            enforce_render_resolution=runtime_method("enforce_render_resolution"),
            emitted=emitted,
        )

    def test_operator_resolution_is_restored_when_no_sensor_is_bound(self):
        r = self.runtime((2464, 2056), None)
        self.assertTrue(r.enforce_render_resolution(r))
        self.assertEqual(tuple(r.view.resolution), (2560, 1440))
        self.assertEqual([event for event, _ in r.emitted], ["viewport.resolution.restored"])

    def test_bound_sensor_keeps_its_resolution_between_frames(self):
        r = self.runtime((2464, 2056), "/World/Inspector/Sensors/PortNavigation")
        self.assertFalse(r.enforce_render_resolution(r))
        self.assertEqual(tuple(r.view.resolution), (2464, 2056))
        self.assertEqual(r.emitted, [])


if __name__ == "__main__":
    unittest.main()
