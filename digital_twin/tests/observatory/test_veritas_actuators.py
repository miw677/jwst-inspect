"""The operator actuators pose the composed VERITAS H lamps and wings individually, inside their declared travel, without breaking the vehicle's geometry integrity."""

import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from observatory.array_drive import closed_angle
from observatory.veritas_actuators import EMITTER_OFF, EMITTER_ON, LAMPS, STROBE_PREFIX, VeritasActuators
from observatory.veritas_asset import compose_veritas, geometry_integrity

ARTICULATED = os.environ.get("OBS_VERITAS_ARTICULATED_TEST_MANIFEST")
LIMIT = math.radians(80.0)


@unittest.skipUnless(ARTICULATED, "OBS_VERITAS_ARTICULATED_TEST_MANIFEST names an adapter built with wing drives and lamp gimbals")
class VeritasActuatorTests(unittest.TestCase):
    def setUp(self):
        self.manifest = Path(ARTICULATED)
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1000)
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        compose_veritas(self.stage, "/Inspector", self.manifest)
        self.inspector = self.stage.GetPrimAtPath("/Inspector")
        self.events = []
        runtime = SimpleNamespace(activity=SimpleNamespace(emit=lambda name, **fields: self.events.append((name, fields))), encounter=None)
        self.actuators = VeritasActuators(runtime)
        self.actuators.discover(self.inspector)
        self.sun = np.array([0.3, 0.8, 0.52]) / np.linalg.norm([0.3, 0.8, 0.52])

    def pose(self):
        return self.actuators.pose(self.inspector, self.sun, LIMIT)

    def lamp(self, name):
        return self.actuators.composed["lamps"][name]

    def test_discovery_finds_four_gimballed_lamps_and_two_driven_wings(self):
        self.assertEqual(sorted(self.actuators.composed["lamps"]), sorted(LAMPS))
        self.assertEqual(sorted(self.actuators.composed["wings"]), ["Left", "Right"])
        self.assertEqual(self.actuators.composed["legacy_wings"], [])
        self.assertEqual(self.events[-1][0], "inspector.actuators")
        self.assertTrue(self.actuators.state()["articulated"])

    def test_one_strobe_head_fires_alone_and_the_solver_carries_only_it(self):
        heads = sorted(self.actuators.composed["strobes"])
        if not heads:
            self.skipTest("this adapter carries no strobe heads")
        self.actuators.command_strobes(True, heads=[heads[0]])
        commands = self.actuators.lamp_solver_commands()
        self.assertEqual({k: v for k, v in commands.items() if k.startswith(STROBE_PREFIX)}, {STROBE_PREFIX + h: h == heads[0] for h in heads})
        self.assertEqual(self.pose()["strobes"]["lit"], [heads[0]])
        for name, light in self.actuators.composed["strobes"].items():
            self.assertEqual(light.GetVisibilityAttr().Get(), UsdGeom.Tokens.inherited if name == heads[0] else UsdGeom.Tokens.invisible)
        self.actuators.command_strobes(True)
        self.assertEqual(self.actuators.state()["strobes"]["lit"], heads)
        with self.assertRaises(ValueError):
            self.actuators.command_strobes(True, heads=["NoSuchSpot"])

    def test_one_lamp_switches_off_alone_and_its_cluster_goes_dark(self):
        # every lamp starts off, because four lamps draw more than the arrays supply at the survey attitude
        state = self.pose()
        self.assertEqual({name: row["on"] for name, row in state["lamps"].items()}, dict.fromkeys(LAMPS, False))
        self.assertEqual({k: v for k, v in self.actuators.lamp_solver_commands().items() if k in LAMPS}, dict.fromkeys(LAMPS, False))
        self.actuators.command_lamps("all", on=True)
        self.actuators.command_lamps("RightBottom", on="toggle")
        self.assertEqual({k: v for k, v in self.actuators.lamp_solver_commands().items() if k in LAMPS}, {name: name != "RightBottom" for name in LAMPS})
        state = self.pose()
        self.assertEqual({name: row["on"] for name, row in state["lamps"].items()}, {name: name != "RightBottom" for name in LAMPS})
        for name in LAMPS:
            light = self.lamp(name)["light"]
            bound, _ = UsdShade.MaterialBindingAPI(self.lamp(name)["emitters"]).ComputeBoundMaterial()
            self.assertEqual(light.ComputeVisibility(), UsdGeom.Tokens.invisible if name == "RightBottom" else UsdGeom.Tokens.inherited)
            self.assertEqual(bound.GetPath().name, EMITTER_OFF if name == "RightBottom" else EMITTER_ON)
        self.actuators.command_lamps("RightBottom", on=True)
        self.pose()
        self.assertEqual(self.lamp("RightBottom")["light"].ComputeVisibility(), UsdGeom.Tokens.inherited)

    def test_aim_is_clamped_to_the_gimbal_travel_and_written_through_the_named_op(self):
        pan = self.lamp("LeftTop")["pan"]
        self.actuators.command_lamps("LeftTop", pan_deg=math.degrees(pan.limits[1]) + 25.0, tilt_step_deg=-15.0)
        state = self.pose()
        self.assertAlmostEqual(math.radians(state["lamps"]["LeftTop"]["pan_deg"]), pan.limits[1], places=12)
        self.assertAlmostEqual(state["lamps"]["LeftTop"]["tilt_deg"], -15.0, places=9)
        self.assertAlmostEqual(pan.op.Get(), pan.sign * math.degrees(pan.limits[1]), places=6)
        # the other lamps keep their boresight
        self.assertEqual({row["pan_deg"] for name, row in state["lamps"].items() if name != "LeftTop"}, {0.0})

    def test_wings_close_aft_and_hold_a_stepped_angle_each_on_its_own(self):
        self.actuators.command_wings("Left", mode="close", limit_rad=LIMIT)
        state = self.pose()
        self.assertAlmostEqual(math.radians(state["wings"]["Left"]["applied_deg"]), closed_angle("Left"), places=12)
        tracked = math.radians(state["wings"]["Right"]["applied_deg"])
        self.actuators.command_wings("Right", step_deg=-10.0, limit_rad=LIMIT)
        state = self.pose()
        self.assertEqual(state["wings"]["Right"]["held_deg"], math.degrees(tracked) - 10.0)
        self.assertEqual(state["wings"]["Left"]["mode"], "closed")
        with self.assertRaisesRegex(ValueError, "unknown solar wing"):
            self.actuators.command_wings("Top", mode="close", limit_rad=LIMIT)
        with self.assertRaisesRegex(ValueError, "unknown lamp"):
            self.actuators.command_lamps("Middle", on=False)

    def test_any_commanded_pose_keeps_the_vehicle_geometry_intact(self):
        self.actuators.command_lamps("all", pan_deg=40.0, tilt_deg=-30.0, on=False)
        self.actuators.command_wings("both", mode="close", limit_rad=LIMIT)
        self.pose()
        with patch.dict(os.environ, {"OBS_VERITAS_GEOMETRY_MATRIX_ATOL": "0", "OBS_VERITAS_GEOMETRY_POINT_ATOL_M": "0", "OBS_VERITAS_GEOMETRY_RTOL": "0"}):
            report = geometry_integrity(self.stage, "/Inspector", self.manifest)
        self.assertTrue(report["passed"], report["differences"][:4])
        self.assertEqual(len(report["articulations"]), 10)


if __name__ == "__main__":
    unittest.main()
