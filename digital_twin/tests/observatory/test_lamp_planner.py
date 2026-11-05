import math
import unittest

import numpy as np

try:
    import warp as wp

    wp.init()
except ImportError:  # pragma: no cover - the planner needs Warp
    wp = None


def plate(y, half, normal_sign=-1.0):
    """Two triangles of a square plate at depth y, facing the camera at the origin when normal_sign is -1."""
    points = np.array([[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]] if normal_sign < 0 else [[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    return points, tris


@unittest.skipIf(wp is None, "warp is not installed")
class LampPlannerTests(unittest.TestCase):
    def setUp(self):
        from observatory import lamp_planner as lp

        self.lp = lp

    def planner(self, meshes):
        points = np.concatenate([m[0] for m in meshes])
        offsets = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
        tris = np.concatenate([m[1] + o for m, o in zip(meshes, offsets, strict=True)])
        corners = points[tris]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device="cpu"), indices=wp.array(tris.reshape(-1), dtype=wp.int32, device="cpu"))
        self.keep = mesh
        return self.lp.LampPlanner(mesh, wp.array(normals.astype(np.float32), dtype=wp.vec3, device="cpu"), 1.0, "cpu")

    def camera(self, kinds=("strobe", "flood"), need=100.0):
        return self.lp.Camera(name="PortTelephoto", role="tracked", position=np.zeros(3), forward=np.array([0.0, 1.0, 0.0]), up=np.array([0.0, 0.0, 1.0]),
                              tan_half_w=0.2, tan_half_h=0.2, need_lux=need, kinds=kinds)

    def lights(self):
        strobe = self.lp.Light(name="UpperPortSpot", kind="strobe", position=np.array([0.3, 0.0, 0.3]), axis=np.array([0.0, 1.0, 0.0]), on_axis_cd=1.0e6,
                               cone_half_rad=math.radians(2.5), softness=0.3, power_w=4.0)
        flood = self.lp.Light(name="LeftTop", kind="flood", position=np.array([0.7, 0.0, 1.2]), on_axis_cd=4.8e4, cone_half_rad=math.radians(22.0), softness=0.3,
                              power_w=248.0, body_axes=np.eye(3), pan_limits=(-2.9, 2.9), tilt_limits=(-1.57, 1.57))
        return [strobe, flood]

    def test_a_shadowed_face_in_view_asks_for_light_and_the_cheapest_lights_that_serve_it_come_on(self):
        planner = self.planner([plate(20.0, 5.0)])
        result = self.lp.plan(planner, [self.camera()], self.lights(), np.array([0.0, 1.0, 0.0]), math.inf, lambda name, cover, dark: dark > 0.3)
        report = result["cameras"]["PortTelephoto"]
        self.assertGreater(report["dark_share"], 0.99)
        # the strobe lights only the middle of the face at this range, so the floodlight joins it, aimed at the shadow
        self.assertEqual(result["on"], ["UpperPortSpot", "LeftTop"])
        self.assertGreaterEqual(report["served_share"], 0.85)
        self.assertIn("LeftTop", result["aims"])

    def test_heads_too_weak_alone_come_on_together(self):
        # a small shadowed face at 20 m: one head gives about 2500 lux on axis, the need is 4000, so only two heads together serve it
        planner = self.planner([plate(20.0, 0.4)])
        heads = [self.lp.Light(name=name, kind="strobe", position=np.array([x, 0.0, 0.0]), axis=np.array([0.0, 1.0, 0.0]), on_axis_cd=1.0e6, cone_half_rad=math.radians(2.5), softness=0.3, power_w=4.0)
                 for name, x in (("UpperPortSpot", -0.1), ("UpperStarboardSpot", 0.1))]
        camera = self.lp.Camera(name="PortTelephoto", role="tracked", position=np.zeros(3), forward=np.array([0.0, 1.0, 0.0]), up=np.array([0.0, 0.0, 1.0]),
                                tan_half_w=0.015, tan_half_h=0.015, need_lux=4000.0, kinds=("strobe",))
        result = self.lp.plan(planner, [camera], heads, np.array([0.0, 1.0, 0.0]), math.inf, lambda name, cover, dark: True)
        self.assertEqual(sorted(result["on"]), ["UpperPortSpot", "UpperStarboardSpot"])
        self.assertGreaterEqual(result["cameras"]["PortTelephoto"]["served_share"], 0.85)

    def test_a_sunlit_face_needs_no_light(self):
        planner = self.planner([plate(20.0, 5.0)])
        result = self.lp.plan(planner, [self.camera()], self.lights(), np.array([0.0, -1.0, 0.0]), math.inf, lambda name, cover, dark: dark > 0.3)
        self.assertLess(result["cameras"]["PortTelephoto"]["dark_share"], 0.01)
        self.assertEqual(result["on"], [])

    def test_a_view_weighted_to_zero_asks_for_no_light_and_leaves_no_undefined_share(self):
        # at low charge secondary_weight gives a secondary view no weight; alone and in shadow it must not plan, nor report a NaN served share
        planner = self.planner([plate(20.0, 5.0)])
        secondary = self.lp.Camera(name="NavCamera", role="navigation", position=np.zeros(3), forward=np.array([0.0, 1.0, 0.0]), up=np.array([0.0, 0.0, 1.0]),
                                   tan_half_w=0.2, tan_half_h=0.2, need_lux=100.0, kinds=("strobe", "flood"), weight=0.0)
        result = self.lp.plan(planner, [secondary], self.lights(), np.array([0.0, 1.0, 0.0]), math.inf, lambda name, cover, dark: True)
        self.assertGreater(result["cameras"]["NavCamera"]["dark_share"], 0.99)
        self.assertEqual(result["on"], [])
        self.assertIsNone(result["served_share"])

    def test_a_spent_battery_budget_keeps_every_light_off(self):
        planner = self.planner([plate(20.0, 5.0)])
        result = self.lp.plan(planner, [self.camera()], self.lights(), np.array([0.0, 1.0, 0.0]), 0.0, lambda name, cover, dark: True)
        self.assertEqual(result["on"], [])

    def test_a_light_the_target_blocks_is_not_chosen(self):
        # a plate just in front of the floodlight shadows its whole beam and stays outside the camera's view
        blocker = plate(1.0, 0.6)
        blocker = (blocker[0] + np.array([0.7, 0.0, 1.2], dtype=np.float32) * np.array([1.0, 0.0, 1.0], dtype=np.float32), blocker[1])
        planner = self.planner([plate(20.0, 5.0), blocker])
        lights = self.lights()[1:]
        result = self.lp.plan(planner, [self.camera(kinds=("flood",))], lights, np.array([0.0, 1.0, 0.0]), math.inf, lambda name, cover, dark: True)
        self.assertEqual(result["on"], [])

    def test_the_power_budget_steps_down_with_the_battery(self):
        budget = self.lp.power_budget
        self.assertTrue(math.isinf(budget(0.9, 17.0, 248.0, 4)["budget_w"]))
        self.assertAlmostEqual(budget(0.3, 17.0, 248.0, 4)["budget_w"], 17.0 + 248.0, places=3)
        self.assertAlmostEqual(budget(0.2, 17.0, 248.0, 4)["budget_w"], 17.0, places=3)
        self.assertEqual(budget(0.1, 17.0, 248.0, 4)["budget_w"], 0.0)

    def test_a_floodlight_aims_inside_its_travel(self):
        flood = self.lights()[1]
        flood.pan_limits = (-0.1, 0.1)
        self.assertTrue(self.lp.aim_flood(flood, np.array([[-30.0, 1.0, 1.2]]), np.array([1.0])))
        self.assertAlmostEqual(flood.aim["pan_rad"], 0.1)
        self.assertAlmostEqual(float(np.linalg.norm(flood.axis)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
