"""The sensor wall keeps a mounted camera's declared exposure and reads no render product while the runtime recomposes the scene."""

import unittest
from types import SimpleNamespace

from pxr import Gf, Usd, UsdGeom

from observatory.sensor_wall import SensorWall, restore_exposure

RTOL = 1e-6
DECLARED = {"exposure:fStop": 8.0, "exposure:iso": 100.0, "exposure:time": 0.005}


def mounted_camera():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # the inspector and its sensor group are transforms, as the composed vehicle authors them, so visibility inherits through them
    for path in ("/World", "/World/Inspector", "/World/Inspector/Sensors"):
        UsdGeom.Xform.Define(stage, path)
    camera = UsdGeom.Camera.Define(stage, "/World/Inspector/Sensors/PortNavigation")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1.0e6))
    camera.CreateExposureFStopAttr(8.0)
    camera.CreateExposureIsoAttr(100.0)
    camera.CreateExposureTimeAttr(0.005)
    # the stage is returned with the prim: a prim of a collected stage expires
    return stage, camera.GetPrim()


def runtime(**state):
    base = {"session": "test", "capture_hold": None, "recording": SimpleNamespace(active=False), "recorder": SimpleNamespace(busy=False),
            "transport": SimpleNamespace(holds={}), "encounter": SimpleNamespace(lifecycle=None)}
    return SimpleNamespace(**{**base, **state})


class SensorWallVisibilityTest(unittest.TestCase):
    def test_a_hidden_inspector_s_camera_is_no_live_feed(self):
        stage, prim = mounted_camera()
        wall = SensorWall(runtime(stage=stage, encounter=SimpleNamespace(lifecycle=None, receipt={})))
        record = {"feed": {"name": "PortNavigation", "path": str(prim.GetPath()), "kind": "rgb"}, "prim": prim, "ready_frame": 0}
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Inspector")).MakeInvisible()
        self.assertFalse(wall.current(record))
        self.assertIsNone(record["prim"])


class SensorWallExposureTest(unittest.TestCase):
    def test_the_stored_float_rounding_of_the_declared_exposure_is_left_alone(self):
        _, prim = mounted_camera()
        self.assertNotEqual(prim.GetAttribute("exposure:time").Get(), 0.005)
        self.assertEqual(restore_exposure(prim, DECLARED, RTOL), [])

    def test_a_tonemap_exposure_written_by_a_render_product_is_restored_and_named(self):
        _, prim = mounted_camera()
        # what binding the render product wrote in sessions 31511af9 and 9193ca6d: the viewport's tonemap f-number over the declared one
        prim.GetAttribute("exposure:fStop").Set(16.0)
        changed = restore_exposure(prim, DECLARED, RTOL)
        self.assertEqual(changed, [{"field": "exposure:fStop", "written": 16.0, "restored": 8.0}])
        self.assertEqual(prim.GetAttribute("exposure:fStop").Get(), 8.0)
        self.assertEqual(restore_exposure(prim, DECLARED, RTOL), [])

    def test_a_session_layer_pin_outlasts_root_layer_writes(self):
        stage, prim = mounted_camera()
        attr = prim.GetAttribute("exposure:fStop")
        attr.Set(16.0)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self.assertEqual([row["field"] for row in restore_exposure(prim, DECLARED, RTOL)], ["exposure:fStop"])
        # the renderer keeps writing its tonemap value into the root layer; the composed exposure stays declared and nothing is rewritten
        attr.Set(16.0)
        self.assertEqual(stage.GetRootLayer().GetAttributeAtPath(attr.GetPath()).default, 16.0)
        self.assertEqual(attr.Get(), 8.0)
        self.assertEqual(restore_exposure(prim, DECLARED, RTOL), [])

    def test_the_lens_and_clipping_are_not_the_wall_s_to_change(self):
        _, prim = mounted_camera()
        prim.GetAttribute("clippingRange").Set(Gf.Vec2f(1.0, 10.0))
        self.assertEqual(restore_exposure(prim, DECLARED, RTOL), [])
        self.assertEqual(prim.GetAttribute("clippingRange").Get(), Gf.Vec2f(1.0, 10.0))


class SensorWallPauseTest(unittest.TestCase):
    def test_an_idle_runtime_lets_the_wall_read(self):
        self.assertFalse(SensorWall(runtime()).paused())

    def test_a_transport_hold_pauses_the_wall(self):
        held = runtime()
        held.transport.holds = {"token": {"owner": "reset", "reason": "return to the session start"}}
        self.assertTrue(SensorWall(held).paused())

    def test_a_renderer_history_reset_holds_reads_until_a_quiet_frame_settles_again(self):
        live = runtime(history_resets=0, stage=Usd.Stage.CreateInMemory())
        wall = SensorWall(live)
        wall.feeds = lambda: [{"name": "PortNavigation", "path": "/World/Inspector/Sensors/PortNavigation", "kind": "rgb"}]
        reads = []
        wall.step_rgb = lambda feeds: reads.append(wall.frame_index)
        wall.update()
        live.history_resets = 1
        wall.update()
        self.assertEqual(reads, [1])
        wall.update()
        self.assertEqual(reads, [1, 3])

    def test_a_large_origin_shift_holds_reads_like_a_history_reset(self):
        live = runtime(history_resets=0, stage=Usd.Stage.CreateInMemory())
        wall = SensorWall(live)
        wall.feeds = lambda: [{"name": "PortNavigation", "path": "/World/Inspector/Sensors/PortNavigation", "kind": "rgb"}]
        reads = []
        wall.step_rgb = lambda feeds: reads.append(wall.frame_index)
        wall.update()
        live.origin_jumps = 1
        wall.update()
        wall.update()
        self.assertEqual(reads, [1, 3])

    def test_an_encounter_changing_its_composition_pauses_the_wall(self):
        for lifecycle in ("initializing", "stopping", "recovering"):
            changing = runtime()
            changing.encounter.lifecycle = lifecycle
            self.assertTrue(SensorWall(changing).paused(), lifecycle)


if __name__ == "__main__":
    unittest.main()
