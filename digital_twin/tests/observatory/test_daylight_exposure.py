"""The daylight camera exposes for the sunlight at the body it looks at: the shutter grows with the square of the heliocentric distance."""

import ast
import os
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from observatory.common import knob

STUDY = Path(__file__).resolve().parents[2]
AU = 149597870700.0


class Attr:
    def __init__(self):
        self.value = None

    def Set(self, value):
        self.value = value


def stub(focus, distance_au):
    runtime = ast.parse((STUDY / "src/observatory/runtime.py").read_text())
    cls = next(node for node in runtime.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in ("set_exposure", "daylight_distance_au")]
    scope = {"knob": knob, "np": np}
    exec(compile(ast.Module(body=methods, type_ignores=[]), "runtime_exposure", "exec"), scope)
    r = SimpleNamespace()
    r.set_exposure = types.MethodType(scope["set_exposure"], r)
    r.daylight_distance_au = types.MethodType(scope["daylight_distance_au"], r)
    attrs = [Attr(), Attr(), Attr()]
    r.camera = SimpleNamespace(
        GetExposureFStopAttr=lambda: attrs[0],
        GetExposureIsoAttr=lambda: attrs[1],
        GetExposureTimeAttr=lambda: attrs[2],
        ComputeLinearExposureScale=lambda: 1.0,
    )
    r.focus = focus
    r.ref = SimpleNamespace(indices={"Sun": 0, "Earth": 1, "Jupiter": 2, "JWST": 3})
    states = np.zeros((4, 6))
    states[1, 0] = AU
    states[2, 0] = distance_au * AU
    states[3, 0] = 1.01 * AU
    r.snapshot = {"active": [True, True, True, False], "states": states}
    return r, attrs


class DaylightExposureTests(unittest.TestCase):
    def test_shutter_scales_with_the_squared_heliocentric_distance(self):
        r, attrs = stub("Jupiter", 5.2)
        result = r.set_exposure("daylight")
        self.assertAlmostEqual(result["focus_distance_au"], 5.2)
        self.assertAlmostEqual(result["seconds"], (1 / 200.0) * 5.2**2)
        self.assertAlmostEqual(attrs[2].value, (1 / 200.0) * 5.2**2)
        self.assertEqual((result["fstop"], result["iso"]), (16.0, 100.0))
        r, _ = stub("Earth", 5.2)
        self.assertAlmostEqual(r.set_exposure("daylight")["seconds"], 1 / 200.0)
        # the Sun as focus and a body without a state both read as one astronomical unit
        r, _ = stub("Sun", 5.2)
        self.assertAlmostEqual(r.set_exposure("daylight")["focus_distance_au"], 1.0)
        r, _ = stub("JWST", 5.2)
        self.assertAlmostEqual(r.set_exposure("daylight")["focus_distance_au"], 1.0)

    def test_scaling_is_a_knob_and_the_dark_sky_camera_ignores_distance(self):
        r, _ = stub("Jupiter", 5.2)
        with patch.dict(os.environ, {"OBS_DAYLIGHT_EXPOSURE_DISTANCE_SCALING": "0"}):
            result = r.set_exposure("daylight")
        self.assertIsNone(result["focus_distance_au"])
        self.assertAlmostEqual(result["seconds"], 1 / 200.0)
        dark = r.set_exposure("dark_sky")
        self.assertIsNone(dark["focus_distance_au"])
        self.assertEqual((dark["fstop"], dark["iso"], dark["seconds"]), (2.8, 1600.0, 1.0))
        with self.assertRaises(ValueError):
            r.set_exposure("custom", fstop=2.0)


if __name__ == "__main__":
    unittest.main()
