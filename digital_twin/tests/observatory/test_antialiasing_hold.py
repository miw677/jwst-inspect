"""Renderer history across origin shifts and the pinned antialiasing operator: a film never shows the upscaler's white history-break frame."""

import ast
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from observatory.common import knob

STUDY = Path(__file__).resolve().parents[2]
AA_SETTING = "/rtx/post/aa/op"
TEMPORAL_AA = 1


def runtime_methods(carb, omni):
    """The antialiasing and history methods lifted from the runtime source, so the test runs where carb and omni are absent."""
    path = STUDY / "src/observatory/runtime.py"
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Runtime")
    wanted = ("hold_antialiasing_across_jump", "invalidate_render_history", "enforce_antialiasing", "enforce_frame_budget")
    node.body = [method for method in node.body if isinstance(method, ast.FunctionDef) and method.name in wanted]
    namespace = {
        "__name__": "observatory.aa_fixture",
        "__package__": "observatory",
        "np": np,
        "knob": knob,
        "AA_SETTING": AA_SETTING,
        "GEOMETRY_STREAMING_SETTING": "/rtx-transient/hydra/geometrystreaming/active",
        "GEOMETRY_SYNC_LOADS_SETTING": "/rtx/hydra/geometrySyncLoads",
        "PLAY_SIMULATIONS_SETTING": "/app/player/playSimulations",
        "TEMPORAL_AA": TEMPORAL_AA,
        "carb": carb,
        "omni": omni,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"), namespace)
    return namespace["Runtime"]


class Settings:
    def __init__(self, values):
        self.values = dict(values)

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = value


class Activity:
    def __init__(self):
        self.events = []

    def emit(self, event, **fields):
        self.events.append((event, fields))


class Context:
    def __init__(self):
        self.resets = 0

    def reset_renderer_accumulation(self):
        self.resets += 1


def stub(settings):
    carb = SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: settings))
    context = Context()
    r = runtime_methods(carb, SimpleNamespace(usd=SimpleNamespace(get_context=lambda: context)))()
    r.activity = Activity()
    r.context = context
    return r, carb


class AntialiasingHoldTests(unittest.TestCase):
    def test_an_origin_shift_alone_resets_render_history_and_keeps_the_operator(self):
        settings = Settings({AA_SETTING: 3})
        r, carb = stub(settings)
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": carb.settings}), patch.dict(os.environ, {"OBS_CAMERA_HISTORY_RESET_JUMP_M": "1e9"}):
            r.hold_antialiasing_across_jump(np.zeros(3), None)
            # the USD eye stays near zero across a camera-anchored rebase while every body moves by the shift
            r.hold_antialiasing_across_jump(np.array([10.0, 0.0, 0.0]), np.array([1e13, 0.0, 0.0]))
            self.assertEqual(r.context.resets, 1)
            self.assertEqual(settings.get(AA_SETTING), 3, "the renderer mode stays as configured across the jump")
            self.assertEqual(r.activity.events[-1][0], "renderer.history_reset")
            self.assertEqual(r.activity.events[-1][1]["reason"], "scene-coordinate jump 1e+13 m")
            # a small shift below the knob resets nothing
            events = len(r.activity.events)
            r.hold_antialiasing_across_jump(np.array([12.0, 0.0, 0.0]), np.array([100.0, 0.0, 0.0]))
            self.assertEqual(len(r.activity.events), events)
            self.assertEqual(r.context.resets, 1)

    def test_enforce_frame_budget_holds_the_film_streaming_and_physx_values_the_renderer_rewrote(self):
        # the renderer reset the transient streaming flag to True at startup; the film environment wants it off, loads synchronous and PhysX stepping off
        settings = Settings({"/rtx-transient/hydra/geometrystreaming/active": True, "/rtx/hydra/geometrySyncLoads": False, "/app/player/playSimulations": True})
        r, carb = stub(settings)
        with (
            patch.dict(sys.modules, {"carb": carb, "carb.settings": carb.settings}),
            patch.dict(os.environ, {"OBS_GEOMETRY_STREAMING": "0", "OBS_PLAY_SIMULATIONS": "0"}),
        ):
            restored = r.enforce_frame_budget()
            self.assertEqual(
                [row["setting"] for row in restored],
                ["/rtx-transient/hydra/geometrystreaming/active", "/rtx/hydra/geometrySyncLoads", "/app/player/playSimulations"],
            )
            self.assertEqual(settings.get("/rtx-transient/hydra/geometrystreaming/active"), False)
            self.assertEqual(settings.get("/rtx/hydra/geometrySyncLoads"), True)
            self.assertEqual(settings.get("/app/player/playSimulations"), False)
            self.assertEqual(r.activity.events[-1][0], "renderer.frame_budget.restored")
            self.assertEqual(r.enforce_frame_budget(), [], "nothing to restore once the values hold")
        with (
            patch.dict(sys.modules, {"carb": carb, "carb.settings": carb.settings}),
            patch.dict(os.environ, {"OBS_GEOMETRY_STREAMING": "1", "OBS_PLAY_SIMULATIONS": "1"}),
        ):
            # an ordinary session keeps Kit's defaults: streaming on, asynchronous loads, PhysX stepping
            restored = r.enforce_frame_budget()
            self.assertEqual(settings.get("/rtx-transient/hydra/geometrystreaming/active"), True)
            self.assertEqual(settings.get("/rtx/hydra/geometrySyncLoads"), False)
            self.assertEqual(settings.get("/app/player/playSimulations"), True)
            self.assertEqual(len(restored), 3)

    def test_enforce_antialiasing_restores_a_drifted_operator_but_not_during_a_hold(self):
        settings = Settings({AA_SETTING: 3})
        r, carb = stub(settings)
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": carb.settings}), patch.dict(os.environ, {"OBS_ANTIALIASING_OP": "1"}):
            self.assertTrue(r.enforce_antialiasing())
            self.assertEqual(settings.get(AA_SETTING), 1)
            self.assertEqual(r.activity.events[-1], ("renderer.antialiasing.restored", {"detected": 3, "configured": 1}))
            self.assertFalse(r.enforce_antialiasing(), "nothing to restore once it holds")
            settings.set(AA_SETTING, 3)
            r.aa_hold_frames = 1
            self.assertFalse(r.enforce_antialiasing(), "a hold owns the operator until it releases")
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": carb.settings}), patch.dict(os.environ, {"OBS_ANTIALIASING_OP": "-1"}):
            r.aa_hold_frames = 0
            self.assertFalse(r.enforce_antialiasing(), "no pin means the operator is left alone")
