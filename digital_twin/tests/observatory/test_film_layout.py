"""Check the film screen layout: load rules, applied docking and the measured receipt that refuses a hidden Console or a scrolling Director."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from observatory import film_layout

PACKAGE = Path(__file__).resolve().parents[2]


class Window:
    def __init__(self, visible=True, width=400.0, height=300.0):
        self.visible = visible
        self.width = width
        self.height = height
        self.position_x = 0.0
        self.position_y = 0.0
        self.docked = True
        self.docks = []
        self.focused = 0

    def dock_in(self, target, position, ratio):
        self.docks.append((target, position, ratio))

    def focus(self):
        self.focused += 1


class Workspace:
    def __init__(self, windows):
        self.windows = windows

    def get_window(self, name):
        return self.windows.get(name)


class Settings:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value

    def get(self, key):
        return self.values.get(key)


class FilmLayoutTests(unittest.TestCase):
    def setUp(self):
        self.spec = film_layout.load_layout(str(PACKAGE / "config/observatory/film_layout_v1.json"))["spec"]
        self.windows = {
            "Viewport": Window(width=1600.0, height=1300.0),
            "Console": Window(visible=False, width=1600.0, height=312.0),
            "Content": Window(),
            "Stage": Window(),
            "Property": Window(),
        }
        self.workspace = Workspace(self.windows)
        self.settings = Settings()
        self.runtime = SimpleNamespace(
            window=Window(width=900.0, height=1300.0),
            view=SimpleNamespace(id="Viewport", resolution=(2560, 1440)),
            director_scroll=SimpleNamespace(scroll_y_max=0.0, computed_height=1000.0),
            director_content=SimpleNamespace(computed_content_height=980.0),
            director_grids=[SimpleNamespace(column_count=5)],
            director_controls=[object()] * 107,
        )
        self.dock = SimpleNamespace(BOTTOM="bottom", RIGHT="right")

    def test_shipped_layout_loads(self):
        loaded = film_layout.load_layout(str(PACKAGE / "config/observatory/film_layout_v1.json"))
        self.assertEqual(loaded["spec"]["schema"], film_layout.SCHEMA)
        self.assertIn("Content", loaded["spec"]["hidden_windows"])
        self.assertFalse(loaded["spec"]["hud"]["renderFPS"], "the live viewport carries no HUD text")
        self.assertIn("processMemory", loaded["spec"]["hud"], "the Process Memory line of this build's HUD is keyed processMemory")
        self.assertTrue(set(loaded["spec"]["hud"]) <= set(film_layout.HUD_KEYS))

    def test_malformed_layouts_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layout.json"
            for payload, message in (
                ({**self.spec, "schema": "other"}, "schema"),
                ({**self.spec, "console": {**self.spec["console"], "fraction": 1.5}}, "between zero and one"),
                ({**self.spec, "hidden_windows": "Content"}, "list of window titles"),
                ({**self.spec, "hud": {"weather": True}}, "hud keys"),
                ({**self.spec, "settle_frames": 0}, "positive integer"),
            ):
                path.write_text(json.dumps(payload))
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    film_layout.load_layout(str(path))
        with self.assertRaises(FileNotFoundError):
            film_layout.load_layout("/nonexistent/layout.json")

    def apply(self):
        import sys
        from unittest.mock import patch

        with patch.dict(
            sys.modules,
            {
                "carb": SimpleNamespace(),
                "carb.logging": SimpleNamespace(LEVEL_INFO=1),
                "carb.settings": SimpleNamespace(get_settings=lambda: self.settings),
                "omni": SimpleNamespace(),
                "omni.ui": SimpleNamespace(Workspace=self.workspace),
            },
        ):
            with patch("observatory.inspectors.enable_console_activity", return_value={"minimum_display_level": "info"}):
                return film_layout.apply_film_layout(self.runtime, self.spec, self.workspace, self.dock, self.settings)

    def test_apply_docks_console_hides_tabs_focuses_director_and_applies_hud_contract(self):
        applied = self.apply()
        console = self.windows["Console"]
        self.assertTrue(console.visible)
        self.assertEqual(console.docks[-1], (self.windows["Viewport"], "bottom", self.spec["console"]["fraction"]))
        self.assertFalse(self.windows["Content"].visible)
        self.assertFalse(self.windows["Stage"].visible)
        self.assertEqual(applied["hidden_windows"]["Content"], "hidden")
        self.assertEqual(applied["hidden_windows"]["Layer"], "absent")
        self.assertEqual(self.runtime.window.docks[-1], (self.windows["Viewport"], "right", self.spec["director"]["fraction"]))
        self.assertEqual(self.runtime.window.focused, 1)
        self.assertFalse(self.settings.get("/persistent/app/viewport/Viewport/hud/renderFPS/visible"))
        self.assertEqual(applied["viewport_id"], "Viewport")

    def test_measure_accepts_a_met_contract_and_reports_geometry(self):
        applied = self.apply()
        self.windows["Console"].visible = True
        receipt = film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        self.assertEqual(receipt["status"], "applied")
        self.assertEqual(receipt["windows"]["console"]["height"], 312.0)
        self.assertEqual(receipt["director"]["controls_loaded"], 107)
        self.assertEqual(receipt["director"]["columns"], [5])
        self.assertFalse(receipt["hud"]["renderFPS"]["detected"])
        self.assertEqual(receipt["render_resolution"], {"detected": [2560, 1440], "configured": [2560, 1440]})

    def test_measure_refuses_a_viewport_that_fell_back_to_the_default_render_resolution(self):
        applied = self.apply()
        self.windows["Console"].visible = True
        self.runtime.view.resolution = (1280, 720)
        with self.assertRaisesRegex(RuntimeError, r"render resolution detected \[1280, 720\] against configured \[2560, 1440\]"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        receipt = film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied, strict=False)
        self.assertEqual(receipt["status"], "failed")
        self.runtime.view.resolution = (2560, 1440)
        self.assertNotEqual(
            film_layout.layout_signature(receipt),
            film_layout.layout_signature(film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)),
        )

    def test_measure_refuses_hidden_console_visible_tabs_scrolling_director_or_missing_hud(self):
        applied = self.apply()
        self.windows["Console"].visible = False
        with self.assertRaisesRegex(RuntimeError, "Console is not visible"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        self.windows["Console"].visible = True
        self.windows["Content"].visible = True
        with self.assertRaisesRegex(RuntimeError, "Content is still visible"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        self.windows["Content"].visible = False
        self.runtime.director_scroll.scroll_y_max = 240.0
        with self.assertRaisesRegex(RuntimeError, "Director scrolls by 240 px"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        self.runtime.director_scroll.scroll_y_max = 0.0
        self.runtime.director_headroom = lambda: 3.0
        with self.assertRaisesRegex(RuntimeError, "3 px of headroom, under the 8 px"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        self.runtime.director_headroom = lambda: 40.0
        self.settings.set("/persistent/app/viewport/Viewport/hud/renderFPS/visible", True)
        with self.assertRaisesRegex(RuntimeError, "HUD renderFPS is still drawn over the viewport"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
        self.windows["Console"].height = 100.0
        self.settings.set("/persistent/app/viewport/Viewport/hud/renderFPS/visible", False)
        with self.assertRaisesRegex(RuntimeError, "under half the requested fraction"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)

    def test_non_strict_measure_reports_problems_and_signature_tracks_geometry(self):
        applied = self.apply()
        self.windows["Console"].visible = False
        receipt = film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied, strict=False)
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("Console is not visible", receipt["problems"])
        # a persisted PhysX mass display preference is a layout problem: selecting a body would query PhysX for properties the observatory owns
        from observatory.film_layout import PHYSX_MASS_DISPLAY_SETTING, physx_gizmo_check

        self.assertEqual(physx_gizmo_check(self.settings)["problems"], [])
        self.settings.set(PHYSX_MASS_DISPLAY_SETTING, 1)
        self.assertTrue(any("PhysX mass property display is 1" in p for p in physx_gizmo_check(self.settings)["problems"]))
        self.settings.set(PHYSX_MASS_DISPLAY_SETTING, 0)
        first = film_layout.layout_signature(receipt)
        self.runtime.director_scroll.scroll_y_max = 12.0
        second = film_layout.layout_signature(film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied, strict=False))
        self.assertNotEqual(first, second)
        third = film_layout.layout_signature(film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied, strict=False))
        self.assertEqual(second, third)

    def test_graphics_layout_hides_the_ui_and_measures_a_filling_viewport(self):
        import sys
        from unittest.mock import patch

        loaded = film_layout.load_layout(str(PACKAGE / "config/observatory/film_layout_graphics_v1.json"))
        self.assertEqual(loaded["spec"]["mode"], "graphics")
        self.windows["Viewport"] = Window(width=2560.0, height=1440.0)
        with patch.dict(sys.modules, {"observatory.inspectors": SimpleNamespace(enable_console_activity=lambda level="info": {"level": level})}):
            applied = film_layout.apply_film_layout(self.runtime, loaded["spec"], self.workspace, self.dock, self.settings)
        self.assertEqual(applied["mode"], "graphics")
        self.assertTrue(self.settings.get(film_layout.HIDE_UI_SETTING))
        self.assertTrue(self.settings.get("/persistent/app/viewport/Viewport/hud/renderFPS/visible"))
        self.assertFalse(self.settings.get("/persistent/app/viewport/Viewport/hud/deviceMemory/visible"))
        self.assertEqual(self.windows["Console"].docks, [], "the graphics layout touches no dock")
        receipt = film_layout.measure_film_layout(self.runtime, loaded["spec"], self.workspace, self.settings, applied)
        self.assertEqual(receipt["status"], "applied")
        self.assertEqual(receipt["mode"], "graphics")
        self.assertTrue(receipt["hide_ui"]["detected"])
        self.settings.set(film_layout.HIDE_UI_SETTING, False)
        with self.assertRaisesRegex(RuntimeError, "hide-UI is off"):
            film_layout.measure_film_layout(self.runtime, loaded["spec"], self.workspace, self.settings, applied)
        self.settings.set(film_layout.HIDE_UI_SETTING, True)
        self.windows["Viewport"].width = 1254.0
        with self.assertRaisesRegex(RuntimeError, "does not fill"):
            film_layout.measure_film_layout(self.runtime, loaded["spec"], self.workspace, self.settings, applied)
        # the application layout in turn refuses a session left in hide-UI
        self.windows["Viewport"] = Window(width=1600.0, height=1300.0)
        with patch.dict(sys.modules, {"observatory.inspectors": SimpleNamespace(enable_console_activity=lambda level="info": {"level": level})}):
            applied = film_layout.apply_film_layout(self.runtime, self.spec, self.workspace, self.dock, self.settings)
        self.assertFalse(self.settings.get(film_layout.HIDE_UI_SETTING))
        self.windows["Console"].visible = True
        self.settings.set(film_layout.HIDE_UI_SETTING, True)
        with self.assertRaisesRegex(RuntimeError, "hide-UI is on"):
            film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)

    def test_antialiasing_drift_fails_both_layouts_when_an_operator_is_pinned(self):
        import os
        import sys
        from unittest.mock import patch

        with patch.dict(os.environ, {"OBS_ANTIALIASING_OP": "1"}):
            self.settings.set(film_layout.AA_SETTING, 3)
            row, problem = film_layout.antialiasing_check(self.settings)
            self.assertEqual((row["configured"], row["detected"]), (1, 3))
            self.assertIn("antialiasing operator detected 3 against configured 1", problem)
            with patch.dict(sys.modules, {"observatory.inspectors": SimpleNamespace(enable_console_activity=lambda level="info": {"level": level})}):
                applied = film_layout.apply_film_layout(self.runtime, self.spec, self.workspace, self.dock, self.settings)
            self.windows["Console"].visible = True
            with self.assertRaisesRegex(RuntimeError, "antialiasing operator"):
                film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
            self.settings.set(film_layout.AA_SETTING, 1)
            receipt = film_layout.measure_film_layout(self.runtime, self.spec, self.workspace, self.settings, applied)
            self.assertEqual(receipt["antialiasing"], {"key": film_layout.AA_SETTING, "configured": 1, "detected": 1})
        with patch.dict(os.environ, {"OBS_ANTIALIASING_OP": "-1"}):
            self.settings.set(film_layout.AA_SETTING, 3)
            row, problem = film_layout.antialiasing_check(self.settings)
            self.assertIsNone(problem, "no pin means no contract")
            self.assertIsNone(row["configured"])

    def test_apply_requires_viewport_console_and_viewport_id(self):
        del self.windows["Console"]
        with self.assertRaisesRegex(RuntimeError, "Console window is required"):
            self.apply()
        self.windows["Console"] = Window()
        self.runtime.view = SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "viewport id"):
            self.apply()


if __name__ == "__main__":
    unittest.main()
