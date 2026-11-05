"""Exercise configured button routing and unavailable states without moving native windows."""

import itertools
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from observatory.director import (
    Control,
    build_director,
    control_groups,
    control_status,
    control_tooltip,
    director_columns,
    director_context,
    invoke_control,
    ocean_prerequisites,
    resize_director,
    update_director,  # noqa: F401  names reached through exec namespaces built from globals()
    veritas_focus_control,
)


class DirectorTests(unittest.TestCase):
    def setUp(self):
        study = Path(__file__).resolve().parents[2]
        self.config = json.loads((study / "config/observatory/observatory.json").read_text())
        self.targets = [body["name"] for body in self.config["bodies"]]
        self.surfaces = ["Earth", "Moon"]
        self.groups = control_groups(self.config, self.targets, self.surfaces)
        self.controls = [control for controls in self.groups.values() for control in controls]
        self.context = {
            "actions": {control.action for control in self.controls},
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "focus": self.targets[0],
            "active": dict.fromkeys(self.targets, True),
            "terrain_ready": True,
            "surface_targets": self.surfaces,
            "playing": False,
        }

    def test_resizing_keeps_columns_inside_the_available_dock_width(self):
        runtime = SimpleNamespace(
            window=SimpleNamespace(width=540.0, frame=SimpleNamespace(computed_width=373.0)),
            director_content=SimpleNamespace(width=0),
            director_grids=[SimpleNamespace(column_count=3)],
            director_grid_counts=[12],
        )
        resize_director(runtime, pixel=float)
        self.assertLessEqual(runtime.director_content.width, runtime.window.frame.computed_width)
        self.assertEqual(runtime.director_grids[0].column_count, director_columns(runtime.director_content.width))
        first_height = runtime.director_grids[0].height
        first_columns = runtime.director_grids[0].column_count
        runtime.window.frame.computed_width = 800.0
        resize_director(runtime, pixel=float)
        self.assertGreater(runtime.director_grids[0].column_count, first_columns)
        self.assertLess(runtime.director_grids[0].height, first_height)
        runtime.window.frame.computed_width = 150.0
        resize_director(runtime, pixel=float)
        self.assertEqual(runtime.director_grids[0].column_count, 1)

    def test_native_layout_builds_every_configured_control_in_a_narrow_dock(self):
        class Widget:
            def __init__(self, *args, **kwargs):
                self.__dict__.update(kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def clear(self):
                pass

        ui = types.ModuleType("omni.ui")
        for name in ("Button", "VGrid", "VStack", "HStack", "Label", "ScrollingFrame", "IntField", "FloatSlider", "CollapsableFrame", "Spacer", "Image"):
            setattr(ui, name, Widget)
        ui.FillPolicy = SimpleNamespace(PRESERVE_ASPECT_FIT=0)
        ui.Pixel = ui.Fraction = lambda value: value
        ui.SimpleIntModel = lambda value: SimpleNamespace(as_int=value)
        ui.SimpleFloatModel = lambda value: SimpleNamespace(as_float=value)
        ui.ScrollBarPolicy = SimpleNamespace(SCROLLBAR_ALWAYS_OFF=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "outputs/terrain").mkdir(parents=True)
            (root / "outputs/terrain/latest.json").write_text(json.dumps({"directory": directory}))
            (root / "manifest.json").write_text(json.dumps({"bodies": self.surfaces}))
            framed = [*self.targets, "L2", "EarthTelescopes"]
            runtime = SimpleNamespace(
                root=root,
                config=self.config,
                camera_presets=lambda: self.config["presets"],
                ref=SimpleNamespace(names=self.targets),
                targets=lambda: framed,
                year=2026,
                et=0.0,
                activity=Mock(),
                window=SimpleNamespace(width=315.0, frame=Widget(computed_width=315.0)),
            )
            with (
                patch.dict(
                    sys.modules,
                    {"omni": SimpleNamespace(ui=ui), "omni.ui": ui, "observatory.calendar_time": SimpleNamespace(coordinate=lambda *args: {"day": 0.0})},
                ),
                patch("observatory.director.update_director"),
            ):
                build_director(runtime)
            built = [control.identifier for control, widget in runtime.director_controls]
            expected = [control for controls in control_groups(self.config, framed, self.surfaces).values() for control in controls]
            self.assertCountEqual(built, [control.identifier for control in expected])
            self.assertEqual(len(built), len(set(built)))
            # the framing focus buttons the runtime exposes through targets() are built into the dock (D-293)
            self.assertIn("observatory:focus:L2", built)
            self.assertIn("observatory:focus:EarthTelescopes", built)
            resize_director(runtime, pixel=float)
            self.assertEqual(runtime.director_grids[0].column_count, 2)
            self.assertTrue(any(grid.column_count == 1 for grid in runtime.director_grids))
            self.assertEqual(runtime.activity_label.height, 0)
            self.assertIn("does not change simulation time", runtime.year_field.tooltip)
            self.assertIn("dragging alone does not advance physics", runtime.day_slider.tooltip)
            # every section frame is its header plus its rows, and follows its grid on resize
            from observatory.director import section_height

            for index, frame in runtime.director_grid_frames.items():
                self.assertEqual(frame.height, section_height(runtime.director_grids[index].height))
            from observatory.director import columns_height

            self.assertEqual(runtime.director_sections.height, columns_height(runtime))
            self.assertGreater(runtime.director_sections.height, max(frame.height for frame in runtime.director_grid_frames.values()) - 1)
            # every section fits its rows, so the headroom is the scrolling frame's height over its content height
            runtime.director_scroll.computed_height = 900.0
            runtime.director_content.computed_content_height = 862.5
            self.assertEqual(runtime.director_headroom(), 37.5)
            for control, widget in runtime.director_controls:
                self.assertEqual(widget.tooltip, control_tooltip(control, {"reason": ""}))
                self.assertLessEqual(len(widget.tooltip), 80)
                self.assertEqual(widget.identifier, control.identifier)
                self.assertIn("Button:disabled", widget.style)

    def test_section_columns_divide_the_dock_for_sectioned_grids_only(self):
        from observatory.director import section_columns

        runtime = SimpleNamespace(
            window=SimpleNamespace(width=1300.0, frame=SimpleNamespace(computed_width=1300.0)),
            director_content=SimpleNamespace(width=0),
            director_grids=[SimpleNamespace(column_count=1), SimpleNamespace(column_count=1)],
            director_grid_counts=[12, 12],
            director_grid_widths=[0.0, 0.0],
            director_grid_sectioned=[False, True],
        )
        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "3", "OBS_DIRECTOR_COLUMNS": "9"}):
            self.assertEqual(section_columns(), 3)
            resize_director(runtime, pixel=float)
        transport, sectioned = runtime.director_grids
        self.assertEqual(transport.column_count, 9)
        self.assertEqual(sectioned.column_count, 3)
        self.assertGreater(sectioned.height, transport.height)
        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "0"}):
            with self.assertRaises(ValueError):
                section_columns()

    def test_section_columns_follow_the_dock_width_and_a_crossing_rebuilds(self):
        from observatory import director
        from observatory.director import section_columns

        # three configured section columns need one button width (135 px) each: a 567 px half-width dock keeps three, a 300 px dock gets two, a 200 px dock one
        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "3"}):
            self.assertEqual(section_columns(200.0), 1)
            self.assertEqual(section_columns(300.0), 2)
            self.assertEqual(section_columns(567.0), 3)
            self.assertEqual(section_columns(1260.0), 3)
            self.assertEqual(section_columns(), 3)
        runtime = SimpleNamespace(
            window=SimpleNamespace(width=1300.0, frame=SimpleNamespace(computed_width=1300.0)),
            director_content=SimpleNamespace(width=0),
            director_content_width=547.0,
            director_section_columns=1,
            director_sections=object(),
            director_grids=[],
            director_grid_counts=[],
        )
        rebuilt = []
        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "3"}), patch.object(director, "build_director", lambda r: rebuilt.append(r)):
            resize_director(runtime, pixel=float)
        self.assertEqual(rebuilt, [runtime], "widening across a section boundary rebuilds the Director with more section columns")

    def test_a_rebuild_never_recurses_when_window_and_frame_widths_straddle_a_section_boundary(self):
        from observatory import director
        from observatory.director import director_available_width, section_columns

        # window 315 px (295 available: two sections) against a laid-out frame of 260 px (240 available: one section), the shape that recursed on session 48d4c321
        runtime = SimpleNamespace(
            window=SimpleNamespace(width=315.0, frame=SimpleNamespace(computed_width=260.0)),
            director_content=SimpleNamespace(width=0),
            director_content_width=547.0,
            director_section_columns=2,
            director_sections=object(),
            director_grids=[],
            director_grid_counts=[],
        )
        builds = []

        def build(r):
            builds.append(r)
            # the real build records the section count it laid out, then its own update resizes; a stale count must not rebuild again from inside
            r.director_content_width = None
            r.director_section_columns = 2
            director.resize_director(r, pixel=float)

        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "3"}), patch.object(director, "_build_director", build):
            self.assertEqual(director_available_width(runtime), 240.0)
            self.assertEqual(section_columns(director_available_width(runtime)), 1)
            director.resize_director(runtime, pixel=float)
        self.assertEqual(len(builds), 1, "one crossing is one rebuild, however the rebuild's own resize reads the width")
        self.assertFalse(runtime.director_building)

    def test_balanced_section_columns_keep_the_tallest_column_short(self):
        from observatory.director import balance_sections

        sections = [
            (f"S{i}", [Control(f"b{j}", "inspect", {"tool": "state"}) for j in range(n)]) for i, n in enumerate((6, 13, 2, 13, 21, 5, 5, 8, 2, 3, 12, 7))
        ]
        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "3", "OBS_DIRECTOR_COLUMNS": "6"}):
            assignment = balance_sections(sections, 1280.0, 24.0)
        self.assertEqual(len(assignment), 3)
        self.assertEqual(sorted(title for column in assignment for title, _ in column), sorted(title for title, _ in sections))
        heights = []
        for column in assignment:
            total = 0.0
            for _, controls in column:
                total += 30.0 + ((len(controls) + 2) // 3) * 24.0
            heights.append(total)
        self.assertLess(max(heights) - min(heights), 30.0 + 7 * 24.0)
        with patch.dict(os.environ, {"OBS_DIRECTOR_SECTION_COLUMNS": "1"}):
            single = balance_sections(sections, 540.0, 27.0)
        self.assertEqual([title for title, _ in single[0]], [title for title, _ in sections])

    def test_focus_buttons_cover_every_configured_target_once(self):
        controls = self.groups["Focus"]
        self.assertEqual([control.params["target"] for control in controls], [*self.targets, "VERITAS"])
        self.assertEqual(len({control.identifier for control in self.controls}), len(self.controls))

    def test_frames_and_presets_follow_configuration(self):
        self.assertEqual([control.params["preset"] for control in self.groups["Context & Views"]], self.config["presets"])
        self.assertEqual([control.params["frame"] for control in self.groups["Reference Frames"]], self.config["frames"])

    def test_veritas_focus_is_present_without_initialization_and_uses_shared_body_action(self):
        main = next(control for control in self.groups["Focus"] if control.params["target"] == "VERITAS")
        encounter = veritas_focus_control()
        self.assertEqual(main.display_label, "VERITAS H")
        self.assertEqual(encounter.display_label, "Focus VERITAS H")
        self.assertEqual(encounter.identifier, "observatory:focus:Focus VERITAS")
        self.assertEqual(main.params, {"target": "VERITAS", "preset": "body"})
        self.assertEqual(encounter.params, main.params)
        self.assertFalse(control_status(main, self.context)["enabled"])
        active = {**self.context, "active": {**self.context["active"], "VERITAS": True}, "encounter": {"active": True}}
        self.assertTrue(control_status(main, active)["enabled"])
        self.assertFalse(control_status(main, {**active, "encounter": {"active": False}})["enabled"])
        self.assertEqual(
            len([c for c in control_groups(self.config, [*self.targets, "VERITAS"], self.surfaces)["Focus"] if c.params["target"] == "VERITAS"]), 1
        )
        calls = []
        runtime = SimpleNamespace(dispatch=lambda action, **params: calls.append((action, params)))
        for control in (main, encounter):
            invoke_control(runtime, control)
        self.assertEqual(calls[0], calls[1])

    def test_focus_help_distinguishes_external_geometry_from_mounted_camera(self):
        external = veritas_focus_control()
        onboard = Control("VERITAS camera", "focus", {"target": "VERITAS", "preset": "inspector_camera"})
        self.assertIn("external view of its geometry", external.help)
        self.assertIn("distinct from the mounted onboard inspection camera", external.help)
        self.assertIn("viewpoint of the first declared mounted inspection camera", onboard.help)
        self.assertIn("including its optical and exposure settings", onboard.help)
        self.assertIn("Calibrated sensor outputs require", onboard.help)
        for control in (external, onboard):
            self.assertIn("simulation time and physical state are unchanged", control.help)
            self.assertTrue(control_tooltip(control, {"reason": "Initialize the encounter."}).endswith("Unavailable: Initialize the encounter"))
        self.assertEqual(external.identifier, "observatory:focus:Focus VERITAS")
        self.assertEqual(external.params, {"target": "VERITAS", "preset": "body"})
        self.assertEqual(onboard.identifier, "observatory:focus:VERITAS camera")
        self.assertEqual(onboard.params, {"target": "VERITAS", "preset": "inspector_camera"})

    def test_titles_change_display_only_and_preserve_acronyms_and_existing_identifiers(self):
        for label, action, params, expected in (
            ("Zoom in", "zoom", {"factor": 0.5}, "Zoom In"),
            ("Set year", "year", {}, "Set Year"),
            ("JWST boresight", "focus", {"target": "JWST", "preset": "sky"}, "JWST Boresight"),
            ("Capture RGB + data", "capture", {}, "Capture RGB + Data"),
            ("Abort and retreat", "encounter_abort", {}, "Abort And Retreat"),
            ("sun earth rotating", "frame", {"frame": "sun_earth_rotating"}, "Sun Earth Rotating"),
        ):
            control = Control(label, action, params)
            self.assertEqual(control.display_label, expected)
            self.assertEqual(control.identifier, f"observatory:{action}:{label}")

    def test_camera_sections_name_actions_only_and_keep_distinct_identities(self):
        from observatory.director import conditional_controls

        paths = ("/World/Inspector/StarboardNavigation", "/World/Inspector/PortNavigation")
        groups = conditional_controls(paths, geometry=False)
        identifiers = [c.identifier for controls in groups.values() for c in controls]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        for path in paths:
            name = path.rsplit("/", 1)[-1]
            self.assertEqual([c.label for c in groups[name]], ["View", "Capture", "Record", "Restore calibration"])
            self.assertTrue(all(c.params["camera_path"] == path for c in groups[name]))
            self.assertEqual(groups[name][0].params, {"target": "VERITAS", "preset": "inspector_camera", "camera_path": path})
        snapshots = groups["VERITAS Snapshots"]
        self.assertEqual([c.label for c in snapshots], ["StarboardNavigation", "PortNavigation", "Current view"])
        # every camera and snapshot label fits the narrowest section column measured on the demo Director (161.7 px of a 552 px dock, session 8ac60710) at the launch's own estimate
        from observatory.layout import config_dir

        launch = json.loads((config_dir() / "director_launch_env.json").read_text())
        launch = launch.get("environment", launch)
        character, padding = float(launch["OBS_DIRECTOR_CHARACTER_WIDTH"]), float(launch["OBS_DIRECTOR_BUTTON_PADDING"])
        for control in [*snapshots, *groups["StarboardNavigation"]]:
            self.assertLessEqual(len(control.display_label) * character + padding, 161.7, control.display_label)

    def test_all_buttons_explain_effects_and_disabled_help_keeps_the_explanation(self):
        controls = [
            *self.controls,
            Control("Initialize encounter", "encounter", {"running": True}),
            Control("Stop encounter", "encounter", {"running": False}),
            Control("Abort and retreat", "encounter_abort"),
            Control("Recover rejected interval", "encounter_recover"),
            Control("Check vehicle geometry", "inspector_geometry"),
            Control("Restore vehicle geometry", "inspector_geometry", {"restore": True}),
            Control("Capture", "capture", {"camera_path": "/World/Inspector/PortNavigation"}),
            Control("Record", "record_sequence", {"running": True, "camera_path": "/World/Inspector/PortNavigation", "sampling": "encounter"}),
            Control("Restore calibration", "camera_calibration", {"camera_path": "/World/Inspector/PortNavigation"}),
        ]
        for control in controls:
            with self.subTest(control=control.identifier):
                self.assertGreater(len(control.help.split()), 8)
                # the tooltip is one short line of the help plus one short line of the reason; the full help stays on the control record
                tooltip = control_tooltip(control, {"reason": "World is busy."})
                first, unavailable = tooltip.split("\n")
                self.assertTrue(control.help.startswith(first[: min(len(first), 20)]))
                self.assertLessEqual(len(first), 80)
                self.assertEqual(unavailable, "Unavailable: World is busy")
        reference = next(c for c in self.controls if c.action == "mode" and c.params["mode"] == "reference")
        self.assertIn("not active", reference.help)
        physical = next(c for c in self.controls if c.action == "sky" and not c.params["enhanced"])
        self.assertIn("does not reset camera exposure", physical.help)
        ocean = next(c for c in self.controls if c.action == "ocean" and c.params)
        self.assertIn("separately from simulation time", ocean.help)

    def test_telescope_sky_buttons_use_configured_targets_and_shared_focus_action(self):
        names = [body["name"] for body in self.config["bodies"] if "state_file" in body]
        controls = self.groups["Telescope Sky"]
        self.assertEqual([control.params for control in controls], [{"target": name, "preset": "sky"} for name in names])
        self.assertTrue(all(control.action == "focus" for control in controls))

    def test_physics_authoring_prerequisite_matches_actions_without_blocking_navigation(self):
        reason = "Finish and close Physics Inspector and wait for owner cleanup."
        context = {
            **self.context,
            "inspection_prerequisites": {
                "physics_authoring": {"blocked": True, "reason": reason},
                "physics_inspector_open": "Pause and settle world propagation.",
            },
        }
        for action in ("play", "step", "seek", "reset", "capture", "record_sequence"):
            status = control_status(Control(action, action), context)
            self.assertFalse(status["enabled"])
            self.assertEqual(status["reason"], reason)
        for control in self.groups["Navigation"]:
            self.assertTrue(control_status(control, context)["enabled"])
        self.assertTrue(control_status(Control("Pause", "pause"), context)["enabled"])
        self.assertTrue(control_status(Control("Stop recording", "record_sequence", {"running": False}), context)["enabled"])
        status = control_status(Control("Physics Inspector", "inspect", {"tool": "physics_inspector"}), context)
        self.assertEqual(status["reason"], "Pause and settle world propagation.")
        self.assertTrue(control_status(Control("Physics Debug", "inspect", {"tool": "physics"}), context)["enabled"])

    def test_terminal_encounter_explains_unavailable_advancement_but_preserves_review(self):
        for status in ("complete", "aborted", "failed"):
            context = {
                **self.context,
                "actions": self.context["actions"] | {"encounter", "encounter_abort"},
                "encounter": {"active": True, "status": status, "phase": "retreat_complete"},
            }
            for action in ("play", "step", "encounter_abort", "record_sequence"):
                result = control_status(Control(action, action), context)
                self.assertFalse(result["enabled"])
                self.assertIn(status, result["reason"])
                self.assertIn("Reset", result["reason"])
            for control in (
                Control("Pause", "pause"),
                Control("Reset", "reset"),
                Control("Capture", "capture"),
                Control("Stop recording", "record_sequence", {"running": False}),
                Control("Stop encounter", "encounter", {"running": False}),
                *self.groups["Navigation"],
            ):
                self.assertTrue(control_status(control, context)["enabled"], control.label)
        active = {
            **self.context,
            "actions": self.context["actions"] | {"encounter", "encounter_abort"},
            "encounter": {"active": True, "status": "running", "phase": "survey"},
        }
        for action in ("play", "step", "encounter_abort"):
            self.assertTrue(control_status(Control(action, action, {"seconds": 1.0} if action == "step" else {}), active)["enabled"])

    def test_navigation_is_available_for_every_active_target_and_reference_frame(self):
        for target, frame, playing, renderer in itertools.product(self.targets, self.config["frames"], (False, True), ("realtime", "pathtraced")):
            context = {**self.context, "focus": target, "reference_frame": frame, "playing": playing, "renderer": renderer}
            for control in self.groups["Navigation"]:
                with self.subTest(target=target, frame=frame, playing=playing, renderer=renderer, action=control.action):
                    self.assertTrue(control_status(control, context)["enabled"])

    def test_camera_tour_remains_available_under_active_terminal_and_external_ownership(self):
        for status, external in itertools.product(("running", "complete", "aborted", "failed"), (False, True)):
            context = {**self.context, "external_owner": external, "encounter": {"active": True, "status": status}}
            for running in (True, False):
                with self.subTest(status=status, external=external, running=running):
                    self.assertTrue(control_status(Control("Tour", "tour", {"running": running}), context)["enabled"])
            for action in ("year", "mode", "reseed", "seek"):
                with self.subTest(action=action, status=status, external=external):
                    self.assertFalse(control_status(Control(action, action), context)["enabled"])
        for flag in ("capture_active", "recording_active", "provider_transition"):
            self.assertFalse(control_status(Control("Tour", "tour", {"running": True}), {**self.context, flag: True})["enabled"])

    def test_each_button_dispatches_its_own_arguments_and_button_source(self):
        calls = []
        runtime = SimpleNamespace(
            year_model=SimpleNamespace(as_int=2028), day_model=SimpleNamespace(as_float=123.5), dispatch=lambda action, **kwargs: calls.append((action, kwargs))
        )
        for control in self.controls:
            invoke_control(runtime, control)
            action, params = calls[-1]
            expected = dict(control.params)
            if control.model:
                argument, model, attribute = control.model
                expected[argument] = getattr(getattr(runtime, model), attribute)
            self.assertEqual(action, control.action)
            self.assertEqual(params, {"source": "button", **expected})
        self.assertEqual(len(calls), len(self.controls))

    def test_field_values_are_read_at_click_time(self):
        calls = []
        runtime = SimpleNamespace(year_model=SimpleNamespace(as_int=2026), dispatch=lambda action, **params: calls.append(params))
        control = next(control for control in self.controls if control.action == "year")
        invoke_control(runtime, control)
        runtime.year_model.as_int = 2028
        invoke_control(runtime, control)
        self.assertEqual([call["value"] for call in calls], [2026, 2028])

    def test_stale_encounter_selection_exposes_its_actionable_prerequisite(self):
        control = Control("Init encounter", "encounter", {"running": True})
        reason = "Saved VERITAS selection rejected: configuration bytes changed. Initialize explicitly with reviewed manifest and config paths."
        status = control_status(
            control,
            {
                **self.context,
                "actions": self.context["actions"] | {"encounter"},
                "encounter": {"active": False, "configured": False, "selection_error": reason},
            },
        )
        self.assertFalse(status["enabled"])
        self.assertEqual(status["reason"], reason)

    def test_startup_and_halted_runtime_keep_diagnostics_available(self):
        for change in ({"ready": False}, {"update_active": False}):
            context = {**self.context, **change}
            for control in self.controls:
                state = control_status(control, context)
                self.assertEqual(state["enabled"], control.action in ("inspect", "script_editor"))
                if not state["enabled"]:
                    self.assertTrue(state["reason"])

    def test_recording_and_capture_keep_stop_and_diagnostics_available(self):
        for key in ("recording_active", "capture_active"):
            context = {**self.context, key: True}
            for control in self.controls:
                expected = (
                    control.action in ("inspect", "script_editor", "pause", "reset")
                    or control.action == "record_sequence"
                    and control.params.get("running") is False
                )
                self.assertEqual(control_status(control, context)["enabled"], expected)

    def test_ocean_controls_keep_observation_dates_explicit(self):
        import numpy as np

        terrain = SimpleNamespace(
            ocean_service=SimpleNamespace(wind=SimpleNamespace(times=np.array(["2025-09-01T00:30", "2025-09-30T23:30"], dtype="datetime64[us]"))),
            ocean_request=None,
            ocean_future=None,
            ocean_apply_queue=[],
        )
        runtime = SimpleNamespace(terrain=terrain, snapshot={"clock": {"utc": "2026-09-17T00:00:03.083"}})
        context = {**self.context, "ocean": ocean_prerequisites(runtime)}
        actual = Control("Ocean at simulation date", "ocean")
        reference = Control("Dated ocean reference", "ocean", {"reference_utc": "nearest"})
        self.assertIn("2025-09", control_status(actual, context)["reason"])
        self.assertTrue(control_status(reference, context)["enabled"])
        runtime.snapshot["clock"]["utc"] = "2025-09-15T00:00:00"
        self.assertTrue(control_status(actual, {**context, "ocean": ocean_prerequisites(runtime)})["enabled"])
        terrain.ocean_request = {}
        for control in (actual, reference):
            self.assertFalse(control_status(control, {**context, "ocean": ocean_prerequisites(runtime)})["enabled"])
        terrain.ocean_request = None
        terrain.ocean_selection_error = "Saved ocean source checksum changed."
        for control in (actual, reference):
            state = control_status(control, {**context, "ocean": ocean_prerequisites(runtime)})
            self.assertFalse(state["enabled"])
            self.assertIn("checksum changed", state["reason"])
            self.assertIn("explicit observation date", state["reason"])

    def test_pending_physics_blocks_epoch_changes_but_allows_navigation(self):
        context = {**self.context, "physics_pending": True}
        for control in self.groups["Navigation"]:
            self.assertTrue(control_status(control, context)["enabled"])
        for action in ("seek", "year", "mode", "reseed", "step"):
            for control in (item for item in self.controls if item.action == action):
                self.assertFalse(control_status(control, context)["enabled"])

    def test_encounter_initialization_explains_active_and_unsettled_prerequisites(self):
        start = Control("Initialize encounter", "encounter", {"running": True})
        stop = Control("Stop encounter", "encounter", {"running": False})
        context = {
            **self.context,
            "actions": self.context["actions"] | {"encounter"},
            "encounter": {"configured": True, "active": False, "lifecycle": None, "busy": False},
        }
        self.assertTrue(control_status(start, context)["enabled"])
        self.assertFalse(control_status(stop, context)["enabled"])
        active = {**context, "encounter": {**context["encounter"], "active": True}}
        self.assertIn("already active", control_status(start, active)["reason"])
        self.assertTrue(control_status(stop, active)["enabled"])
        for lifecycle in ("initializing", "stopping", "resetting"):
            pending = {**active, "encounter": {**active["encounter"], "lifecycle": lifecycle}}
            for control in (start, stop):
                self.assertFalse(control_status(control, pending)["enabled"])
        for key in ("playing", "physics_pending", "transition_active"):
            self.assertIn("Pause first", control_status(start, {**context, key: True})["reason"])

    def test_inactive_target_and_unsupported_surface_explain_prerequisites(self):
        for name in self.targets:
            context = {**self.context, "active": {**self.context["active"], name: False}}
            focus = next(control for control in self.groups["Focus"] if control.params["target"] == name)
            self.assertIn(name, control_status(focus, context)["reason"])
        surface = next(control for control in self.groups["Context & Views"] if control.params["preset"] == "surface")
        for target in self.targets:
            self.assertEqual(control_status(surface, {**self.context, "focus": target})["enabled"], target in self.surfaces)
        self.assertIn("terrain readiness", control_status(surface, {**self.context, "focus": self.surfaces[0], "terrain_ready": False})["reason"])

    def test_unregistered_actions_and_unavailable_inspectors_are_explicit(self):
        self.assertFalse(control_status(Control("Missing", "missing"), self.context)["enabled"])
        control = Control("physics", "inspect", {"tool": "physics"})
        reason = "Installed physics window is unavailable."
        self.assertEqual(control_status(control, {**self.context, "unavailable_inspectors": {"physics": reason}})["reason"], reason)

    def test_recording_requires_settled_camera_and_paused_sequence(self):
        capture = next(control for control in self.controls if control.action == "capture")
        sequence = next(control for control in self.controls if control.action == "record_sequence" and control.params["running"])
        for key in ("transition_active", "tour_active", "flyover_active", "recorder_busy"):
            for control in (capture, sequence):
                self.assertFalse(control_status(control, {**self.context, key: True})["enabled"])
        self.assertFalse(control_status(sequence, {**self.context, "playing": True})["enabled"])

    def test_director_context_supports_initialization_before_optional_services(self):
        runtime = SimpleNamespace(
            actions=self.context["actions"],
            first_frame={},
            sub=None,
            capture_hold=None,
            calendar_task=None,
            physics=SimpleNamespace(future=None),
            focus=self.targets[0],
            snapshot={"active": [True] * len(self.targets)},
            ref=SimpleNamespace(names=self.targets, crafts={}),
            playing=False,
            transition=None,
            tour=None,
            flyover=None,
            director_surface_targets=self.surfaces,
        )
        with patch("observatory.inspectors.inspection_prerequisites", return_value={}):
            context = director_context(runtime)
        self.assertFalse(context["ready"])
        self.assertFalse(context["terrain_ready"])
        self.assertFalse(context["recording_active"])
        self.assertEqual(context["surface_targets"], self.surfaces)

    def test_telescope_views_explain_non_telescope_prerequisites(self):
        from observatory.telescope_views import PRESETS

        context = {**self.context, "telescope_presets": PRESETS, "telescope_targets": ("JWST", "Roman")}
        for preset in PRESETS:
            control = Control(preset, "preset", {"preset": preset})
            self.assertFalse(control_status(control, {**context, "focus": "Earth"})["enabled"])
            self.assertTrue(control_status(control, {**context, "focus": "JWST"})["enabled"])


if __name__ == "__main__":
    unittest.main()


class SceneControlTests(unittest.TestCase):
    def test_scene_controls_exist_with_short_help_and_gate_on_the_adapter(self):
        from observatory.director import control_groups, control_status, control_tooltip

        groups = control_groups({"presets": ["body"], "frames": ["heliocentric"], "bodies": []}, ["Earth"], [])
        scenes = groups["Demo Scenes"]
        self.assertEqual([c.label for c in scenes], ["Reset", "Demo Day", "Inspect JWST", "Inspect Roman"])
        self.assertEqual([c.params["name"] for c in scenes], ["day_zero", "demo_day", "inspect_jwst", "inspect_roman"])
        base = {
            "actions": {"scene"},
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "active": {},
            "focus": "Earth",
            "surface_targets": [],
            "terrain_ready": False,
            "encounter": {"configured": True, "active": False},
        }
        for control in scenes:
            self.assertEqual(control_status(control, base)["enabled"], True)
            self.assertLessEqual(len(control_tooltip(control, {"reason": ""})), 80)
        self.assertIn("adapter", control_status(scenes[0], {**base, "encounter": {"configured": False}})["reason"])

    def test_scene_scripts_load_and_name_their_scene(self):
        from observatory.film import load_script

        for name, chapters in (("scene_day_zero_v1", 1), ("scene_demo_day_v1", 1), ("scene_inspect_jwst_v1", 2), ("scene_inspect_roman_v1", 2)):
            loaded = load_script(name)
            self.assertEqual(len(loaded["script"]["chapters"]), chapters)
            first = loaded["script"]["chapters"][0]["actions"]
            self.assertEqual(first[1], ["mission", {"running": True}], "every scene starts from the recorded mission")


class VeritasPanelTests(unittest.TestCase):
    def setUp(self):
        from observatory.director import veritas_controls

        self.mount = "/World/Inspector/Sensors/PortNavigation"
        self.groups = veritas_controls((self.mount,))
        self.controls = [control for controls in self.groups.values() for control in controls]
        self.context = {
            "actions": {"veritas_lamp", "veritas_array", "veritas_flight", "capture"},
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "focus": "JWST",
            "active": {"JWST": True, "VERITAS": True},
            "terrain_ready": True,
            "surface_targets": [],
            "playing": False,
            "veritas_actuators": {"articulated": True},
            "encounter": {"active": True, "configured": True, "status": "running", "phase": "survey"},
        }

    def control(self, label):
        return next(control for control in self.controls if control.label == label)

    def test_every_lamp_and_wing_has_its_own_controls_and_every_identifier_is_unique(self):
        from observatory.veritas_actuators import LAMPS

        self.assertEqual(list(self.groups), ["VERITAS Lamps", "VERITAS Arrays", "VERITAS Flight", "VERITAS Snapshots"])
        self.assertEqual(len({control.identifier for control in self.controls}), len(self.controls))
        lamps = self.groups["VERITAS Lamps"]
        self.assertEqual(sorted(c.params["lamp"] for c in lamps if c.params.get("on") == "toggle"), sorted(LAMPS))
        self.assertEqual(sorted(c.params["lamp"] for c in lamps if c.params.get("select")), sorted(LAMPS))
        for wing in ("Left", "Right"):
            self.assertEqual(
                {c.params["mode"] for c in self.groups["VERITAS Arrays"] if c.params.get("wing") == wing and "mode" in c.params}, {"open", "close"}
            )
        # aft folds each wing toward its closed side, which is opposite in sign for the two wings
        self.assertGreater(self.control("Left wing aft").params["step_deg"], 0.0)
        self.assertLess(self.control("Right wing aft").params["step_deg"], 0.0)
        self.assertEqual(self.control("PortNavigation").params, {"camera_path": self.mount})

    def test_lamps_and_wings_need_veritas_present_and_an_articulated_adapter(self):
        toggle = self.control("left top light")
        self.assertEqual(toggle.params, {"lamp": "LeftTop", "on": "toggle"})
        self.assertTrue(control_status(toggle, self.context)["enabled"], control_status(toggle, self.context)["reason"])
        absent = {**self.context, "active": {"JWST": True, "VERITAS": False}}
        self.assertIn("initialize an encounter", control_status(toggle, absent)["reason"])
        legacy = {**self.context, "veritas_actuators": {"articulated": False}}
        self.assertIn("v5 adapter", control_status(self.control("Close both wings"), legacy)["reason"])
        pending = {**self.context, "physics_pending": True}
        self.assertIn("pending physical snapshot", control_status(self.control("Open both wings"), pending)["reason"])

    def test_hand_flight_needs_the_proximity_controller_and_resume_needs_hand_flight(self):
        forward = self.control("Fly forward")
        resume = self.control("Resume survey")
        self.assertTrue(control_status(forward, self.context)["enabled"], control_status(forward, self.context)["reason"])
        self.assertIn("Resume applies", control_status(resume, self.context)["reason"])
        flying = {**self.context, "encounter": {**self.context["encounter"], "phase": "operator"}}
        self.assertTrue(control_status(resume, flying)["enabled"], control_status(resume, flying)["reason"])
        recorded = {**self.context, "encounter": {"active": True, "recorded": True, "solver_owned": False, "status": "running", "phase": "cruise"}}
        self.assertIn("proximity controller", control_status(forward, recorded)["reason"])
        retreating = {**self.context, "encounter": {**self.context["encounter"], "phase": "retreat"}}
        self.assertIn("outside retreat", control_status(forward, retreating)["reason"])

    def test_buttons_show_the_lamp_and_wing_state_they_command(self):
        from observatory.presentation import selected_control
        from observatory.veritas_actuators import LAMPS

        lamps = {name: {"on": name == LAMPS[0], "selected": name == LAMPS[1]} for name in LAMPS}
        context = {
            "focus": "JWST",
            "playing": False,
            "veritas_actuators": {"articulated": True, "lamps": lamps, "wings": {"Left": {"mode": "closed"}, "Right": {"mode": "track"}}},
        }
        toggles = {c.params["lamp"]: c for c in self.groups["VERITAS Lamps"] if c.params.get("on") == "toggle"}
        selects = {c.params["lamp"]: c for c in self.groups["VERITAS Lamps"] if c.params.get("select")}
        self.assertEqual([selected_control(toggles[name], context) for name in LAMPS], [True, False, False, False])
        self.assertEqual([selected_control(selects[name], context) for name in LAMPS], [False, True, False, False])
        self.assertTrue(selected_control(self.control("Close left wing"), context))
        self.assertTrue(selected_control(self.control("Open right wing"), context))
        self.assertFalse(selected_control(self.control("Close both wings"), context))
