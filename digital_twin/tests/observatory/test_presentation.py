"""Verify display-only palette ownership and source-defined control documentation."""

import ast
import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from observatory.director import Control, declared_camera_paths, director_catalog
from observatory.presentation import button_style, presentation_palette, selected_control, target_color, target_label, title_label, ui_color

STUDY = Path(__file__).resolve().parents[2]


class PresentationTests(unittest.TestCase):
    def tearDown(self):
        presentation_palette.cache_clear()

    def test_approved_palette_is_independent_of_physics_configuration(self):
        expected = {
            "VERITAS": "#A51C30",
            "JWST": "#76B900",
            "Roman": "#FFFFFF",
            "Sun": "#FFD166",
            "Mercury": "#9A9A9A",
            "Venus": "#D6B98C",
            "Earth": "#3D8BFF",
            "Moon": "#B8BCC2",
            "Mars": "#C65A3A",
            "Jupiter": "#B98768",
            "Saturn": "#C9B77D",
            "Uranus": "#79D4D8",
            "Neptune": "#496DDF",
            "L2": "#E0C36A",
            "EarthTelescopes": "#5AA7E8",
        }
        physical = (STUDY / "config/observatory/observatory.json").read_bytes()
        palette = presentation_palette()
        self.assertEqual(palette["targets"], expected)
        self.assertEqual(palette["source"]["sha256"], hashlib.sha256(Path(palette["source"]["path"]).read_bytes()).hexdigest())
        for name, color in expected.items():
            self.assertEqual(target_color(name), tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)))
        self.assertEqual((STUDY / "config/observatory/observatory.json").read_bytes(), physical)
        self.assertEqual(ui_color("#A51C30"), 0xFF301CA5)

    def test_explicit_retained_palette_path_is_pinned_at_load_and_invalid_color_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "palette.json"
            source = (STUDY / "config/observatory/director_palette.json").read_bytes()
            path.write_bytes(source)
            with patch.dict(os.environ, {"OBS_PRESENTATION_PALETTE": str(path)}):
                presentation_palette.cache_clear()
                palette = presentation_palette()
                self.assertEqual(palette["source"]["path"], str(path))
                broken = json.loads(source)
                broken["targets"]["Sun"] = "yellow"
                path.write_text(json.dumps(broken))
                self.assertEqual(presentation_palette()["source"]["sha256"], hashlib.sha256(source).hexdigest())
                presentation_palette.cache_clear()
                with self.assertRaisesRegex(ValueError, "invalid presentation color"):
                    presentation_palette()

    def test_acronyms_rates_and_internal_names_keep_their_meaning(self):
        self.assertEqual(title_label("JWST boresight"), "JWST Boresight")
        self.assertEqual(title_label("RTX path traced"), "RTX Path Traced")
        self.assertEqual(title_label("Capture RGB + data"), "Capture RGB + Data")
        self.assertEqual(title_label("Capture PortNavigation"), "Capture Port Navigation")
        self.assertEqual(title_label("Slow 0.1x"), "Slow 0.1x")
        self.assertEqual(title_label("sun_earth_rotating"), "Sun Earth Rotating")
        self.assertEqual(target_label("VERITAS"), "VERITAS H")
        self.assertEqual(Control("VERITAS", "focus", {"target": "VERITAS", "preset": "body"}).identifier, "observatory:focus:VERITAS")

    def test_target_and_category_styles_keep_readable_labels_and_all_interaction_states(self):
        for target in ("VERITAS", "JWST", "Roman", "Sun"):
            control = Control(target, "focus", {"target": target})
            style = button_style(control, "Focus")
            self.assertEqual(style["Button"]["border_color"], ui_color(presentation_palette()["targets"][target]))
            self.assertEqual(style["Button.Label"]["color"], ui_color("#E8E8E8"))
            self.assertEqual(style["Button:disabled"]["border_color"], ui_color(presentation_palette()["targets"][target]))
            for state in ("Button:hovered", "Button:pressed", "Button:disabled", "Button.Label:disabled"):
                self.assertIn(state, style)
            selected = button_style(control, "Focus", True)
            self.assertNotEqual(style["Button"]["background_color"], selected["Button"]["background_color"])
        self.assertEqual(button_style(Control("Play", "play"), "Transport")["Button"]["border_color"], ui_color("#76B900"))

    def test_selection_uses_existing_state_without_changing_it(self):
        context = {"focus": "JWST", "playing": False, "rate": 1.0, "reference_frame": "heliocentric", "preset": "body", "mode": "dynamics"}
        before = copy.deepcopy(context)
        self.assertTrue(selected_control(Control("JWST", "focus", {"target": "JWST"}), context))
        self.assertTrue(selected_control(Control("Pause", "pause"), context))
        self.assertFalse(selected_control(Control("Play", "play"), context))
        self.assertTrue(selected_control(Control("Realtime", "rate", {"value": 1.0}), context))
        self.assertTrue(selected_control(Control("Dynamics", "mode", {"mode": "dynamics"}), context))
        self.assertEqual(context, before)

    def test_overlay_palette_recolors_existing_widgets_without_replacing_geometry(self):
        path = STUDY / "src/observatory/overlay.py"
        tree = ast.parse(path.read_text())
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Overlay")
        method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "apply_palette")
        namespace = {
            "target_color": target_color,
            "presentation_palette": presentation_palette,
            "ui": SimpleNamespace(color=lambda *args: args),
            "knob": lambda name, default: default,
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        names = list(presentation_palette()["targets"])
        names.remove("VERITAS")
        labels = [(object(), SimpleNamespace(color=None)) for _ in range(len(names) + 2)]
        leaders = [SimpleNamespace(color=None) for _ in labels]
        runtime = SimpleNamespace(ref=SimpleNamespace(names=names), snapshot=object(), stage=object())
        overlay = SimpleNamespace(runtime=runtime, labels=labels, leaders=leaders)
        snapshot = runtime.snapshot
        stage = runtime.stage
        namespace["apply_palette"](overlay)
        self.assertIs(runtime.snapshot, snapshot)
        self.assertIs(runtime.stage, stage)
        self.assertIs(overlay.labels, labels)
        for index, name in enumerate([*names, "Sun", "VERITAS"]):
            self.assertEqual(labels[index][1].color, (*target_color(name), 1.0))
            self.assertEqual(leaders[index].color, (*target_color(name), 0.6))
        self.assertNotIn("body['color']", path.read_text())
        self.assertNotIn("OBS_INSPECTOR_PATH_RED", path.read_text())

    def test_declared_mounts_require_checksummed_engineering_without_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "engineering.json"
            path.write_text(
                json.dumps({"schema": "observatory-veritas-derived-v2", "camera": {"mounts": [{"name": "PortNavigation"}, {"name": "StarboardNavigation"}]}})
            )
            record = {"engineering": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
            runtime = SimpleNamespace(encounter=SimpleNamespace(receipt=None, selection_record=record))
            paths, metadata = declared_camera_paths(runtime)
            self.assertEqual(paths, ("/World/Inspector/Sensors/PortNavigation", "/World/Inspector/Sensors/StarboardNavigation"))
            self.assertIn("not initialized", metadata["source"])
            self.assertIsNone(runtime.encounter.receipt)
            path.write_text("{}")
            paths, metadata = declared_camera_paths(runtime)
            self.assertEqual(paths, ())
            self.assertIn("checksum", metadata["unavailable"])

    def test_capabilities_add_catalog_without_changing_existing_fields(self):
        path = STUDY / "src/exts/dt.solar.observatory/dt_solar_observatory/entrypoint.py"
        tree = ast.parse(path.read_text())
        assignment = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and target.slice.value == "observatory.capabilities"
                for target in node.targets
            )
        )
        names = ["Sun", "Earth", "JWST"]
        runtime = SimpleNamespace(
            session="session-a",
            actions={"pause": object()},
            ref=SimpleNamespace(names=names),
            config={"frames": ["heliocentric"]},
            camera_presets=lambda: ["body"],
            first_frame=True,
            capture_hold=False,
            terrain=SimpleNamespace(ready=True, factory=SimpleNamespace(models={"Earth": object()})),
            snapshot={"active": [True, True, False]},
        )
        extension = SimpleNamespace(runtime=runtime, _registry={"existing": object()})
        catalog = {"schema": "observatory-director-catalog-v1"}
        namespace = {
            "self": extension,
            "action_parameters": lambda actions: {"pause": "existing contract"},
            "director": SimpleNamespace(director_catalog=lambda owner: catalog if owner is runtime else None),
        }
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(path), "exec"), namespace)
        value = extension._registry["observatory.capabilities"]()
        self.assertEqual(
            value,
            {
                "presentation": catalog,
                "status": "success",
                "session": "session-a",
                "commands": ["existing", "observatory.capabilities"],
                "actions": ["pause"],
                "action_parameters": {"pause": "existing contract"},
                "targets": names,
                "frames": ["heliocentric"],
                "presets": ["body"],
                "prerequisites": {
                    "ready": True,
                    "capture_active": False,
                    "terrain_ready": True,
                    "active_targets": ["Sun", "Earth"],
                    "surface_targets": ["Earth"],
                },
            },
        )

    def test_catalog_contains_uninitialized_conditional_controls_with_honest_limits(self):
        config = json.loads((STUDY / "config/observatory/observatory.json").read_text())
        names = [body["name"] for body in config["bodies"]]
        runtime = SimpleNamespace(
            root=Path("/private/attempt"),
            config=config,
            ref=SimpleNamespace(names=names),
            targets=lambda: [*names, "L2", "EarthTelescopes"],
            camera_presets=lambda: config["presets"],
            encounter=SimpleNamespace(receipt=None, selection_record=None),
        )
        actions = {
            "play",
            "pause",
            "reset",
            "step",
            "year",
            "mode",
            "seek",
            "rate",
            "focus",
            "preset",
            "zoom",
            "orbit",
            "pan",
            "follow",
            "navigation_tool",
            "tour",
            "flyover",
            "frame",
            "paths",
            "design_paths",
            "sky",
            "exposure",
            "ocean",
            "inspect",
            "script_editor",
            "capture",
            "record_sequence",
            "reseed",
            "renderer",
            "encounter",
            "encounter_abort",
            "encounter_recover",
            "inspector_geometry",
            "camera_calibration",
        }
        context = {
            "actions": actions,
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "focus": "Sun",
            "active": dict.fromkeys(names, True),
            "terrain_ready": True,
            "surface_targets": ["Earth", "Moon"],
            "playing": False,
            "encounter": {"active": False, "configured": False},
        }
        with (
            patch("observatory.director.director_context", return_value=context),
            patch(
                "observatory.director.declared_camera_paths",
                return_value=(("/World/Inspector/Sensors/PortNavigation",), {"source": "verified test engineering"}),
            ),
        ):
            catalog = director_catalog(runtime)
        rows = catalog["controls"]
        self.assertEqual(len(rows), len({row["legacy_identifier"] for row in rows}))
        for row in rows:
            for key in (
                "section",
                "label",
                "legacy_identifier",
                "action",
                "params",
                "help",
                "prerequisite",
                "effects",
                "logs",
                "outputs",
                "tests",
                "limits",
                "instantiated_in_current_director",
                "conditional_definition",
            ):
                self.assertIn(key, row)
            self.assertIn("native click acceptance", row["limits"])
        mounted = [row for row in rows if row["params"].get("camera_path")]
        # view, capture, record and calibration in the camera's own group, and its snapshot in the VERITAS panel
        self.assertEqual(sorted(row["section"] for row in mounted), ["Capture"] * 4 + ["VERITAS"])
        self.assertTrue(all(not row["available"] and row["conditional_definition"] and not row["instantiated_in_current_director"] for row in mounted))
        self.assertTrue(any(row["label"] == "VERITAS H" and not row["available"] for row in rows))
        self.assertTrue(any(row["section"] == "Capture" for row in rows))
        self.assertTrue(any(row["section"] == "Diagnostics" for row in rows))


if __name__ == "__main__":
    unittest.main()
