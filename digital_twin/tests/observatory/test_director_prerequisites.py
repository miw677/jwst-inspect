"""Director controls that reach their own prerequisite: the demo states measured on a live session (job 9164) leave no control disabled."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from observatory.director import Control, conditional_controls, control_groups, control_status, operable_status, prerequisite_plan
from observatory.telescope_views import PRESETS


class DirectorPrerequisiteTests(unittest.TestCase):
    def setUp(self):
        study = Path(__file__).resolve().parents[2]
        config = json.loads((study / "config/observatory/observatory.json").read_text())
        targets = [body["name"] for body in config["bodies"]]
        surfaces = ["Earth", "Moon"]
        groups = control_groups(config, targets, surfaces)
        groups.update(conditional_controls(("/World/VERITAS/inspector_camera",), True))
        self.controls = [control for controls in groups.values() for control in controls]
        base = {
            "actions": {control.action for control in self.controls},
            "ready": True,
            "update_active": True,
            "capture_active": False,
            "recording_active": False,
            "calendar_pending": False,
            "physics_pending": False,
            "focus": "L2",
            "active": {**dict.fromkeys(targets, True), "L2": True, "EarthTelescopes": True, "VERITAS": True},
            "terrain_ready": True,
            "surface_targets": surfaces,
            "playing": False,
            "telescope_presets": PRESETS,
            "telescope_targets": ("JWST", "Roman"),
            "ocean": {"simulation_date_unavailable": "Wind observations cover 2025-09-01T00:30:00 through 2025-09-30T23:30:00, outside the displayed simulation date."},
            "inspection_prerequisites": {},
            "encounter_failure": False,
            "veritas_actuators": self.vehicle_actuators(),
        }
        # Demo Day's end state: the recorded mission holds the Roman station dwell
        self.recorded = {
            **base,
            "encounter": {"active": True, "recorded": True, "solver_owned": False, "configured": True, "handover_target": "Roman", "target": None, "lifecycle": None, "busy": False, "mission_archive_prepared": True},
        }
        # the demo's first state: the proximity encounter running at the Roman station
        self.encounter = {
            **base,
            "encounter": {
                "active": True,
                "recorded": False,
                "solver_owned": True,
                "configured": True,
                "handover_target": None,
                "target": "Roman",
                "status": "running",
                "phase": "survey",
                "lifecycle": None,
                "busy": False,
                "mission_archive_prepared": True,
                "maximum_step_s": 60.0,
            },
        }

    @staticmethod
    def vehicle_actuators():
        """The actuator state a posed vehicle reports: strobe heads are the parents of the lights the attempt's current adapter declares."""
        if not os.environ.get("OBS_ATTEMPT"):
            return None
        from observatory.cli.data.prepare_veritas_adapter import current_adapter

        engineering = json.loads(Path(current_adapter(Path(os.environ["OBS_ATTEMPT"]))["engineering"]).read_text())
        lights = ((engineering.get("geometry_provenance") or {}).get("power") or {}).get("strobes", {}).get("lights", [])
        return {"articulated": True, "strobes": {"heads": sorted(Path(light).parent.name for light in lights), "on": False}}

    def disabled(self, context):
        return [control.label for control in self.controls if not operable_status(control, context)["enabled"]]

    def test_every_control_is_operable_in_both_demo_states(self):
        if self.recorded["veritas_actuators"] is None:
            self.skipTest("OBS_ATTEMPT names the attempt whose current vehicle the demo states fly")
        with patch.dict(os.environ, {"OBS_DIRECTOR_SELF_PREREQUISITES": "1"}):
            self.assertEqual(self.disabled(self.recorded), [])
            self.assertEqual(self.disabled(self.encounter), [])
        self.assertGreater(sum(not control_status(control, self.recorded)["enabled"] for control in self.controls), 0)

    def test_without_the_knob_the_status_is_unchanged(self):
        with patch.dict(os.environ, {"OBS_DIRECTOR_SELF_PREREQUISITES": "0"}):
            for context in (self.recorded, self.encounter):
                for control in self.controls:
                    self.assertEqual(operable_status(control, context), control_status(control, context), control.label)

    def test_initialize_encounter_is_available_inside_a_station_dwell(self):
        status = control_status(Control("Initialize encounter", "encounter", {"running": True}), self.recorded)
        self.assertTrue(status["enabled"], status["reason"])
        outside = {**self.recorded, "encounter": {**self.recorded["encounter"], "handover_target": None}}
        self.assertEqual(control_status(Control("Initialize encounter", "encounter", {"running": True}), outside)["reason"], "Available inside a station dwell of the recorded mission.")

    def test_plans_name_the_step_each_control_takes_first(self):
        view = Control("Sunward three quarter", "preset", {"preset": PRESETS[0] if isinstance(PRESETS, (list, tuple)) else next(iter(PRESETS))})
        plan = prerequisite_plan(view, self.encounter, control_status(view, self.encounter)["reason"])
        self.assertEqual(plan["steps"], [("focus", {"target": "Roman"})])
        flight = Control("Fly forward", "veritas_flight", {"command": "forward"})
        plan = prerequisite_plan(flight, self.recorded, control_status(flight, self.recorded)["reason"])
        self.assertEqual(plan["steps"], [("encounter", {"running": True})])
        stop = Control("Stop mission", "mission", {"running": False})
        self.assertIn("noop", prerequisite_plan(stop, self.encounter, control_status(stop, self.encounter)["reason"]))
        restart = Control("Initialize encounter", "encounter", {"running": True})
        plan = prerequisite_plan(restart, self.encounter, control_status(restart, self.encounter)["reason"])
        self.assertEqual((plan["steps"], plan["substitute"]), ([("encounter", {"running": False})], ("encounter", {"running": True, "config": "encounter_roman.json"})))
        ocean = Control("Ocean at simulation date", "ocean")
        self.assertEqual(prerequisite_plan(ocean, self.encounter, control_status(ocean, self.encounter)["reason"])["substitute"], ("ocean", {"reference_utc": "nearest"}))

    def test_hand_flight_away_from_a_station_takes_the_inspect_scene_handover(self):
        # after Reset or a coast: no recorded mission at a station and no proximity controller (session a770623b)
        idle = {**self.recorded, "focus": "Roman", "encounter": {**self.recorded["encounter"], "active": False, "recorded": False, "handover_target": None, "target": "Roman"}}
        manual = next(control for control in self.controls if control.label == "Manual control")
        self.assertEqual((manual.action, manual.params), ("veritas_flight", {"command": "hold"}))
        with patch.dict(os.environ, {"OBS_DIRECTOR_SELF_PREREQUISITES": "1"}):
            for control in (manual, Control("Fly forward", "veritas_flight", {"command": "forward"}), Control("Pitch up", "veritas_flight", {"command": "pitch_up"})):
                status = operable_status(control, idle)
                self.assertTrue(status["enabled"], control.label)
                actions = [action for action, _ in status["plan"]["steps"]]
                self.assertEqual(actions[:4], ["mission", "seek", "reseed", "encounter"], control.label)
                self.assertNotIn("play", actions)
                self.assertEqual(dict(status["plan"]["steps"])["encounter"]["config"], "encounter_roman.json")
            jwst = {**idle, "focus": "JWST", "encounter": {**idle["encounter"], "target": None}}
            self.assertEqual(dict(operable_status(manual, jwst)["plan"]["steps"])["encounter"]["config"], "encounter_jwst.json")
            with patch.dict(os.environ, {"OBS_DIRECTOR_MANUAL_HANDOVER": "0"}):
                self.assertFalse(operable_status(manual, idle)["enabled"])

    def test_failures_and_waits_stay_disabled(self):
        halted = {**self.encounter, "update_active": False}
        unprepared = {**self.recorded, "encounter": {**self.recorded["encounter"], "configured": False}}
        with patch.dict(os.environ, {"OBS_DIRECTOR_SELF_PREREQUISITES": "1"}):
            self.assertFalse(operable_status(Control("Demo Day", "scene", {"name": "demo_day"}), unprepared)["enabled"])
            self.assertFalse(operable_status(Control("Fly forward", "veritas_flight", {"command": "forward"}), halted)["enabled"])
            self.assertFalse(operable_status(Control("Day +", "step", {"seconds": 86400.0}), {**self.encounter, "ready": False})["enabled"])


if __name__ == "__main__":
    unittest.main()
