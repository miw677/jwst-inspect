import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from observatory.startup_view import StartupView, load_startup_view


class StartupViewTests(unittest.TestCase):
    def setUp(self):
        self.operations = {}
        self.dispatched = []
        self.counter = 0
        activity = SimpleNamespace(operation=lambda identifier: self.operations[identifier])
        self.runtime = SimpleNamespace(
            dispatch=self.dispatch,
            activity=activity,
            focus="Sun",
            preset="solar_system",
            eye=np.array([0.0, -3.0e12, 2.0e12]),
            target=np.zeros(3),
            view=SimpleNamespace(resolution=(2560, 1440)),
            playing=False,
            rate=1.0,
            exposure_mode="dark_sky",
            sky_enhanced=True,
            snapshot={"clock": {"utc": "2026-09-17T00:00:00Z"}},
        )

    def dispatch(self, action, source="mcp", **params):
        self.dispatched.append((action, source, params))
        self.counter += 1
        identifier = f"op{self.counter}"
        if action in ("focus", "preset"):
            self.operations[identifier] = {"event": "action.accepted"}
            return {"status": "accepted", "operation": identifier}
        return {"status": "success", "operation": identifier, "result": params}

    def test_shipped_view_is_the_solar_overview_under_the_dark_sky_camera_paused_at_realtime(self):
        view = load_startup_view()
        actions = [action for action, _ in view["actions"]]
        self.assertEqual(actions, ["rate", "pause", "sky", "exposure", "focus"])
        self.assertEqual(view["actions"][0][1], {"value": 1.0})
        self.assertEqual(view["actions"][2][1], {"enhanced": True})
        self.assertEqual(view["actions"][3][1], {"mode": "dark_sky"})
        self.assertEqual(view["actions"][4][1], {"target": "Sun", "preset": "solar_system"})
        self.assertGreater(view["transition_s"], 0)

    def test_actions_dispatch_in_order_the_focus_is_waited_and_the_receipt_records_the_arrival(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "startup_view.json"
            config.write_text(
                json.dumps(
                    {
                        "schema": "observatory-startup-view-v1",
                        "actions": [
                            ["rate", {"value": 1.0}],
                            ["pause", {}],
                            ["sky", {"enhanced": True}],
                            ["exposure", {"mode": "dark_sky"}],
                            ["focus", {"target": "Sun", "preset": "solar_system"}],
                        ],
                        "transition_s": 0.5,
                        "settle_frames": 3,
                    }
                )
            )
            startup = StartupView(self.runtime, load_startup_view(config))
            pending = startup.dispatch_all()
            self.assertEqual([a for a, _, _ in self.dispatched], ["rate", "pause", "sky", "exposure", "focus"])
            self.assertTrue(all(source == "startup" for _, source, _ in self.dispatched))
            # the configured transition rides on the focus so the startup blend is short
            self.assertEqual(self.dispatched[4][2]["transition_s"], 0.5)
            self.assertEqual(pending, ["op5"])
            self.assertFalse(startup.pending_done(pending))
            self.operations["op5"] = {"event": "action.completed"}
            self.assertTrue(startup.pending_done(pending))
            receipt = startup.receipt(root, "abc", {"path": "first.png", "sha256": "0" * 64})
            self.assertTrue(Path(receipt["path"]).is_file())
            self.assertEqual(receipt["camera"]["focus"], "Sun")
            self.assertEqual(receipt["camera"]["preset"], "solar_system")
            self.assertFalse(receipt["transport"]["playing"])
            self.assertEqual(receipt["transport"]["rate_s_per_s"], 1.0)
            self.assertEqual(receipt["exposure_mode"], "dark_sky")
            self.assertTrue(receipt["enhanced_sky"])
            self.assertEqual(receipt["view"]["sha256"], load_startup_view(config)["sha256"])

    def test_a_cancelled_startup_action_is_loud(self):
        startup = StartupView(
            self.runtime, {"path": "x", "sha256": "y", "actions": [["focus", {"target": "Sun", "preset": "solar_system"}]], "transition_s": 0.5}
        )
        pending = startup.dispatch_all()
        self.operations[pending[0]] = {"event": "action.cancelled", "message": "operator"}
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            startup.pending_done(pending)


if __name__ == "__main__":
    unittest.main()
