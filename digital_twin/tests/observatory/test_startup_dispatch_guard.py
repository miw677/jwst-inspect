"""The first-frame readiness guard as a pure rule. The shipped startup view failed with 'wait for the requested startup epoch and first rendered frame' on its first action because the runtime refused every source but inspect and script_editor before the first frame, and the startup composition is dispatched before that frame exists. test_startup_view exercises a fake dispatch and could not catch it; this covers the real rule the runtime now calls."""

import unittest

from observatory.readiness import startup_readiness_reason


class StartupReadinessGuardTests(unittest.TestCase):
    def test_startup_source_is_allowed_before_the_first_frame(self):
        self.assertIsNone(startup_readiness_reason(first_frame={}, action="rate", source="startup"))
        self.assertIsNone(startup_readiness_reason(first_frame={}, action="focus", source="startup"))

    def test_a_non_startup_source_is_refused_before_the_first_frame(self):
        reason = startup_readiness_reason(first_frame={}, action="rate", source="mcp")
        self.assertIn("first rendered frame", reason)
        self.assertIn("first rendered frame", startup_readiness_reason(first_frame={}, action="seek", source="recorder"))

    def test_inspect_and_script_editor_are_always_allowed(self):
        for action in ("inspect", "script_editor"):
            self.assertIsNone(startup_readiness_reason(first_frame={}, action=action, source="mcp"))

    def test_every_source_is_allowed_once_the_first_frame_exists(self):
        self.assertIsNone(startup_readiness_reason(first_frame={"first_frame": "first.png"}, action="rate", source="mcp"))


if __name__ == "__main__":
    unittest.main()
