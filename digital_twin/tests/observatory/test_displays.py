"""The GPU to X display map the launcher chooses a card by."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from observatory import displays


class DisplayRecords(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.record_path = self.root / "run/jwst-display-x1/display.json"
        self.record_path.parent.mkdir(parents=True)
        self.cookie = self.root / "cookie"
        self.cookie.write_bytes(b"fixture")
        self.record = {
            "schema": "jwst-display-x1-v1",
            "display": ":1",
            "xauthority": str(self.cookie),
            "gpu_uuid": "GPU-workstation",
            "bus_id": "PCI:193:0:0",
            "pci": "0000:c1:00.0",
        }
        self.record_path.write_text(json.dumps(self.record))

    def tearDown(self):
        self.temporary.cleanup()

    def geometry(self, record):
        return {"width": 2560, "height": 1440, "monitor_connected": True, "outputs": ["DP-4"], "mode": "2560x1440", "refresh_hz": 59.95}

    def test_record_and_login_display_are_bound_to_their_cards(self):
        controls = {":1": {"gpu_uuid": "GPU-workstation", "bus_id": "00000000:C1:00.0", "evidence": "fixture nvcontrol"}, ":0": {"gpu_uuid": "GPU-maxq", "bus_id": "00000000:F1:00.0", "evidence": "fixture nvcontrol"}}
        with (
            patch.dict(os.environ, {"OBS_DISPLAY_RECORDS": str(self.record_path), "DISPLAY": ":0", "XAUTHORITY": str(self.cookie)}),
            patch.object(displays, "display_answers", return_value=True),
            patch.object(displays, "screen_geometry", self.geometry),
            patch.object(displays, "nvcontrol_gpu", lambda record: controls[record["display"]]),
        ):
            records = displays.display_records()
        by_display = {record["display"]: record for record in records}
        self.assertEqual(set(by_display), {":0", ":1"})
        self.assertEqual(by_display[":1"]["gpu_uuid"], "GPU-workstation")
        self.assertEqual(by_display[":0"]["gpu_uuid"], "GPU-maxq")
        self.assertTrue(all(record["available"] for record in records))
        self.assertEqual(displays.display_for_gpu(records, "GPU-workstation")["display"], ":1")
        self.assertIsNone(displays.display_for_gpu(records, "GPU-l4"))

    def test_record_disagreeing_with_nvcontrol_is_not_offered(self):
        with (
            patch.dict(os.environ, {"OBS_DISPLAY_RECORDS": str(self.record_path), "DISPLAY": ":0", "XAUTHORITY": str(self.cookie)}),
            patch.object(displays, "display_answers", return_value=True),
            patch.object(displays, "screen_geometry", self.geometry),
            patch.object(displays, "nvcontrol_gpu", return_value={"gpu_uuid": "GPU-other", "bus_id": "x", "evidence": "fixture"}),
        ):
            records = displays.display_records()
        offered = displays.display_for_gpu(records, "GPU-workstation")
        self.assertIsNone(offered)
        self.assertIn("NV-CONTROL reports GPU-other", next(record for record in records if record["display"] == ":1")["problem"])

    def test_unanswering_display_is_unavailable(self):
        with (
            patch.dict(os.environ, {"OBS_DISPLAY_RECORDS": str(self.record_path), "DISPLAY": ":0", "XAUTHORITY": str(self.cookie)}),
            patch.object(displays, "display_answers", return_value=False),
        ):
            records = displays.display_records()
        self.assertFalse(any(record["available"] for record in records))

    def test_login_cookie_is_used_in_place_and_other_cookies_are_copied_privately(self):
        # the login display is pinned: a shell or job that exported DISPLAY=:1 made :1 the login display and the copy was never exercised
        with patch.dict(os.environ, {"DISPLAY": ":0"}):
            login = displays.login_display()
        with patch.dict(os.environ, {"DISPLAY": login["display"], "XAUTHORITY": str(self.cookie)}):
            same = displays.prepare_cookie(self.root, {"display": login["display"], "xauthority": str(self.cookie)})
            copied = displays.prepare_cookie(self.root, {"display": ":1", "xauthority": str(self.cookie)})
        self.assertEqual(same, self.cookie)
        self.assertEqual(copied, self.root / "x11/Xauthority.1")
        self.assertEqual(copied.read_bytes(), b"fixture")
        self.assertEqual(copied.stat().st_mode & 0o777, 0o600)

    def test_pointer_bridge_honours_its_knob_and_reports_a_missing_binary(self):
        source = {"display": ":0", "xauthority": str(self.cookie)}
        target = {"display": ":1", "xauthority": str(self.cookie)}
        with patch.dict(os.environ, {"OBS_POINTER_BRIDGE": "0"}):
            self.assertEqual(displays.pointer_bridge(self.root, source, target)["status"], "disabled")
        with patch.dict(os.environ, {"OBS_POINTER_BRIDGE": "1"}), patch.object(displays.shutil, "which", return_value=None):
            self.assertEqual(displays.pointer_bridge(self.root, source, target)["status"], "unavailable")

    def test_a_bridge_another_attempt_started_is_reused_not_doubled(self):
        proc = self.root / "proc"
        for pid, argv in ((4101, [b"x2x", b"-east", b"-to", b":1"]), (4102, [b"x2x", b"-east", b"-to", b":2"]), (4103, [b"python3", b"-to", b":1"])):
            (proc / str(pid)).mkdir(parents=True)
            (proc / str(pid) / "cmdline").write_bytes(b"\0".join(argv) + b"\0")
        source = {"display": ":0", "xauthority": str(self.cookie)}
        target = {"display": ":1", "xauthority": str(self.cookie)}
        with (
            patch.object(displays, "PROC_ROOT", proc),
            patch.dict(os.environ, {"OBS_POINTER_BRIDGE": "1"}),
            patch.object(displays.shutil, "which", return_value="/usr/bin/x2x"),
            patch.object(displays.subprocess, "Popen") as popen,
        ):
            record = displays.pointer_bridge(self.root, source, target)
        self.assertEqual((record["status"], record["pid"]), ("running", 4101))
        popen.assert_not_called()
        with patch.object(displays, "PROC_ROOT", proc):
            self.assertIsNone(displays.running_bridge(":3"))


if __name__ == "__main__":
    unittest.main()
