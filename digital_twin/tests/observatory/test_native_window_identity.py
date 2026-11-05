"""Keep recording bound to one XID despite unrelated desktop window changes."""

import subprocess
import unittest
from unittest.mock import patch

from observatory.native_window import native_window


class PinnedWindowTests(unittest.TestCase):
    properties = "_NET_WM_PID(CARDINAL) = 123\nWM_STATE(WM_STATE):\n window state: Normal\n_NET_WM_STATE(ATOM) = _NET_WM_STATE_FOCUSED\n"
    geometry = 'xwininfo: Window id: 0x123 "Isaac Sim Full"\n Absolute upper-left X: -20\n Absolute upper-left Y: 75\n Width: 1612\n Height: 1309\n Map State: IsViewable\n'

    def query(self, properties=None, geometry=None):
        def call(command, **kwargs):
            if command[0] == "wmctrl":
                raise subprocess.CalledProcessError(1, command, "unrelated window vanished")
            self.assertEqual(command[1:3], ["-id", "0x123"])
            self.assertEqual(kwargs["env"]["LC_ALL"], "C")
            return (self.properties if properties is None else properties) if command[0] == "xprop" else (self.geometry if geometry is None else geometry)

        return patch("observatory.native_window.subprocess.check_output", side_effect=call)

    def test_pinned_query_ignores_unrelated_window_inventory(self):
        with self.query() as queried:
            window = native_window(123, {"DISPLAY": ":0"}, identifier="0x123")
        self.assertEqual([call.args[0][0] for call in queried.call_args_list], ["xprop", "xwininfo"])
        self.assertEqual((window["id"], window["x"], window["width"], window["height"]), ("0x123", -20, 1612, 1309))

    def test_reused_xid_with_other_pid_is_rejected(self):
        with self.query(properties=self.properties.replace("123", "124")):
            with self.assertRaisesRegex(RuntimeError, "PID changed"):
                native_window(123, {}, identifier="0x123")

    def test_destroyed_selected_window_is_not_retargeted(self):
        with patch("observatory.native_window.subprocess.check_output", side_effect=subprocess.CalledProcessError(1, ["xprop"])) as queried:
            with self.assertRaises(subprocess.CalledProcessError):
                native_window(123, {}, identifier="0x123")
        self.assertEqual(queried.call_count, 1)

    def test_selected_window_resize_is_reported(self):
        with self.query(geometry=self.geometry.replace("Width: 1612", "Width: 1200")):
            window = native_window(123, {}, identifier="0x123")
        self.assertEqual(window["width"], 1200)

    def test_unmapped_window_is_rejected(self):
        with self.query(geometry=self.geometry.replace("IsViewable", "IsUnMapped")):
            with self.assertRaisesRegex(RuntimeError, "not mapped"):
                native_window(123, {}, identifier="0x123")

    def test_incomplete_geometry_is_rejected(self):
        with self.query(geometry=self.geometry.replace("Height: 1309", "Missing: 1309")):
            with self.assertRaisesRegex(RuntimeError, "lacks Height"):
                native_window(123, {}, identifier="0x123")


if __name__ == "__main__":
    unittest.main()
