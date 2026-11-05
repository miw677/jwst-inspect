"""Reject culled widget coordinates and incorrect actions before accepting native input."""

import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from pathlib import Path  # noqa: F401  names reached through exec namespaces built from globals()
from types import SimpleNamespace
from unittest.mock import patch

from observatory.native_ui_validation import NativeDirector, clipped_bounds, expected_parameters, follows_scroll, inside_bounds, scroll_stops, verify_operation


def widget(y):
    return SimpleNamespace(screen_position_x=0.0, screen_position_y=y, computed_content_width=100.0, computed_content_height=20.0, enabled=True, tooltip="")


class NativeUiTests(unittest.IsolatedAsyncioTestCase):
    def navigation(self, overlap=False):
        navigator = NativeDirector.__new__(NativeDirector)
        control = SimpleNamespace(identifier="target", label="Target", action="focus", params={"target": "Earth"}, model=None)
        second = SimpleNamespace(identifier="other", label="Other", action="focus", params={"target": "Moon"}, model=None)
        navigator.controls = {"target": (control, widget(20.0)), "other": (second, widget(20.0))}
        navigator.scroller = SimpleNamespace(
            screen_position_x=0.0, screen_position_y=0.0, computed_content_width=200.0, computed_content_height=100.0, scroll_y=0.0, scroll_y_max=300.0
        )
        navigator.runtime = SimpleNamespace(
            window=SimpleNamespace(focus=lambda: None, docked=True, position_x=0.0, position_y=0.0, width=200.0, height=100.0),
            director_content=SimpleNamespace(screen_position_y=0.0),
        )
        origins = {"target": 300.0, "other": 300.0 if overlap else 500.0}

        async def update():
            scroll = navigator.scroller.scroll_y
            navigator.runtime.director_content.screen_position_y = -scroll
            for key, (_, item) in navigator.controls.items():
                y = origins[key] - scroll
                if -item.computed_content_height < y < 100.0:
                    item.screen_position_y = y

        navigator.app = SimpleNamespace(next_update_async=update)

        async def hit_test(bounds, clip):
            center = (bounds[1] + bounds[3]) / 2
            return {key for key, origin in origins.items() if origin - navigator.scroller.scroll_y <= center < origin - navigator.scroller.scroll_y + 20}

        navigator.hit_test = hit_test
        return navigator, control

    async def test_reveal_rejects_stale_in_view_coordinate_then_scrolls_to_real_target(self):
        navigator, control = self.navigation()
        result = await navigator.reveal(control)
        self.assertFalse(result["geometry_probes"][0]["target_fresh"])
        self.assertGreater(result["scroll_y"], 200.0)
        self.assertTrue(inside_bounds(result["bounds"], result["clip_bounds"], 0.0))
        self.assertNotIn("other", result["native_hover_identifiers"])

    async def test_top_edge_control_is_restored_into_view_after_freshness_probe(self):
        navigator, control = self.navigation()
        navigator.controls["target"][1].screen_position_y = 0.0

        async def update():
            scroll = navigator.scroller.scroll_y
            navigator.runtime.director_content.screen_position_y = -scroll
            if scroll < 20:
                navigator.controls["target"][1].screen_position_y = -scroll

        navigator.app.next_update_async = update

        async def hit_test(bounds, clip):
            return {"target"}

        navigator.hit_test = hit_test
        result = await navigator.reveal(control)
        self.assertEqual(result["scroll_y"], 0.0)
        self.assertEqual(result["bounds"][1], 0.0)
        self.assertTrue(result["geometry_probes"][0]["target_fresh"])

    async def test_real_visible_overlap_is_not_hidden_by_scrolling(self):
        navigator, control = self.navigation(overlap=True)
        with self.assertRaisesRegex(RuntimeError, "visible native controls overlap"):
            await navigator.reveal(control)

    async def test_culled_grid_child_following_parent_is_not_a_real_overlap(self):
        navigator, control = self.navigation()
        original = navigator.app.next_update_async

        async def update():
            await original()
            navigator.controls["other"][1].screen_position_y = navigator.controls["target"][1].screen_position_y

        navigator.app.next_update_async = update
        result = await navigator.reveal(control)
        self.assertEqual(result["native_hover_identifiers"], ["target"])
        self.assertIn("other", result["cached_geometry_overlaps"])
        self.assertEqual(result["overlapping_controls"], [])

    async def test_disabled_button_is_not_clicked(self):
        navigator, control = self.navigation()
        navigator.controls["target"][1].enabled = False
        with self.assertRaisesRegex(RuntimeError, "control is disabled"):
            await navigator.click(control)

    def clicking(self, events):
        navigator, control = self.navigation()
        clock = [0.0]
        index = [0]
        navigator.runtime.activity = SimpleNamespace(operations={})

        async def reveal(_):
            return {"bounds": [0.0, 0.0, 100.0, 20.0]}

        async def click(*args, **kwargs):
            pass

        async def update():
            clock[0] += 2.0
            event = events[min(index[0], len(events) - 1)]
            index[0] += 1
            navigator.runtime.activity.operations["test"] = {
                "operation": "test",
                "source": "button",
                "action": control.action,
                "params": control.params,
                "utc": str(clock[0]),
                **event,
            }

        navigator.reveal = reveal
        navigator.app.next_update_async = update
        navigator.ui_test = SimpleNamespace(Vec2=lambda x, y: (x, y), emulate_mouse_move_and_click=click)
        return navigator, control, clock

    async def test_progress_keeps_capture_alive_beyond_its_explicit_stall_window(self):
        navigator, control, clock = self.clicking(
            [
                {"event": "action.accepted"},
                {"event": "action.progress", "written_frames": 1},
                {"event": "action.progress", "written_frames": 2},
                {"event": "action.completed"},
            ]
        )
        with patch("observatory.native_ui_validation.time.perf_counter", side_effect=lambda: clock[0]):
            result = await navigator.click(control, stall_s=3.0)
        self.assertGreater(result["elapsed_s"], 3.0)
        self.assertEqual(result["operation"]["event"], "action.completed")

    async def test_timestamp_only_heartbeat_does_not_hide_stalled_action(self):
        navigator, control, clock = self.clicking([{"event": "action.progress", "written_frames": 1}])
        with patch("observatory.native_ui_validation.time.perf_counter", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(RuntimeError, "stopped making progress"):
                await navigator.click(control, stall_s=3.0)

    async def test_invalid_stall_window_is_rejected_before_input(self):
        navigator, control = self.navigation()
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "positive finite"):
                await navigator.click(control, stall_s=value)

    def test_unrelated_or_wrong_target_actions_cannot_satisfy_pointer_check(self):
        control = SimpleNamespace(identifier="focus:Earth", action="focus")
        for operation in (
            {"source": "button", "action": "inspect", "params": {"target": "Earth"}},
            {"source": "button", "action": "focus", "params": {"target": "JWST"}},
            {"source": "mcp", "action": "focus", "params": {"target": "Earth"}},
        ):
            with self.assertRaisesRegex(RuntimeError, "wrong control"):
                verify_operation(control, {"target": "Earth"}, operation)
        verify_operation(control, {"target": "Earth"}, {"source": "button", "action": "focus", "params": {"target": "Earth"}})

    def test_model_parameters_are_checked_at_click_time(self):
        runtime = SimpleNamespace(year_model=SimpleNamespace(as_int=2028))
        control = SimpleNamespace(params={}, model=("value", "year_model", "as_int"))
        self.assertEqual(expected_parameters(runtime, control), {"value": 2028})

    def test_stale_coordinates_do_not_follow_scroll(self):
        self.assertFalse(follows_scroll([0, 20, 50, 40], [0, 20, 50, 40], -8, 2))
        self.assertTrue(follows_scroll([0, 20, 50, 40], [0, 12, 50, 32], -8, 2))
        self.assertFalse(follows_scroll([0, 20, 50, 40], [0, 20, 50, 40], 0, 2))

    def test_scanning_covers_both_scroll_endpoints_without_gaps(self):
        stops = scroll_stops(1112.0, 861.0, 0.5)
        self.assertEqual(stops[0], 0.0)
        self.assertEqual(stops[-1], 1112.0)
        self.assertTrue(all(0 < b - a < 861 for a, b in zip(stops, stops[1:], strict=False)))
        self.assertIsNone(clipped_bounds([0, 200, 20, 220], [0, 0, 100, 100]))


if __name__ == "__main__":
    unittest.main()
