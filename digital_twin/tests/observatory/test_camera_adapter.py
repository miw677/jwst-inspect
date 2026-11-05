"""Check camera-only undo provenance and pending-pick origin ownership."""

import sys  # noqa: F401  names reached through exec namespaces built from globals()
import unittest
from collections import deque, namedtuple
from functools import partial
from pathlib import Path  # noqa: F401  names reached through exec namespaces built from globals()
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from observatory.camera_adapter import LEGACY_STATE_SOURCE_SHA256, CameraAdapterLimitation, CameraFrameAdapter

Entry = namedtuple("Entry", "command name level history_key time")
HistoryEntry = namedtuple("HistoryEntry", "kwargs")


class Commands:
    POST_DO_CALLBACK = "post_do"
    PRE_DO_CALLBACK = "pre_do"

    def __init__(self):
        self.callbacks = {}
        self.next = 0

    def register_callback(self, name, kind, callback):
        self.next += 1
        self.callbacks[self.next] = (name, kind, callback)
        return self.next

    def unregister_callback(self, key):
        del self.callbacks[key]


class History:
    def __init__(self):
        self.rows = {}

    def get_history_item(self, key):
        return self.rows.get(key)

    def change_history(self, key, **kwargs):
        self.rows[key] = HistoryEntry(kwargs["kwargs"])


class Viewport:
    camera_path = "/World/ObservatoryCamera"
    usd_context_name = "observatory"
    id = 7

    def __init__(self):
        self.queries = []

    def map_ndc_to_texture_pixel(self, *args, **kwargs):
        return (10, 20), self

    def request_query(self, pixel, callback):
        self.queries.append(callback)
        return len(self.queries)


class TransformPrimCommand:
    def __init__(self, path="/World/ObservatoryCamera", context="observatory"):
        self._path = path
        self._usd_context_name = context
        self._old_transform_matrix = np.eye(4)
        self._old_transform_matrix[3, :3] = [10, 20, 30]
        self._new_transform_matrix = np.eye(4)
        self._new_transform_matrix[3, :3] = [15, 25, 35]


class TransformPrimSRTCommand:
    def __init__(self, path="/World/ObservatoryCamera", context="observatory"):
        self._path = path
        self._usd_context = SimpleNamespace(get_name=lambda: context)
        self._old_translation = np.array([10.0, 20.0, 30.0])
        self._new_translation = np.array([15.0, 25.0, 35.0])


def _execute_group_entries(entries):
    pass


class GroupCommand:
    def __init__(self, entries):
        self.do = partial(_execute_group_entries, entries)


class ZoomGesture:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def on_mouse_move(self, value):
        self.calls.append(value)


class ZoomScrollGesture(ZoomGesture):
    pass


class CameraAdapterTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([1000.0, 2000.0, 3000.0])
        self.rotation = np.eye(3)
        self.units = 1.0
        self.current = True
        self.viewport = Viewport()
        self.flags = {"interaction_active": [0], "interaction_animating": [0]}
        self.manipulator = SimpleNamespace(
            model=SimpleNamespace(
                get_as_ints=lambda name: self.flags.get(name, []),
                set_ints=lambda name, value: self.flags.update({name: value}),
                _broadcast_mode=lambda mode: None,
            ),
            _undoable_commands={},
        )
        self.manipulator.model.calculate_pixel_to_world = lambda position: None
        self.gestures = [ZoomGesture(self.manipulator.model), ZoomScrollGesture(self.manipulator.model)]
        self.manipulator.get_gestures = lambda: self.gestures
        self.manipulator._ViewportCameraManipulator__viewport_api = self.viewport
        self.commands = Commands()
        self.history = History()
        self.stack = deque()
        self.redo = deque()
        self.events = []
        undo = SimpleNamespace(get_undo_stack=lambda: self.stack, get_redo_stack=lambda: self.redo)
        self.adapter = CameraFrameAdapter(
            self.manipulator,
            self.viewport.camera_path,
            "session",
            lambda: {"origin_m": self.origin, "rotation": self.rotation, "units": self.units},
            lambda: self.current,
            lambda *a, **k: self.events.append((a, k)),
            self.commands,
            undo,
            self.history,
        )
        self.adapter.install()
        self.addCleanup(self.adapter.close)

    def record(self, command=None, level=0):
        command = command or TransformPrimCommand()
        key = len(self.history.rows) + 1
        name = type(command).__name__
        kwargs = {"path": command._path, "usd_context_name": self.viewport.usd_context_name, "other_argument": "preserve"}
        entry = Entry(command, name, level, key, None)
        self.stack.append(entry)
        self.history.rows[key] = HistoryEntry(kwargs)
        self.adapter._record_post(name, kwargs)
        return entry

    def test_active_rebase_updates_undo_and_repeat_without_touching_model_gesture(self):
        entry = self.record()
        command = entry.command
        self.manipulator._undoable_commands = {"TransformPrimCommand": command}
        self.flags.update(interaction_active=[1], interaction_animating=[1])
        before = dict(self.flags)
        self.origin += np.array([7, 8, 9])
        self.adapter.before_rebase([7, 8, 9])
        np.testing.assert_array_equal(command._old_transform_matrix[3, :3], [3, 12, 21])
        np.testing.assert_array_equal(command._new_transform_matrix[3, :3], [8, 17, 26])
        np.testing.assert_array_equal(self.history.rows[entry.history_key].kwargs["new_transform_matrix"], command._new_transform_matrix)
        self.assertEqual(self.flags, before)
        self.assertEqual(self.history.rows[entry.history_key].kwargs["other_argument"], "preserve")

    def test_completed_undo_lazily_uses_current_origin(self):
        entry = self.record()
        self.origin += np.array([100, 0, 0])
        self.adapter.before_rebase([100, 0, 0])
        np.testing.assert_array_equal(entry.command._old_transform_matrix[3, :3], [10, 20, 30])
        self.adapter._prepare_operation("Undo", {})
        np.testing.assert_array_equal(entry.command._old_transform_matrix[3, :3], [-90, 20, 30])
        self.adapter._prepare_operation("Undo", {})
        np.testing.assert_array_equal(entry.command._old_transform_matrix[3, :3], [-90, 20, 30])

    def test_nested_redo_group_and_repeat_kwargs_share_correct_frame(self):
        entry = self.record(level=1)
        inner = Entry(GroupCommand([entry]), "Group", 1, 20, None)
        outer = Entry(GroupCommand([inner]), "Group", 0, 21, None)
        self.stack.clear()
        self.redo.append(outer)
        self.origin += np.array([100, 0, 0])
        self.adapter._prepare_operation("Redo", {})
        np.testing.assert_array_equal(entry.command._new_transform_matrix[3, :3], [-85, 25, 35])
        self.redo.clear()
        self.stack.append(outer)
        self.origin += np.array([100, 0, 0])
        self.adapter._prepare_operation("Repeat", {})
        kwargs = self.history.rows[entry.history_key].kwargs
        np.testing.assert_array_equal(kwargs["old_transform_matrix"][3, :3], [-190, 20, 30])
        np.testing.assert_array_equal(kwargs["new_transform_matrix"][3, :3], [-185, 25, 35])

    def test_other_object_and_other_context_history_are_preserved(self):
        for command in (TransformPrimCommand("/World/Other"), TransformPrimSRTCommand(context="other")):
            with self.subTest(command=command):
                entry = Entry(command, type(command).__name__, 0, 1, None)
                self.stack.clear()
                self.stack.append(entry)
                self.adapter._prepare_operation("Undo", {})
                value = command._old_transform_matrix[3, :3] if hasattr(command, "_old_transform_matrix") else command._old_translation
                np.testing.assert_array_equal(value, [10, 20, 30])

    def test_preinstall_camera_history_fails_without_mutating_stack(self):
        command = TransformPrimCommand()
        entry = Entry(command, "TransformPrimCommand", 0, 1, None)
        self.stack.append(entry)
        with self.assertRaisesRegex(CameraAdapterLimitation, "predates"):
            self.adapter._prepare_operation("Undo", {})
        self.assertEqual(list(self.stack), [entry])
        np.testing.assert_array_equal(command._old_transform_matrix[3, :3], [10, 20, 30])

    def test_transaction_does_not_half_rebase_a_mixed_unknown_group(self):
        known = self.record(level=1)
        unknown = Entry(TransformPrimCommand(), "TransformPrimCommand", 0, 10, None)
        self.stack.appendleft(unknown)
        self.origin += np.array([100, 0, 0])
        with self.assertRaises(CameraAdapterLimitation):
            self.adapter._prepare_operation("Undo", {})
        np.testing.assert_array_equal(known.command._new_transform_matrix[3, :3], [15, 25, 35])

    def test_pending_query_defers_rebase_and_preserves_callback(self):
        proxy = self.manipulator._ViewportCameraManipulator__viewport_api
        pixel, selected = proxy.map_ndc_to_texture_pixel((0, 0))
        self.assertIs(selected, proxy)
        received = []
        selected.request_query(pixel, lambda *args: received.append(args))
        self.assertFalse(self.adapter.can_rebase())
        with self.assertRaisesRegex(CameraAdapterLimitation, "pending"):
            self.adapter.before_rebase([1, 0, 0])
        position = SimpleNamespace(x=1, y=2, z=3)
        self.viewport.queries.pop()("/World/Body", position, "extra")
        self.assertEqual(received, [("/World/Body", position, "extra")])
        self.assertTrue(self.adapter.can_rebase())

    def test_forced_frame_change_drops_opaque_pick_instead_of_inventing_origin(self):
        received = []
        self.adapter.proxy.request_query((0, 0), lambda *args: received.append(args))
        self.origin += 1
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(received, [])
        self.assertTrue(self.adapter.can_rebase())
        self.assertIn("unsupported frame change", self.adapter.last_limitation)

    def test_newer_gesture_discards_previous_pick_even_with_same_origin(self):
        received = []
        self.adapter.proxy.request_query((0, 0), lambda *args: received.append(args))
        self.manipulator.model._broadcast_mode("tumble")
        before = dict(self.flags)
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(received, [])
        self.assertEqual(self.flags, before)
        self.assertTrue(self.adapter.can_rebase())

    def test_stale_session_and_closed_adapter_drop_pending_callbacks(self):
        received = []
        self.adapter.proxy.request_query((0, 0), lambda *args: received.append(args))
        self.current = False
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(received, [])
        self.current = True
        self.adapter.proxy.request_query((0, 0), lambda *args: received.append(args))
        self.adapter.close()
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(received, [])
        self.assertIs(self.manipulator._ViewportCameraManipulator__viewport_api, self.viewport)
        self.assertEqual(self.commands.callbacks, {})

    def test_active_install_is_explicitly_unavailable(self):
        self.adapter.close()
        self.flags["interaction_active"] = [1]
        with self.assertRaisesRegex(CameraAdapterLimitation, "between gestures"):
            self.adapter.install()
        self.assertEqual(self.commands.callbacks, {})

    def test_gesture_hook_precedes_native_configuration_without_changing_flags(self):
        self.adapter.close()
        order = []
        original = lambda mode: order.append(("native", mode))
        self.manipulator.model._broadcast_mode = original
        self.adapter.on_gesture = lambda mode: order.append(("takeover", mode))
        self.adapter.install()
        before = dict(self.flags)
        self.manipulator.model._broadcast_mode("pan")
        self.assertEqual(order, [("takeover", "pan"), ("native", "pan")])
        self.assertEqual(self.flags, before)
        order.clear()
        self.manipulator.model._broadcast_mode("")
        self.current = False
        self.manipulator.model._broadcast_mode("zoom")
        self.assertEqual(order, [("native", ""), ("native", "zoom")])
        self.adapter.close()
        self.assertIs(self.manipulator.model._broadcast_mode, original)

    def test_foreign_viewport_query_is_explicitly_unavailable(self):
        self.viewport.map_ndc_to_texture_pixel = lambda *args: ((0, 0), SimpleNamespace(id=99))
        with self.assertRaisesRegex(CameraAdapterLimitation, "cross-viewport"):
            self.adapter.proxy.map_ndc_to_texture_pixel((0, 0))
        self.assertEqual(self.viewport.queries, [])

    def test_installed_gf_matrix_and_vector_types_survive_translation(self):
        from pxr import Gf

        self.flags["interaction_active"] = [1]
        command = TransformPrimCommand()
        command._old_transform_matrix = Gf.Matrix4d(*command._old_transform_matrix.ravel().tolist())
        command._new_transform_matrix = Gf.Matrix4d(*command._new_transform_matrix.ravel().tolist())
        self.record(command)
        self.manipulator._undoable_commands = {"TransformPrimCommand": command}
        self.origin += np.array([7, 8, 9])
        self.adapter.before_rebase([7, 8, 9])
        self.assertIsInstance(command._old_transform_matrix, Gf.Matrix4d)
        self.assertEqual(command._old_transform_matrix.ExtractTranslation(), Gf.Vec3d(3, 12, 21))
        command = TransformPrimSRTCommand()
        command._old_translation = Gf.Vec3d(*command._old_translation)
        command._new_translation = Gf.Vec3d(*command._new_translation)
        self.record(command)
        self.manipulator._undoable_commands = {"TransformPrimSRTCommand": command}
        self.origin += np.array([7, 8, 9])
        self.adapter.before_rebase([7, 8, 9])
        self.assertIsInstance(command._old_translation, Gf.Vec3d)
        self.assertEqual(command._old_translation, Gf.Vec3d(3, 12, 21))

    def test_srt_command_and_decomposer_move_together(self):
        self.flags["interaction_active"] = [1]
        command = TransformPrimSRTCommand()
        self.record(command)
        self.manipulator._undoable_commands = {"TransformPrimSRTCommand": command}
        decomposer = SimpleNamespace(
            _SRTDecomposer__start_translation=np.array([10.0, 20.0, 30.0]), _SRTDecomposer__current_translation=np.array([15.0, 25.0, 35.0])
        )
        self.manipulator._UsdCameraManipulator__srt_decompose = decomposer
        self.origin += np.array([5, 6, 7])
        self.adapter.before_rebase([5, 6, 7])
        np.testing.assert_array_equal(command._old_translation, [5, 14, 23])
        np.testing.assert_array_equal(decomposer._SRTDecomposer__current_translation, [10, 19, 28])

    def test_idle_preinstall_cache_does_not_block_navigation_or_change_history(self):
        command = TransformPrimCommand()
        entry = Entry(command, "TransformPrimCommand", 0, 1, None)
        self.stack.append(entry)
        self.manipulator._undoable_commands = {"TransformPrimCommand": command}
        self.origin += 1
        self.adapter.before_rebase([1, 1, 1])
        np.testing.assert_array_equal(command._old_transform_matrix[3, :3], [10, 20, 30])
        self.assertEqual(list(self.stack), [entry])
        with self.assertRaisesRegex(CameraAdapterLimitation, "predates"):
            self.adapter._prepare_operation("Undo", {})

    def blocked_pick(self):
        self.flags.update(disable_pan=[0], disable_tumble=[1], disable_look=[0], disable_zoom=[0])
        saved = dict(self.flags)
        self.adapter.proxy.map_ndc_to_texture_pixel((0, 0))
        for name in ("disable_pan", "disable_tumble", "disable_look", "disable_zoom"):
            self.flags[name] = [1]
        self.adapter.proxy.request_query((0, 0), lambda *args: None)
        return saved

    def test_discarded_pick_restores_only_same_gesture_flags(self):
        saved = self.blocked_pick()
        self.origin += 1
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(self.flags, saved)
        self.blocked_pick()
        self.manipulator.model._broadcast_mode("pan")
        self.flags["disable_pan"] = [1]
        before = dict(self.flags)
        self.origin += 1
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(self.flags, before)

    def test_close_restores_current_pending_query_flags_without_invoking_callback(self):
        saved = self.blocked_pick()
        self.adapter.close()
        self.assertEqual(self.flags, saved)
        self.viewport.queries.pop()("/World/Body", SimpleNamespace(x=1, y=2, z=3))
        self.assertEqual(self.flags, saved)

    def test_idle_handoff_preserves_old_command_frame_after_code_refresh(self):
        entry = self.record()
        state = self.adapter.export_state()
        self.adapter.close()
        self.origin += np.array([100, 0, 0])
        self.adapter.install()
        self.adapter.records.clear()
        self.adapter.adopt_state(state)
        self.adapter._prepare_operation("Undo", {})
        np.testing.assert_array_equal(entry.command._new_transform_matrix[3, :3], [-85, 25, 35])

    def test_handoff_rejects_other_session_and_active_gesture_without_mutation(self):
        self.record()
        state = self.adapter.export_state()
        state["session"] = "different"
        before = list(self.adapter.records)
        with self.assertRaisesRegex(CameraAdapterLimitation, "match"):
            self.adapter.adopt_state(state)
        self.assertEqual(list(self.adapter.records), before)
        self.flags["interaction_active"] = [1]
        with self.assertRaisesRegex(CameraAdapterLimitation, "idle"):
            self.adapter.export_state()

    def test_handoff_rejects_unrelated_camera_transactionally(self):
        self.record()
        state = self.adapter.export_state()
        command = TransformPrimCommand("/World/Other")
        state["records"].append((command, state["records"][0][1]))
        before = list(self.adapter.records)
        with self.assertRaisesRegex(CameraAdapterLimitation, "different camera"):
            self.adapter.adopt_state(state)
        self.assertEqual(list(self.adapter.records), before)

    def test_verified_legacy_handoff_validates_source_and_layout(self):
        self.record()
        self.adapter.export_state = None
        with self.assertRaisesRegex(CameraAdapterLimitation, "revision"):
            CameraFrameAdapter.state_from_adapter(self.adapter, "unknown")
        state = CameraFrameAdapter.state_from_adapter(self.adapter, LEGACY_STATE_SOURCE_SHA256)
        self.assertEqual(len(state["records"]), 1)
        self.adapter.adopt_state(state)
        self.adapter.pending = set()
        with self.assertRaisesRegex(CameraAdapterLimitation, "layout"):
            CameraFrameAdapter.state_from_adapter(self.adapter, LEGACY_STATE_SOURCE_SHA256)
        self.adapter.pending = {}

    def test_changed_basis_and_oversized_groups_fail_before_mutation(self):
        entry = self.record()
        self.rotation = np.diag([-1.0, -1.0, 1.0])
        with self.assertRaisesRegex(CameraAdapterLimitation, "axes"):
            self.adapter._prepare_operation("Undo", {})
        self.rotation = np.eye(3)
        self.stack.append(Entry(TransformPrimCommand("/World/Other"), "TransformPrimCommand", 1, 11, None))
        with patch.dict("os.environ", {"OBS_CAMERA_ADAPTER_MAX_GROUP_ENTRIES": "1"}), self.assertRaisesRegex(CameraAdapterLimitation, "bound"):
            self.adapter._prepare_operation("Undo", {})
        np.testing.assert_array_equal(entry.command._old_transform_matrix[3, :3], [10, 20, 30])

    def test_zoom_hooks_restore_native_methods_and_do_not_accumulate_after_refresh(self):
        old = self.adapter.zoom_hooks.copy()
        projection = self.adapter.projection_original
        self.assertEqual(self.adapter.capabilities()["zoom_hooks"], 2)
        self.adapter.close()
        self.assertIs(self.manipulator.model.calculate_pixel_to_world, projection)
        for gesture, original, wrapper in old:
            self.assertIs(gesture.on_mouse_move, original)
        self.adapter.install()
        self.assertEqual(len(self.adapter.zoom_hooks), 2)
        self.assertIs(self.adapter.projection_original, projection)

    def test_missing_zoom_api_rolls_back_all_adapter_hooks(self):
        self.adapter.close()
        self.manipulator.get_gestures = lambda: []
        mode = self.manipulator.model._broadcast_mode
        with self.assertRaisesRegex(CameraAdapterLimitation, "unavailable"):
            self.adapter.install()
        self.assertIs(self.manipulator.model._broadcast_mode, mode)
        self.assertEqual(self.commands.callbacks, {})

    def test_installed_scroll_hook_removes_units_gain_and_uses_current_pivot(self):
        from pxr import Gf

        frustum = Gf.Frustum()
        frustum.SetPerspective(60.0, 16 / 9, 1e-5, 1e11)
        fractions = []
        model = self.manipulator.model
        gesture = self.gestures[1]
        for units in (1.0, 1000.0):
            self.units = units
            initial = np.eye(4)
            current = initial.copy()
            current[3, 2] = 2e11 / units
            coi = np.array([0.0, 0.0, -1e12 / units])
            actual_distance = 1.2e12 / units
            values = {
                "initial_transform": initial.ravel().tolist(),
                "transform": current.ravel().tolist(),
                "projection": np.array(frustum.ComputeProjectionMatrix()).ravel().tolist(),
                "world_speed": [1, 1, 1],
            }
            model.get_as_floats = lambda name: values[name]
            model.get_item = lambda name: name
            gesture.orthographic = False
            gesture.disable_zoom = False
            gesture.center_of_interest = coi
            gesture.zoom_speed = [np.sqrt(2)]
            gesture.move_speed = [1, 1, 1]
            gesture._ZoomScrollGesture__center_of_interest = coi
            output = []
            gesture._accumulate_values = lambda item, *amount: output.append(amount)
            gesture.on_mouse_move([0, 0.025 * np.log10(np.linalg.norm(coi))])
            fraction = np.linalg.norm(output[-1]) / actual_distance
            self.assertGreater(fraction, 0.0)
            self.assertLess(fraction, 1.0)
            fractions.append(fraction)
        self.assertAlmostEqual(*fractions, places=14)

    def test_native_zoom_applies_surface_constraint_before_accumulating_camera_motion(self):
        from pxr import Gf

        frustum = Gf.Frustum()
        frustum.SetPerspective(60.0, 16 / 9, 1e-5, 1e11)
        initial = np.eye(4)
        current = initial.copy()
        current[3, 2] = 10.0
        model = self.manipulator.model
        gesture = self.gestures[0]
        values = {
            "initial_transform": initial.ravel().tolist(),
            "transform": current.ravel().tolist(),
            "projection": np.array(frustum.ComputeProjectionMatrix()).ravel().tolist(),
            "world_speed": [1, 1, 1],
        }
        model.get_as_floats = lambda name: values[name]
        model.get_item = lambda name: name
        gesture.orthographic = False
        gesture.disable_zoom = False
        gesture.center_of_interest = [0, 0, -100.0]
        gesture.zoom_speed = [1.0]
        gesture.move_speed = [1.0, 1.0, 1.0]
        calls = []
        output = []

        def constraint(transform, pivot, movement):
            calls.append((transform, pivot, movement))
            return movement * 0.25

        self.adapter.zoom_constraint = constraint
        gesture._accumulate_values = lambda item, *amount: output.append(np.array(amount))
        gesture.on_mouse_move([0, 0.1])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(output), 1)
        np.testing.assert_array_equal(calls[0][0], current.ravel())
        np.testing.assert_allclose(output[0], calls[0][2] * 0.25)
        np.testing.assert_array_equal(values["transform"], current.ravel())

    def test_stale_and_orthographic_zoom_delegate_without_touching_native_behavior(self):
        gesture = self.gestures[0]
        gesture.orthographic = True
        gesture.on_mouse_move([0.1, 0.2])
        self.assertEqual(gesture.calls, [[0.1, 0.2]])
        self.current = False
        gesture.orthographic = False
        gesture.on_mouse_move([0.3, 0.4])
        self.assertEqual(gesture.calls, [[0.1, 0.2], [0.3, 0.4]])


if __name__ == "__main__":
    unittest.main()
