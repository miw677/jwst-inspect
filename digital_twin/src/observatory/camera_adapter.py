"""Keep session-scoped Kit camera commands and pending picks in one render frame."""

import weakref
from functools import partial

import numpy as np

from .common import knob

PINNED_API_REFERENCES = {
    "manipulator": "omni.kit.manipulator.camera-110.1.0+00c488ae:usd_camera_manipulator.py:305-443; viewport_camera_manipulator.py:167-237; gesturebase.py:175-184; model.py:725-734",
    "undo": "omni.kit.commands-1.5.0+00c488ae.lx64.r.cp312:undo.py:140-145,208-282,315-335; history.py:71-89; command.py:298-324",
    "commands": "omni.usd-1.18.0+00c488ae.lx64.r.cp312:usd_commands.py:2089-2125,2522-2578",
    "zoom": "omni.kit.manipulator.camera-110.1.0+00c488ae:gestures.py:211-228,279-285; model.py:454-467; gesturebase.py:64-149",
}
LEGACY_STATE_SOURCE_SHA256 = "5df5c1ed157696809daf71130ae8660442afd6ff05d8b67823753c981e943c03"


class CameraAdapterLimitation(RuntimeError):
    pass


def _shift_value(value, shift, matrix=False):
    result = np.asarray(value, dtype=np.float64).copy()
    if matrix:
        if result.shape != (4, 4):
            raise CameraAdapterLimitation("camera undo matrix has an unsupported shape")
        result[3, :3] -= shift
    else:
        if result.shape != (3,):
            raise CameraAdapterLimitation("camera undo translation has an unsupported shape")
        result -= shift
    if not np.isfinite(result).all():
        raise CameraAdapterLimitation("camera undo coordinates are not finite")
    if isinstance(value, np.ndarray):
        return result
    if isinstance(value, list):
        return result.tolist()
    if isinstance(value, tuple):
        return tuple(result.tolist())
    return type(value)(*result.ravel().tolist())


class _ViewportQueries:
    def __init__(self, adapter, viewport):
        self.adapter = adapter
        self.viewport = viewport
        self.movement_flags = None

    def __getattr__(self, name):
        return getattr(self.viewport, name)

    def map_ndc_to_texture_pixel(self, *args, **kwargs):
        pixel, selected = self.viewport.map_ndc_to_texture_pixel(*args, **kwargs)
        if selected is None:
            return pixel, None
        selected_id = getattr(selected, "id", None)
        if selected is self.viewport or (selected_id is not None and selected_id == getattr(self.viewport, "id", None)):
            self.movement_flags = {
                name: list(self.adapter.manipulator.model.get_as_ints(name)) for name in ("disable_pan", "disable_tumble", "disable_look", "disable_zoom")
            }
            return pixel, self
        self.adapter._report("cross-viewport camera picking has no verified shared render frame")
        raise CameraAdapterLimitation(self.adapter.last_limitation)

    def request_query(self, pixel, callback, *args, **kwargs):
        owner = self.adapter
        if not owner.current_camera():
            return self.viewport.request_query(pixel, callback, *args, **kwargs)
        source = owner._frame()
        token = object()
        owner.query_serial += 1
        owner.pending[token] = {"gesture": owner.gesture_serial, "serial": owner.query_serial, "flags": self.movement_flags}
        self.movement_flags = None

        def completed(path, position, *extra, **named):
            restore = False
            try:
                if not owner.installed or not owner.current_camera():
                    owner._report("stale camera pick discarded")
                    return
                state = owner.pending.get(token)
                if state is None or state["gesture"] != owner.gesture_serial or state["serial"] != owner.query_serial:
                    owner._report("camera pick discarded after a newer gesture or query")
                    return
                if not owner._same_frame(source, owner._frame()):
                    restore = True
                    owner._report("camera pick discarded after an unsupported frame change")
                    return
                callback(path, position, *extra, **named)
            except Exception:
                restore = True
                raise
            finally:
                owner._release_query(token, restore)

        try:
            return self.viewport.request_query(pixel, completed, *args, **kwargs)
        except Exception:
            owner._release_query(token, True)
            raise


class CameraFrameAdapter:
    def __init__(
        self, manipulator, camera_path, session, frame, is_current, emit=None, commands=None, undo=None, history=None, on_gesture=None, zoom_constraint=None
    ):
        self.manipulator = manipulator
        self.camera_path = str(camera_path)
        self.session = str(session)
        self.frame = frame
        self.is_current = is_current
        self.emit = emit
        self.commands = commands
        self.undo = undo
        self.history = history
        self.records = weakref.WeakKeyDictionary()
        self.pending = {}
        self.callbacks = []
        self.installed = False
        self.viewport = getattr(manipulator, "_ViewportCameraManipulator__viewport_api", None)
        self.proxy = None
        self.last_limitation = None
        self.on_gesture = on_gesture
        self.mode_original = None
        self.mode_wrapper = None
        self.zoom_constraint = zoom_constraint
        self.gesture_serial = 0
        self.query_serial = 0
        self.projection_original = None
        self.projection_wrapper = None
        self.zoom_hooks = []

    def _report(self, message):
        self.last_limitation = message
        if self.emit:
            self.emit("camera.adapter.warning", session=self.session, message=message)

    def _limit(self):
        value = knob("OBS_CAMERA_ADAPTER_MAX_GROUP_ENTRIES", 4096)
        if value < 1:
            raise ValueError("camera adapter group bound must be positive")
        return value

    def _frame(self):
        return self._copy_frame(self.frame())

    @staticmethod
    def _copy_frame(value):
        origin = np.asarray(value["origin_m"], dtype=np.float64)
        rotation = np.asarray(value["rotation"], dtype=np.float64)
        units = float(value["units"])
        if (
            origin.shape != (3,)
            or rotation.shape != (3, 3)
            or not np.isfinite(origin).all()
            or not np.isfinite(rotation).all()
            or not np.isfinite(units)
            or units <= 0
        ):
            raise CameraAdapterLimitation("camera adapter frame is invalid")
        return {"origin_m": origin.copy(), "rotation": rotation.copy(), "units": units}

    @staticmethod
    def _same_frame(a, b):
        return a["units"] == b["units"] and np.array_equal(a["rotation"], b["rotation"]) and np.array_equal(a["origin_m"], b["origin_m"])

    def current_camera(self):
        return bool(self.is_current()) and self.viewport is not None and str(self.viewport.camera_path) == self.camera_path

    def install(self):
        if self.installed:
            return self.capabilities()
        if not self.current_camera():
            raise CameraAdapterLimitation("camera adapter requires the current session camera")
        model = self.manipulator.model
        if any(model.get_as_ints(name) and model.get_as_ints(name)[0] for name in ("interaction_active", "interaction_animating")):
            raise CameraAdapterLimitation("install the camera adapter between gestures; an existing pick has no origin provenance")
        if self.commands is None:
            import omni.kit.commands as commands
            import omni.kit.undo as undo
            from omni.kit.undo import history

            self.commands = commands
            self.undo = undo
            self.history = history
        self._frame()
        self.proxy = _ViewportQueries(self, self.viewport)
        try:
            for name in ("TransformPrimCommand", "TransformPrimSRTCommand"):
                self.callbacks.append(self.commands.register_callback(name, self.commands.POST_DO_CALLBACK, partial(self._record_post, name)))
            for operation in ("Undo", "Redo", "Repeat"):
                self.callbacks.append(self.commands.register_callback(operation, self.commands.PRE_DO_CALLBACK, partial(self._prepare_operation, operation)))
            self.mode_original = getattr(model, "_broadcast_mode", None)
            if not callable(self.mode_original):
                raise CameraAdapterLimitation("gesture ownership hook differs from the pinned model API")
            self.mode_wrapper = self._begin_gesture
            model._broadcast_mode = self.mode_wrapper
            self._install_zoom()
            self.manipulator._ViewportCameraManipulator__viewport_api = self.proxy
            self.installed = True
        except Exception:
            self.close()
            raise
        return self.capabilities()

    def close(self):
        for token in list(self.pending):
            self._release_query(token, True)
        self.installed = False
        if getattr(self.manipulator, "_ViewportCameraManipulator__viewport_api", None) is self.proxy:
            self.manipulator._ViewportCameraManipulator__viewport_api = self.viewport
        if self.mode_wrapper is not None and getattr(self.manipulator.model, "_broadcast_mode", None) is self.mode_wrapper:
            self.manipulator.model._broadcast_mode = self.mode_original
        self.mode_wrapper = None
        if self.projection_wrapper is not None and self.manipulator.model.calculate_pixel_to_world is self.projection_wrapper:
            self.manipulator.model.calculate_pixel_to_world = self.projection_original
        self.projection_wrapper = None
        for gesture, original, wrapper in self.zoom_hooks:
            if gesture.on_mouse_move is wrapper:
                gesture.on_mouse_move = original
        self.zoom_hooks.clear()
        for callback in self.callbacks:
            self.commands.unregister_callback(callback)
        self.callbacks.clear()

    def capabilities(self):
        return {
            "session": self.session,
            "camera_path": self.camera_path,
            "installed": self.installed,
            "pending_queries": len(self.pending),
            "tracked_commands": len(self.records),
            "gesture_ownership_hook": self.mode_wrapper is not None,
            "zoom": "multiplicative perspective distance; stage-unit invariant wheel gain; native orthographic behavior",
            "zoom_hooks": len(self.zoom_hooks),
            "undo": "camera commands created after installation; pure origin translations",
            "picking": "origin rebases deferred while this manipulator has a pending query",
            "limitations": [
                "pre-install camera history has no reliable origin",
                "opaque pick callbacks contain no rendered-frame serial",
                "cross-viewport picks require verified shared frame provenance",
                "render-frame rotation or unit changes require a separate adapter",
                "oversized command groups exceed the bounded inspection capability",
            ],
            "last_limitation": self.last_limitation,
            "api_references": PINNED_API_REFERENCES,
        }

    def _install_zoom(self):
        model = self.manipulator.model
        self.projection_original = getattr(model, "calculate_pixel_to_world", None)
        if not callable(self.projection_original) or not callable(getattr(self.manipulator, "get_gestures", None)):
            raise CameraAdapterLimitation("native zoom hooks differ from the pinned model API")
        gestures = {
            type(gesture).__name__: gesture for gesture in self.manipulator.get_gestures() if type(gesture).__name__ in ("ZoomGesture", "ZoomScrollGesture")
        }
        if set(gestures) != {"ZoomGesture", "ZoomScrollGesture"}:
            raise CameraAdapterLimitation("native perspective zoom gestures are unavailable")
        self.projection_wrapper = self._pixel_to_world
        model.calculate_pixel_to_world = self.projection_wrapper
        for name, gesture in gestures.items():
            original = gesture.on_mouse_move
            wrapper = partial(self._zoom_mouse, gesture, original, name == "ZoomScrollGesture")
            self.zoom_hooks.append((gesture, original, wrapper))
            gesture.on_mouse_move = wrapper

    def _pixel_to_world(self, position):
        if not self.installed or not self.current_camera():
            return self.projection_original(position)
        from .frames import perspective_ndc_scale

        model = self.manipulator.model
        scale = perspective_ndc_scale(position, model.get_as_floats("projection"))
        if scale is None:
            return self.projection_original(position)
        model.set_floats("ndc_scale", scale.tolist())

    def _zoom_mouse(self, gesture, original, scroll, movement):
        if not self.installed or not self.current_camera() or gesture.orthographic:
            return original(movement)
        if gesture.disable_zoom:
            return None
        from .frames import current_camera_pivot, logarithmic_zoom_translation

        model = gesture.model
        coi = np.asarray(gesture.center_of_interest, dtype=np.float64)
        motion = np.asarray(movement, dtype=np.float64)
        if scroll:
            anchor = getattr(gesture, "_ZoomScrollGesture__center_of_interest", None)
            length = np.linalg.norm(coi if anchor is None else np.asarray(anchor, dtype=np.float64))
            motion = motion / np.log10(max(10.0, length))
        pivot = current_camera_pivot(coi, model.get_as_floats("initial_transform"), model.get_as_floats("transform"))
        speed = list(model.get_as_floats("world_speed")) or [1.0, 1.0, 1.0]
        if len(speed) == 1:
            speed *= 3
        elif len(speed) == 2:
            speed.append(0.0)
        movement = logarithmic_zoom_translation(pivot, motion, model.get_as_floats("projection"), speed, gesture.zoom_speed[0], gesture.move_speed[2])
        if self.zoom_constraint is not None:
            movement = self.zoom_constraint(model.get_as_floats("transform"), pivot, movement)
        gesture._accumulate_values(model.get_item("move"), *movement.tolist())

    def _begin_gesture(self, mode):
        if mode:
            self.gesture_serial += 1
            if self.on_gesture is not None and self.installed and self.current_camera():
                self.on_gesture(mode)
        return self.mode_original(mode)

    def _release_query(self, token, restore):
        state = self.pending.pop(token, None)
        if restore and state and self.installed and self.current_camera() and state["gesture"] == self.gesture_serial and state["serial"] == self.query_serial:
            for name, value in (state["flags"] or {}).items():
                self.manipulator.model.set_ints(name, value)

    def can_rebase(self):
        return not self.pending

    def _require_idle(self):
        model = self.manipulator.model
        if self.pending or any(model.get_as_ints(name) and model.get_as_ints(name)[0] for name in ("interaction_active", "interaction_animating")):
            raise CameraAdapterLimitation("camera provenance handoff requires an idle manipulator with no pending query")
        if not self.installed or not self.current_camera():
            raise CameraAdapterLimitation("camera provenance handoff requires the current installed adapter")

    def export_state(self):
        self._require_idle()
        if len(self.records) > self._limit():
            raise CameraAdapterLimitation("camera provenance handoff exceeded its configured bound")
        records = [
            (command, {"frame": self._copy_frame(record["frame"]), "history_keys": set(record["history_keys"])}) for command, record in self.records.items()
        ]
        return {
            "schema": "observatory-camera-adapter-state-v1",
            "session": self.session,
            "camera_path": self.camera_path,
            "viewport": self.viewport,
            "model": self.manipulator.model,
            "records": records,
        }

    @classmethod
    def state_from_adapter(cls, adapter, source_sha256=None):
        exporter = getattr(adapter, "export_state", None)
        if callable(exporter):
            return exporter()
        if source_sha256 != LEGACY_STATE_SOURCE_SHA256 or type(adapter).__name__ != cls.__name__ or type(adapter).__module__ != cls.__module__:
            raise CameraAdapterLimitation("legacy camera provenance source is not the verified adapter revision")
        if (
            not isinstance(adapter.records, weakref.WeakKeyDictionary)
            or not isinstance(adapter.pending, dict)
            or adapter.proxy.adapter is not adapter
            or adapter.proxy.viewport is not adapter.viewport
        ):
            raise CameraAdapterLimitation("legacy camera provenance layout differs from its verified revision")
        cls._require_idle(adapter)
        if len(adapter.records) > adapter._limit():
            raise CameraAdapterLimitation("legacy camera provenance handoff exceeded its configured bound")
        records = []
        for command, record in adapter.records.items():
            if (
                not adapter._owns(command)
                or set(record) != {"frame", "history_keys"}
                or not isinstance(record["history_keys"], set)
                or len(record["history_keys"]) > adapter._limit()
            ):
                raise CameraAdapterLimitation("legacy camera provenance record differs from its verified revision")
            records.append((command, {"frame": cls._copy_frame(record["frame"]), "history_keys": set(record["history_keys"])}))
        return {
            "schema": "observatory-camera-adapter-state-v1",
            "session": adapter.session,
            "camera_path": adapter.camera_path,
            "viewport": adapter.viewport,
            "model": adapter.manipulator.model,
            "records": records,
        }

    def adopt_state(self, state):
        self._require_idle()
        if (
            state.get("schema") != "observatory-camera-adapter-state-v1"
            or state.get("session") != self.session
            or state.get("camera_path") != self.camera_path
            or state.get("viewport") is not self.viewport
            or state.get("model") is not self.manipulator.model
        ):
            raise CameraAdapterLimitation("camera provenance handoff does not match this session and manipulator")
        records = state.get("records", [])
        if len(records) > self._limit():
            raise CameraAdapterLimitation("camera provenance handoff exceeded its configured bound")
        restored = weakref.WeakKeyDictionary()
        for command, record in records:
            if not self._owns(command):
                raise CameraAdapterLimitation("camera provenance handoff contains a different camera or context")
            if len(record["history_keys"]) > self._limit():
                raise CameraAdapterLimitation("camera provenance history exceeded its configured bound")
            restored[command] = {"frame": self._copy_frame(record["frame"]), "history_keys": set(record["history_keys"])}
        self.records = restored
        return self.capabilities()

    def _owns(self, command):
        if str(getattr(command, "_path", "")) != self.camera_path:
            return False
        context = getattr(command, "_usd_context_name", None)
        if context is None:
            usd_context = getattr(command, "_usd_context", None)
            context = usd_context.get_name() if usd_context is not None else None
        return context == getattr(self.viewport, "usd_context_name", "")

    def _record_post(self, name, info):
        if not self.installed or not self.current_camera() or str(info.get("path", "")) != self.camera_path:
            return
        if info.get("usd_context_name", "") != self.viewport.usd_context_name:
            return
        for index, entry in enumerate(reversed(self.undo.get_undo_stack())):
            if index >= self._limit():
                self._report("camera undo command lookup exceeded its configured bound")
                return
            if entry.name.removesuffix("Command") != name.removesuffix("Command") or not self._owns(entry.command):
                continue
            record = self.records.get(entry.command)
            if record is None:
                record = {"frame": self._frame(), "history_keys": set()}
                self.records[entry.command] = record
            record["history_keys"].add(entry.history_key)
            return
        self._report("camera command could not be bound to an undo entry")

    def _plan_sync(self, command, destination):
        record = self.records.get(command)
        if record is None:
            raise CameraAdapterLimitation("camera undo predates frame tracking; its origin cannot be reconstructed safely")
        previous = record["frame"]
        if previous["units"] != destination["units"] or not np.array_equal(previous["rotation"], destination["rotation"]):
            raise CameraAdapterLimitation("camera undo does not support changed render axes or units")
        shift = (destination["origin_m"] - previous["origin_m"]) @ destination["rotation"] / destination["units"]
        attributes = {}
        parameters = {}
        for name, key, matrix in (
            ("_old_transform_matrix", "old_transform_matrix", True),
            ("_new_transform_matrix", "new_transform_matrix", True),
            ("_old_translation", "old_translation", False),
            ("_new_translation", "new_translation", False),
        ):
            value = getattr(command, name, None)
            if value is not None:
                attributes[name] = _shift_value(value, shift, matrix)
                parameters[key] = attributes[name]
        if not attributes:
            raise CameraAdapterLimitation("unsupported camera undo command representation")
        if len(record["history_keys"]) > self._limit():
            raise CameraAdapterLimitation("camera redo history exceeded its configured bound")
        histories = []
        for key in record["history_keys"]:
            entry = self.history.get_history_item(key)
            if entry is not None:
                histories.append((key, {**entry.kwargs, **parameters}))
        return command, record, attributes, histories, destination

    def _commit(self, plans):
        for command, record, attributes, histories, destination in plans:
            for name, value in attributes.items():
                setattr(command, name, value)
            for key, kwargs in histories:
                self.history.change_history(key, kwargs=kwargs)
            record["frame"] = destination

    def before_rebase(self, origin_shift):
        if not self.installed or not self.current_camera():
            raise CameraAdapterLimitation("camera adapter is stale or is not installed")
        if self.pending:
            raise CameraAdapterLimitation("defer the origin change while a camera pick is pending")
        shift = np.asarray(origin_shift, dtype=np.float64)
        if shift.shape != (3,) or not np.isfinite(shift).all():
            raise ValueError("camera origin shift must be finite")
        model = self.manipulator.model
        if not any(model.get_as_ints(name) and model.get_as_ints(name)[0] for name in ("interaction_active", "interaction_animating")):
            return
        commands = list((getattr(self.manipulator, "_undoable_commands", None) or {}).values())
        if len(commands) > self._limit():
            raise CameraAdapterLimitation("active camera command group exceeded its configured bound")
        destination = self._frame()
        plans = [self._plan_sync(command, destination) for command in commands if command is not None and self._owns(command)]
        decomposer = getattr(self.manipulator, "_UsdCameraManipulator__srt_decompose", None)
        updates = {}
        if decomposer is not None:
            for name in ("_SRTDecomposer__start_translation", "_SRTDecomposer__current_translation"):
                value = getattr(decomposer, name, None)
                if value is None:
                    raise CameraAdapterLimitation("SRT camera cache differs from the pinned API")
                updates[name] = _shift_value(value, shift)
        self._commit(plans)
        for name, value in updates.items():
            setattr(decomposer, name, value)

    def _selected_entries(self, operation):
        stack = self.undo.get_redo_stack() if operation == "Redo" else self.undo.get_undo_stack()
        if not stack:
            return []
        if operation == "Undo":
            selected = []
            for entry in reversed(stack):
                selected.append(entry)
                if len(selected) > self._limit():
                    raise CameraAdapterLimitation("undo group exceeds camera adapter inspection bound")
                if entry.level == 0:
                    break
            return selected
        root = stack[-1] if operation == "Redo" else next((entry for entry in reversed(stack) if entry.level == 0), None)
        if root is None:
            return []
        selected = []
        pending = [root]
        while pending:
            entry = pending.pop()
            selected.append(entry)
            if len(selected) > self._limit():
                raise CameraAdapterLimitation("redo group exceeds camera adapter inspection bound")
            command = entry.command
            if type(command).__name__ == "GroupCommand":
                method = getattr(command, "do", None)
                if not isinstance(method, partial) or getattr(method.func, "__name__", "") != "_execute_group_entries" or len(method.args) != 1:
                    raise CameraAdapterLimitation("Kit undo group differs from the pinned API")
                if len(method.args[0]) + len(pending) + len(selected) > self._limit():
                    raise CameraAdapterLimitation("redo group exceeds camera adapter inspection bound")
                pending.extend(method.args[0])
        return selected

    def _prepare_operation(self, operation, info):
        if not self.installed or not self.is_current():
            return
        try:
            entries = self._selected_entries(operation)
            destination = self._frame()
            plans = []
            seen = set()
            for entry in entries:
                command = entry.command
                if not self._owns(command) or id(command) in seen:
                    continue
                seen.add(id(command))
                plans.append(self._plan_sync(command, destination))
            self._commit(plans)
        except CameraAdapterLimitation as exc:
            self._report(str(exc))
            raise
