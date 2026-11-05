"""Validate native controls with proven visible geometry and exact dispatcher outcomes."""

import json
import math
import time

from .common import knob


def widget_bounds(widget):
    left = float(widget.screen_position_x)
    top = float(widget.screen_position_y)
    return [left, top, left + float(widget.computed_content_width), top + float(widget.computed_content_height)]


def inside_bounds(bounds, clip, tolerance):
    return (
        bounds[2] > bounds[0]
        and bounds[3] > bounds[1]
        and bounds[0] >= clip[0] - tolerance
        and bounds[1] >= clip[1] - tolerance
        and bounds[2] <= clip[2] + tolerance
        and bounds[3] <= clip[3] + tolerance
    )


def clipped_bounds(bounds, clip):
    result = [max(bounds[0], clip[0]), max(bounds[1], clip[1]), min(bounds[2], clip[2]), min(bounds[3], clip[3])]
    return result if result[2] > result[0] and result[3] > result[1] else None


def follows_scroll(before, after, delta, tolerance):
    return (
        abs(delta) > tolerance
        and abs((after[1] - before[1]) - delta) <= tolerance
        and abs((after[3] - before[3]) - delta) <= tolerance
        and abs(after[0] - before[0]) <= tolerance
        and abs(after[2] - before[2]) <= tolerance
    )


def scroll_stops(maximum, height, overlap):
    if maximum < 0 or height <= 0 or not 0 < overlap < 1:
        raise ValueError("native scroll scan requires a positive viewport and overlap between zero and one")
    step = height * (1 - overlap)
    return [min(index * step, maximum) for index in range(math.ceil(maximum / step) + 1)]


def expected_parameters(runtime, control):
    parameters = dict(control.params)
    if control.model:
        argument, model, attribute = control.model
        parameters[argument] = getattr(getattr(runtime, model), attribute)
    return parameters


def verify_operation(control, parameters, operation):
    if operation.get("source") != "button" or operation.get("action") != control.action or operation.get("params") != parameters:
        raise RuntimeError(f"native input invoked the wrong control: expected={control.identifier} expected_params={parameters} observed={operation}")


class NativeDirector:
    def __init__(self, runtime):
        import omni.kit.app
        import omni.ui as ui

        self.runtime = runtime
        self.app = omni.kit.app.get_app()
        self.ui = ui
        self.app.get_extension_manager().set_extension_enabled_immediate("omni.kit.ui_test", True)
        import omni.kit.ui_test as ui_test

        self.ui_test = ui_test
        self.controls = {control.identifier: (control, widget) for control, widget in runtime.director_controls}
        self.widgets = []

        def walk(widget):
            self.widgets.append(widget)
            for child in ui.Inspector.get_children(widget):
                walk(child)

        walk(runtime.window.frame)
        scrollers = [widget for widget in self.widgets if isinstance(widget, ui.ScrollingFrame)]
        if len(scrollers) != 1:
            raise RuntimeError(f"native director requires one owned scrolling frame, found {len(scrollers)}")
        self.scroller = scrollers[0]
        self.original_scroll = self.scroller.scroll_y
        self.original_collapsed = [(widget, widget.collapsed) for widget in self.widgets if isinstance(widget, ui.CollapsableFrame)]
        self.original_window = self.window_state()

    def window_state(self):
        window = self.runtime.window
        return {"docked": window.docked, "position": [window.position_x, window.position_y], "size": [window.width, window.height]}

    async def settle(self):
        for _ in range(knob("OBS_UI_TEST_SCROLL_UPDATES", 3)):
            await self.app.next_update_async()

    async def prepare(self):
        for widget, _ in self.original_collapsed:
            widget.collapsed = False
        self.runtime.window.focus()
        await self.settle()

    async def restore(self):
        for widget, collapsed in self.original_collapsed:
            widget.collapsed = collapsed
        self.scroller.scroll_y = self.original_scroll
        await self.settle()
        if self.window_state() != self.original_window:
            raise RuntimeError("native validation changed the director window docking, position or size")

    def select(self, label, action=None):
        matches = [control for control, _ in self.controls.values() if control.label == label and (action is None or control.action == action)]
        if len(matches) != 1:
            raise RuntimeError(f"expected one native control {label!r} action={action!r}, found {len(matches)}")
        return matches[0]

    def geometry(self):
        return {identifier: widget_bounds(widget) for identifier, (_, widget) in self.controls.items()}

    async def hit_test(self, bounds, clip):
        if not hasattr(self.runtime, "director_hovered"):
            raise RuntimeError("native validation requires director hover evidence; refresh the director")
        speed = knob("OBS_UI_TEST_INPUT_SPEED", 2)
        await self.ui_test.emulate_mouse_move(self.ui_test.Vec2(clip[0] - knob("OBS_UI_HOVER_MARGIN_PX", 8.0), clip[1]), human_delay_speed=speed)
        await self.settle()
        self.runtime.director_hovered.clear()
        await self.ui_test.emulate_mouse_move(self.ui_test.Vec2((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2), human_delay_speed=speed)
        await self.settle()
        return set(self.runtime.director_hovered)

    async def reveal(self, control):
        if control.identifier not in self.controls:
            raise RuntimeError(f"native control disappeared: {control.identifier}")
        self.runtime.window.focus()
        await self.settle()
        tolerance = knob("OBS_UI_LAYOUT_EDGE_TOL_PX", 2.0)
        probe = knob("OBS_UI_SCROLL_PROBE_PX", 8.0)
        if probe <= tolerance:
            raise ValueError("native geometry scroll probe must exceed its position tolerance")
        maximum = float(self.scroller.scroll_y_max)
        clip = widget_bounds(self.scroller)
        stops = [float(self.scroller.scroll_y), *scroll_stops(maximum, clip[3] - clip[1], knob("OBS_UI_SCROLL_SCAN_OVERLAP", 0.5))]
        attempts = []
        for stop in dict.fromkeys(stops):
            self.scroller.scroll_y = stop
            await self.settle()
            before = self.geometry()
            before_scroll = float(self.scroller.scroll_y)
            before_content = float(self.runtime.director_content.screen_position_y)
            destination = min(maximum, before_scroll + probe) if before_scroll + probe <= maximum else max(0.0, before_scroll - probe)
            self.scroller.scroll_y = destination
            await self.settle()
            before = self.geometry()
            before_content = float(self.runtime.director_content.screen_position_y)
            self.scroller.scroll_y = stop
            await self.settle()
            after = self.geometry()
            after_scroll = float(self.scroller.scroll_y)
            delta = float(self.runtime.director_content.screen_position_y) - before_content
            clip = widget_bounds(self.scroller)
            fresh = {identifier: bounds for identifier, bounds in after.items() if follows_scroll(before[identifier], bounds, delta, tolerance) or maximum == 0}
            bounds = after[control.identifier]
            attempts.append(
                {
                    "scroll_before": before_scroll,
                    "scroll_probe": destination,
                    "scroll_after": after_scroll,
                    "content_delta_y": delta,
                    "target_bounds": bounds,
                    "target_fresh": control.identifier in fresh,
                }
            )
            if control.identifier not in fresh or not inside_bounds(bounds, clip, tolerance):
                continue
            overlaps = []
            for identifier, other in fresh.items():
                if identifier == control.identifier:
                    continue
                visible = clipped_bounds(other, clip)
                if visible is None:
                    continue
                dx = min(bounds[2], visible[2]) - max(bounds[0], visible[0])
                dy = min(bounds[3], visible[3]) - max(bounds[1], visible[1])
                if dx > tolerance and dy > tolerance:
                    overlaps.append(identifier)
            hit = await self.hit_test(bounds, clip)
            attempts[-1]["native_hover_identifiers"] = sorted(hit)
            if control.identifier not in hit:
                continue
            if len(hit) != 1:
                raise RuntimeError(f"visible native controls overlap {control.identifier}: {sorted(hit)}")
            return {
                "identifier": control.identifier,
                "label": control.label,
                "bounds": bounds,
                "clip_bounds": clip,
                "scroll_y": after_scroll,
                "scroll_y_max": maximum,
                "fresh_geometry_candidates": {identifier: bounds for identifier, bounds in fresh.items() if clipped_bounds(bounds, clip) is not None},
                "cached_geometry_overlaps": overlaps,
                "native_hover_identifiers": sorted(hit),
                "overlapping_controls": [],
                "geometry_probes": attempts,
                "window": self.window_state(),
            }
        raise RuntimeError(f"native control could not be proven visible: {control.identifier}; probes={attempts}")

    async def click(self, control, accepted_only=False, stall_s=None):
        stall_s = knob("OBS_UI_TEST_ACTION_STALL_S", 15.0) if stall_s is None else float(stall_s)
        if not math.isfinite(stall_s) or stall_s <= 0:
            raise ValueError("native click requires a positive finite progress stall window")
        geometry = await self.reveal(control)
        widget = self.controls[control.identifier][1]
        if not widget.enabled:
            raise RuntimeError(f"native control is disabled: {control.identifier}; prerequisite={widget.tooltip}")
        parameters = expected_parameters(self.runtime, control)
        before = set(self.runtime.activity.operations)
        started = time.perf_counter()
        changed = started
        previous = None
        bounds = geometry["bounds"]
        position = self.ui_test.Vec2((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
        await self.ui_test.emulate_mouse_move_and_click(position, human_delay_speed=knob("OBS_UI_TEST_INPUT_SPEED", 2))
        while True:
            await self.app.next_update_async()
            records = [record for key, record in self.runtime.activity.operations.items() if key not in before and record.get("source") == "button"]
            if records:
                if len(records) != 1:
                    raise RuntimeError(f"native click produced several button actions: {records}")
                operation = records[0]
                verify_operation(control, parameters, operation)
                signature = json.dumps({key: value for key, value in operation.items() if key != "utc"}, sort_keys=True, default=str)
                if signature != previous:
                    previous = signature
                    changed = time.perf_counter()
                if operation["event"] == "action.completed" or accepted_only and operation["event"] in ("action.accepted", "action.progress"):
                    break
                if operation["event"] in ("action.failed", "action.cancelled"):
                    raise RuntimeError(f"native control failed: {operation}")
            if time.perf_counter() - changed > stall_s:
                raise RuntimeError(f"native click stopped making progress: {control.identifier}; operations={records}; geometry={geometry}")
        return {
            "label": control.label,
            "identifier": control.identifier,
            "expected_action": control.action,
            "expected_parameters": parameters,
            "operation": operation,
            "elapsed_s": time.perf_counter() - started,
            "geometry": geometry,
        }
