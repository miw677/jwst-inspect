"""Compact native Isaac flight panel; buttons send the same durable commands as the CLI."""
from __future__ import annotations

from copy import deepcopy
import math
import time

from interface.flight_control import FlightControl, OPERATOR_COMMANDS, available_flight_commands, bc_maneuver_support


class IsaacFlightControls:
    """Translate native pointer input into expiring manual commands; own no flight or lighting algorithms."""

    def __init__(self, control, *, config=None, session=None):
        import omni.kit.app
        import omni.ui as ui

        self.session = session
        self.config = deepcopy(config or {})
        if self.config.get("inspection_mode") == "total_nbv":
            from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
            # Unused archived region fields must not prevent Total's panel from opening; these are editable drafts.
            if not isinstance(self.config.get("segment_regions"), (list, tuple)):
                self.config["segment_regions"] = list(SEGMENT_REGIONS)
            target = self.config.get("segment_coverage_target")
            if type(target) not in (int, float) or not math.isfinite(target) or not 0 < target <= 1:
                self.config["segment_coverage_target"] = .95
        # A BC model's untrained maneuvers stay disabled here too; the model does not change within a session.
        self._unsupported = set((bc_maneuver_support(self.config) or {}).get("unsupported_commands", ()))
        if self.config.get("controller") == "bc":
            from autonomous.behavior_cloning.p5_region_checks import REGION_COVERAGE_TARGET

            # BC component tasks use the coverage target their region checks flew; its field stays locked.
            self.config["segment_coverage_target"] = REGION_COVERAGE_TARGET
        self._config_widgets = []
        self._segment_widgets = []
        self._total_widgets = []
        self.control = control
        self.root = control.path.parent
        self._held = None
        self._move = [0, 0, 0]
        self._last_send = 0.0
        self._notice = ""
        self._pending_mode = None
        self._last_ack = self._intent_stamp = None
        self._closed = self._syncing = False
        self._subscription = None
        self._motion_buttons = []
        self._mode_buttons = {}
        self._lighting = {}
        self.window = ui.Window("Flight controls", width=380, height=820)
        try:
            with self.window.frame, ui.ScrollingFrame():
                with ui.VStack(spacing=5, style={"margin": 8}):
                    self._status = ui.Label("Waiting for flight", height=20)
                    with ui.HStack(height=30, spacing=5):
                        self._pause = ui.Button("Pause", clicked_fn=self._start_or_toggle_pause)
                        ui.Spacer(width=12)
                        self._close = ui.Button("Close session", clicked_fn=lambda: self._send("close_session"),
                                                style={"background_color": 0xFF3030A0},
                                                tooltip="Close Isaac and release this session's GPU")
                    self._stop = ui.Button("Stop & keep results", height=28, clicked_fn=lambda: self._send("stop"))
                    self._config_group(ui, "Scene & mission", expanded=True)
                    self._apply_task = ui.Button("Start regional inspection", height=28,
                                                 clicked_fn=self._apply_segment_task)
                    self._resume_total = ui.Button("Switch to Total NBV", height=28,
                                                   clicked_fn=lambda: self._send("inspection_task", mode="total_nbv"))
                    with ui.CollapsableFrame("Manual flight & camera direction", collapsed=True):
                        with ui.VStack(spacing=5):
                            with ui.HStack(height=28, spacing=5):
                                self._mode_buttons["manual"] = ui.Button("Manual", clicked_fn=lambda: self._send("manual"))
                                self._mode_buttons["automatic"] = ui.Button("Resume automatic", clicked_fn=lambda: self._send("automatic"))
                            ui.Label("Position · relative to target", height=20)
                            self._direction_row(ui, [("↑ Forward", "move", (1, 0, 0))])
                            self._direction_row(ui, [("← Left", "move", (0, -1, 0)),
                                                     ("■ Brake", "brake", None), ("Right →", "move", (0, 1, 0))])
                            self._direction_row(ui, [("↓ Back", "move", (-1, 0, 0))])
                            self._direction_row(ui, [("⇧ Up · Closer", "move", (0, 0, 1)),
                                                     ("⇩ Down · Farther", "move", (0, 0, -1))])
                            self._speed = self._rate(ui, "Speed (m/s)", "speed_mps", 0.10, 0.8)
                            ui.Label("Camera direction · turns Inspector", height=20)
                            self._direction_row(ui, [("↑ Pitch up", "turn", (1, 0, 0))])
                            self._direction_row(ui, [("← Yaw left", "turn", (0, 1, 0)),
                                                     ("Yaw right →", "turn", (0, -1, 0))])
                            self._direction_row(ui, [("↓ Pitch down", "turn", (-1, 0, 0))])
                            self._direction_row(ui, [("↶ Roll left", "turn", (0, 0, -1)), ("↷ Roll right", "turn", (0, 0, 1))])
                            self._turn = self._rate(ui, "Turn (deg/s)", "turn_degps", 2, 8)
                            self._motion_buttons.append(ui.Button("Look at target", height=25,
                                                                  clicked_fn=lambda: self._send("look_at_target")))
                            self._motion_status = ui.Label("Click to move · Brake to hold · hold to turn", height=20,
                                                           tooltip="Up = Closer; Down = Farther")
                    with ui.CollapsableFrame("Lighting", collapsed=True), ui.VStack(spacing=5):
                        for group, label, maximum in (("lamp", "Inspector lights", 4), ("fill", "Scene fill", 2)):
                            with ui.HStack(height=26, spacing=5):
                                ui.Label(label, width=105)
                                toggle = ui.Button("On / Off", width=65, clicked_fn=lambda g=group: self._toggle_light(g))
                                slider = ui.FloatSlider(min=0, max=maximum, tooltip="Brightness × default; 0 = off")
                                slider.model.add_value_changed_fn(lambda model, g=group: self._light_changed(g, model.as_float))
                                self._lighting[group] = (toggle, slider)
                        ui.Button("Restore default lighting", height=25, clicked_fn=lambda: self._send("reset_lighting"))
                    with ui.CollapsableFrame("Camera & capture", collapsed=True), ui.VStack(spacing=5):
                        self._photo = ui.Button("Take photo · RT / PT", height=28, clicked_fn=lambda: self._send("take_photo"))
                        self._photo_message = ui.Label("Waiting for camera", height=32, word_wrap=True)
                        self._config_fields(ui, "Camera & capture")
                    self._config_group(ui, "Controller")
                    self._config_group(ui, "Inspection & scoring")
                    with ui.HStack(height=28, spacing=5):
                        self._hover = ui.Button("Hover", clicked_fn=self._hover_command)
                        self._abort = ui.Button("Abort", clicked_fn=self._abort_command)
                    self._message = ui.Label("", height=38, word_wrap=True)
            self.window.set_focused_changed_fn(lambda focused: None if focused else self._release())
            self.window.set_visibility_changed_fn(lambda visible: None if visible else self._release())
            # Share the existing right-hand Property area; Kit may still be creating its workspace.
            self.window.deferred_dock_in("Property", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
            self._subscription = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                self._on_frame, name="JWST flight controls")
        except BaseException:
            self.close()
            raise

    def _config_group(self, ui, name, *, expanded=False):
        """Keep common configuration in a compact group; actual validation remains in run_config."""
        with ui.CollapsableFrame(name, collapsed=not expanded), ui.VStack(spacing=4):
            if name == "Scene & mission" and self.config:
                scenes = ["simple", "jwst", "roman", "solar"]
                current = self.config["group1_scene_mode"] if self.config["scene"] == "group1" else "simple"
                ui.Label("Scene", height=20)
                widget = ui.ComboBox(scenes.index(current), *scenes, height=24)
                widget.model.add_item_changed_fn(lambda model, _: self._change_scene(
                    scenes[model.get_item_value_model().as_int]))
                self._config_widgets.append(widget)
            if name == "Controller":
                ui.Label(self.config.get("controller", "scripted").upper(), height=22)
            self._config_fields(ui, name)

    def _change_scene(self, scene):
        """Select scene-specific actuator defaults; dynamics remains available only in Solar."""
        from autonomous.environment.parameter_settings import control_space, snap_control_value
        self.config["scene"] = "simple" if scene == "simple" else "group1"
        self.config["group1_scene_mode"] = "jwst" if scene == "simple" else scene
        self.config["solar_dynamics"] = self.config.get("solar_dynamics", False) and scene == "solar"
        if scene in {"simple", "roman"}:
            self.config["inspection_target"] = "whole"
            self.config["inspection_mode"] = "total_nbv"
            self.config["capture"]["semantic_gt"] = False
            self.config['capture']['option'] = 'optionA'
            self.config["region_history_enabled"] = False
        # A scene switch applies its actuator/gain/speed bounds together, on that scene's command grid.
        for key, bounds in control_space(self.config).items():
            section = self.config[bounds["section"]]
            value = snap_control_value(key, section[key], scene=self.config["scene"])
            section[key] = min(bounds["maximum"], max(bounds["minimum"], value))
        self._reload_fields()

    def _config_fields(self, ui, group):
        """Bind native widgets to a draft only; a running flight's validated configuration never changes."""
        from interface.run_config import native_form_fields
        if not self.config:
            return
        if not hasattr(self, "_field_models"):
            self._field_models = []
        for field in native_form_fields(self.config):
            if field["group"] != group:
                continue
            path = field["path"].split(".")
            value = self.config
            for key in path:
                value = value.get(key, False) if isinstance(value, dict) else value
            if field["kind"] == "multi_choice":
                with ui.VStack(spacing=3):
                    ui.Label(field["label"], height=20)
                    for region in field["choices"]:
                        with ui.HStack(height=24):
                            widget = ui.CheckBox(width=24)
                            widget.model.set_value(region in value)
                            widget.model.add_value_changed_fn(lambda model, r=region: self._set_region(r, model.as_bool))
                            ui.Label(region.replace("_", " "))
                            self._config_widgets.append(widget)
                            self._segment_widgets.append(widget)
                            self._field_models.append((path, "region", region, widget.model))
                continue
            with ui.HStack(height=26, spacing=6):
                ui.Label(field["label"], width=190, word_wrap=True)
                kind = field["kind"]
                if kind == "choice":
                    choices = field["choices"]
                    widget = ui.ComboBox(choices.index(value), *field.get("choice_labels", list(map(str, choices))))
                    widget.model.add_item_changed_fn(lambda model, _, p=path, c=choices:
                                                     self._set_config(p, c[model.get_item_value_model().as_int]))
                else:
                    widget = {"bool": ui.CheckBox, "text": ui.StringField,
                              "int": ui.IntField, "float": ui.FloatField}[kind]()
                    widget.model.set_value(value)
                    getter = {"bool": "as_bool", "text": "as_string", "int": "as_int", "float": "as_float"}[kind]
                    widget.model.add_value_changed_fn(lambda model, p=path, g=getter:
                                                      self._set_config(p, getattr(model, g)))
                self._config_widgets.append(widget)
                if path[0].startswith("segment_"):
                    self._segment_widgets.append(widget)
                if path in (["mission", "coverage_half_angle_deg"], ["mission", "nbv_goal_tolerance_deg"]):
                    self._total_widgets.append(widget)
                self._field_models.append((path, kind, field.get("choices"), widget.model))
                if path == ["solar_dynamics"]:
                    self._solar_field = widget
                elif path == ["region_history_enabled"]:
                    self._region_history_field = widget
                elif path == ["segment_coverage_target"]:
                    self._coverage_field = widget

    def _set_config(self, path, value):
        """Update the next-flight draft in native units, preserving the common controller grid."""
        if self._syncing:
            return
        if path == ["region_history_enabled"]:
            lifecycle = self.session.state["state"] if self.session is not None else self.control.operator_status.get("state")
            if lifecycle in {"running", "paused"}:
                self._send("region_history", enabled=value)
                return
        from autonomous.environment.parameter_settings import (
            CONTROL_GRIDS, SPEED_COMMAND_NAMES, control_range, snap_control_value,
        )
        if path[-1] in CONTROL_GRIDS:
            scene = self.config["scene"]
            minimum, maximum = control_range(path[-1], scene=scene,
                                              velocity_limit_mps=self.config["mission"]["velocity_limit_mps"])
            maximum = snap_control_value(path[-1], maximum, direction="lower", scene=scene)
            value = min(maximum, max(minimum, snap_control_value(path[-1], value, scene=scene)))
        target = self.config
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        if path == ['capture', 'option']:
            self.config['capture']['semantic_gt'] = value in {'optionB', 'both'}
        if path == ["mission", "velocity_limit_mps"]:
            for name in SPEED_COMMAND_NAMES:
                maximum = snap_control_value(name, value, direction="lower", scene=self.config["scene"])
                self.config["scripted"][name] = min(self.config["scripted"][name], maximum)
        if path[-1] in CONTROL_GRIDS:
            self._reload_fields()

    def _set_region(self, region, selected):
        """Edit the component task draft; application still requires an explicit worker request."""
        if self._syncing:
            return
        regions = set(self.config["segment_regions"])
        regions.add(region) if selected else regions.discard(region)
        from autonomous.environment.segment_nbv_planner import SEGMENT_REGIONS
        self.config["segment_regions"] = [name for name in SEGMENT_REGIONS if name in regions]

    def _apply_segment_task(self):
        """Submit the same task payload as CLI and Dashboard, leaving the live state to the worker."""
        return self._send("inspection_task", mode="segment_total_nbv", regions=self.config["segment_regions"],
                          coverage_target=self.config["segment_coverage_target"])

    def _reload_fields(self):
        """Reflect scene-dependent draft values without firing a second round of edits."""
        self._syncing = True
        try:
            for path, kind, choices, model in self._field_models:
                value = self.config
                for key in path:
                    value = value[key]
                if kind == "region":
                    model.set_value(choices in value)
                elif kind == "choice":
                    model.get_item_value_model().set_value(choices.index(value))
                else:
                    model.set_value(value)
        finally:
            self._syncing = False

    def _direction_row(self, ui, controls):
        """Latch translation on click; rotation follows a held pointer and stops on release."""
        with ui.HStack(height=28, spacing=4):
            if len(controls) == 1:
                ui.Spacer()
            for label, kind, vector in controls:
                if vector is None:
                    button = ui.Button(label, clicked_fn=lambda command=kind: self._send(command))
                elif kind == "move":
                    button = ui.Button(label, tooltip="Click to keep moving; Brake stops movement",
                                       clicked_fn=lambda k=kind, v=vector: self._press(k, v))
                else:
                    button = ui.Button(label, tooltip="Hold to turn; release to stop turning",
                                       mouse_pressed_fn=lambda x, y, button, modifiers, k=kind, v=vector:
                                       self._press(k, v) if button == 0 else None,
                                       mouse_released_fn=lambda *args: self._release_turn(),
                                       mouse_hovered_fn=lambda hovered: None if hovered else self._release_turn())
                self._motion_buttons.append(button)
            if len(controls) == 1:
                ui.Spacer()

    def _rate(self, ui, label, name, initial, maximum):
        """Build a bounded rate control whose real upper limit is supplied by the worker."""
        with ui.HStack(height=24):
            ui.Label(label, width=105)
            slider = ui.FloatSlider(min=0.01, max=maximum)
            slider.model.set_value(initial)
            slider.model.add_value_changed_fn(lambda model: None if self._syncing else
                                              self._send("manual_speed", **{name: model.as_float}))
        return slider

    def _send(self, command, **parameters):
        """Publish a request and expose its rejection without hiding failures in a frame callback."""
        try:
            if command not in {"manual_input", "manual_speed", "lighting", "reset_lighting"}:
                self._release()
            FlightControl.request(self.root, command, **parameters)
            if command != "manual_input":
                name = "automatic recovery" if command == "automatic" else command.replace("_", " ")
                self._notice = "Requested " + name + (" · awaiting worker" if command in OPERATOR_COMMANDS
                                                       or command in {"inspection_task", "region_history"} else "")
                self._message.text = self._notice
            if command in {"manual", "automatic"}:
                previous_ack = self.control.operator_status.get("last_command", {}).get("id")
                self._pending_mode = (command, time.monotonic(), previous_ack)
                for button in [*self._motion_buttons, *self._mode_buttons.values()]:
                    button.enabled = False
            return True
        except (ValueError, OSError) as exc:
            self._pending_mode = None
            self._notice = str(exc)
            self._message.text = self._notice
            return False

    def _press(self, kind, vector):
        """Send immediately so a short click survives slow rendering; renew only while the panel is active."""
        state = self.control.operator_status
        if (not state.get("enabled") or not state.get("active") or self._pending_mode
                or state.get("recovery_state") in {"retreat", "return"}):
            return
        if kind == "move":
            self._move = list(vector)
        else:
            self._held = (kind, list(vector))
        self._intent_stamp = state.get("published_at")
        self._notice = "Movement requested · awaiting worker"
        self._message.text = self._notice
        self._send_motion()

    def _send_motion(self):
        """Keep one short lease for both axes; a stalled or disconnected UI cannot drive indefinitely."""
        turn = self._held[1] if self._held is not None else [0, 0, 0]
        self._last_send = time.monotonic()
        accepted = self._send("manual_input", move=self._move, turn=turn, duration_s=2.0)
        if not accepted:
            self._release(send_zero=False)
        return accepted

    def _release_turn(self):
        """Release rotation independently of a latched translation command."""
        if self._held is not None:
            self._held = None
            if not self._closed:
                self._send_motion()

    def _release(self, *, send_zero=True):
        """Clear held motion immediately and send a zero command; expiry also covers transport errors."""
        if self._held is not None or any(self._move):
            self._held = None
            self._move = [0, 0, 0]
            if not self._closed and send_zero:
                self._send("manual_input", move=[0, 0, 0], turn=[0, 0, 0])

    @staticmethod
    def _motion_text(state):
        """Show worker-confirmed axes, never the direction merely requested by a local click."""
        names = (("commanded_move", "Move", (("Forward", "Back"), ("Right", "Left"), ("Closer", "Farther"))),
                 ("commanded_turn", "Turn", (("Pitch up", "Pitch down"), ("Yaw left", "Yaw right"),
                                             ("Roll right", "Roll left"))))
        parts = []
        for key, label, axes in names:
            vector = state.get(key)
            if isinstance(vector, (list, tuple)) and len(vector) == 3:
                directions = [axes[i][0 if value > 0 else 1] for i, value in enumerate(vector) if value]
                parts.append(label + ": " + (" + ".join(directions) or "hold"))
        return " · ".join(parts) or "Motion command not recorded"

    def _toggle_light(self, group):
        current = self.control.operator_status.get("lighting", {}).get(group, {}).get("brightness", 0)
        self._send("lighting", **{group + "_brightness": 0 if current else 1})

    def _light_changed(self, group, value):
        if not self._syncing:
            self._send("lighting", **{group + "_brightness": value})

    def _hover_command(self):
        phase = self.control.operator_status.get("phase", self.control.capture_status.get("phase"))
        self._send("continue_inspection" if phase == "hover" else "hover")

    def _abort_command(self):
        phase = self.control.operator_status.get("phase", self.control.capture_status.get("phase"))
        self._send("return_to_inspect" if phase == "outer_orbit" else "abort")

    def _start_or_toggle_pause(self):
        """One lifecycle action reflects the worker state; Start never bypasses the reservation."""
        if self.session is not None and self.session.state["state"] == "idle":
            self._send("start", config=self.config)
        else:
            self._send("resume" if self.control.command() == "pause" else "pause")

    def _on_frame(self, _event):
        """Refresh authoritative state and renew motion only while this visible panel owns focus."""
        if self._closed:
            return
        state = self.control.operator_status
        lifecycle = self.session.state["state"] if self.session is not None else state.get("state")
        running = lifecycle == "running" and self.control.command() not in {"pause", "stop"}
        recovery = state.get("recovery_state", "idle")
        recovering = recovery in {"retreat", "return"}
        active = running and state.get("enabled", False) and state.get("active", False) and not recovering
        self._update_motion_lease(state, active=active, recovering=recovering)
        self._refresh_flight_controls(state, running=running, active=active, recovery=recovery)
        self._refresh_session_controls(state, lifecycle=lifecycle, recovery=recovery)
        self._refresh_capture_and_settings(state, running=running, active=active)

    def _update_motion_lease(self, state, *, active, recovering):
        """Acknowledge worker decisions and revoke or renew only this focused panel's input lease."""
        flight = state.get("last_flight_command", {})
        identity = (flight.get("id"), flight.get("queued"))
        if flight.get("command") == "inspection_task" and identity != getattr(self, "_last_task_ack", None):
            self._last_task_ack = identity
            self._notice = (flight.get("reason", "Task rejected") if not flight.get("accepted") else
                            "Task queued · waiting for command delivery" if flight.get("queued") else
                            "Total NBV applied" if flight.get("inspection_mode") == "total_nbv" else
                            f"Regional task {flight.get('inspection_task_id')} applied")
        elif flight.get("command") == "region_history" and identity != getattr(self, "_last_history_ack", None):
            self._last_history_ack = identity
            self._notice = (flight.get("reason", "Regional history request rejected") if not flight.get("accepted") else
                            "Regional history request queued" if flight.get("queued") else
                            "Regional history recording " + ("on" if state.get("region_history_enabled") else "off"))
        last = state.get("last_command", {})
        if last.get("id") and last["id"] != self._last_ack:
            self._last_ack = last["id"]
            if last.get("accepted") is False:
                self._release(send_zero=False)
                self._notice = last.get("reason", "Command rejected")
            elif not self._pending_mode:
                self._notice = ""
        if self._pending_mode:
            command, requested_at, previous_ack = self._pending_mode
            confirmed = state.get("active") if command == "manual" else recovering or not state.get("active")
            if confirmed or last.get("command") == command and last.get("id") != previous_ack:
                self._pending_mode = None
                if last.get("accepted") is not False:
                    self._notice = ""
            elif time.monotonic() - requested_at > 5:
                self._pending_mode = None
                self._notice = "Worker has not confirmed the mode request. Check status and retry."
        if active and state.get("input_state") == "expired" and state.get("published_at") != self._intent_stamp:
            self._release(send_zero=False)
            self._notice = "Input expired · stopped. Click a direction to continue."
        if not active:
            self._release(send_zero=False)
        elif not self.window.visible or not self.window.focused:
            self._release()
        if (self._held is not None or any(self._move)) and time.monotonic() - self._last_send >= 0.1:
            self._send_motion()

    def _refresh_flight_controls(self, state, *, running, active, recovery):
        """Display confirmed movement, counters and maneuver availability without issuing flight commands."""
        recovering = recovery in {"retreat", "return"}
        phase = state.get("phase", self.control.capture_status.get("phase", "starting"))
        mode = ("Recovery · " + ("retreating" if recovery == "retreat" else "returning") if recovering else
                "Recovery failed" if recovery == "failed" else "Manual control" if state.get("active") else "Automatic")
        if self.control.command() == "pause":
            mode += " · Paused"
        self._status.text = mode + " · " + phase
        if state.get("inspection_mode") == "segment_total_nbv":
            progress = state.get("region_visit_status", "pending")
            if progress == "finishing":
                progress = "Moving to final component view"
            self._status.text += f" · {state.get('active_region') or 'Selecting region'} · {progress}"
        if state.get("safety_failed"):
            self._status.text += " · Safety failed"
        if recovery == "failed":
            self._motion_status.text = state.get("recovery_failure") or "Recovery could not complete"
        elif state.get("active"):
            self._motion_status.text = self._motion_text(state)
        else:
            self._motion_status.text = ("Recovery completed" if recovery == "completed"
                                        else "Click to move · Brake to hold · hold to turn")
        turn = self._held[1] if self._held else [0, 0, 0]
        motion_confirmed = state.get("commanded_move") == self._move and state.get("commanded_turn") == turn
        if self._notice == "Movement requested · awaiting worker" and motion_confirmed:
            self._notice = ""
        counts = [state.get(name) for name in ("automatic_steps", "manual_steps", "step")]
        budget = self.config.get("episode_length_steps", "—")
        automatic, manual, total = [value if value is not None else "—" for value in counts]
        self._message.text = f"Auto {automatic}/{budget} · Manual {manual} · Total {total}"
        if isinstance(counts[2], (int, float)) and isinstance(state.get("dt_s"), (int, float)):
            self._message.text += f" · {counts[2] * state['dt_s']:.1f} s actual"
        self._message.tooltip = self._message.text
        if self._notice:
            self._message.text = self._notice + "\n" + self._message.text
        for button in self._motion_buttons:
            button.enabled = active and not self._pending_mode
        self._mode_buttons["manual"].enabled = (running and state.get("enabled", False) and not active
                                                and not recovering and not self._pending_mode and phase in {"approach", "hold", "inspect"})
        self._mode_buttons["automatic"].enabled = active and not self._pending_mode
        self._hover.text = "Continue inspection" if phase == "hover" else "Hover"
        self._hover.enabled = (running and not recovering and phase in {"inspect", "hover"}
                               and ("continue_inspection" if phase == "hover" else "hover") not in self._unsupported)
        if (state.get("inspection_mode") == "segment_total_nbv"
                and state.get("inspection_task_status") == "completed" and phase == "hover"):
            self._hover.enabled = False
        self._abort.text = "Return to inspect" if phase == "outer_orbit" else "Abort"
        self._abort.enabled = (running and not recovering and phase in {"inspect", "hover", "outer_orbit"}
                               and ("return_to_inspect" if phase == "outer_orbit" else "abort") not in self._unsupported)

    def _refresh_session_controls(self, state, *, lifecycle, recovery):
        """Reflect the shared session reservation and lock next-flight settings until the current flight ends."""
        idle = self.session is not None and self.session.state["state"] == "idle"
        starting = self.session is not None and (self.session.state["state"] == "starting"
                                                or (self.session.directory / "start_request.json").exists())
        self._pause.text = "Start run" if idle else "Starting…" if starting else "Resume" if self.control.command() == "pause" else "Pause"
        self._pause.enabled = lifecycle in {"running", "paused", "idle"} and not starting
        self._stop.enabled = lifecycle in {"running", "paused"}
        self._close.enabled = self.session is not None
        if idle:
            outcome = " · Recovery failed" if recovery == "failed" else ""
            self._status.text = "Ready · previous flight saved" + outcome
            if state.get("safety_failed"):
                self._status.text += " · Safety failed"
        for widget in self._config_widgets:
            widget.enabled = idle and self.config.get("controller") == "scripted"
        commands = available_flight_commands(
            {"state": lifecycle, "latest": {**state, "control_mode": "manual" if state.get("active") else "automatic"}},
            operator=state, lifecycle_command=self.control.command(), config=self.config,
        )
        can_apply = "inspection_task" in commands
        for widget in getattr(self, "_segment_widgets", []):
            widget.enabled = can_apply or (idle and self.config.get("inspection_mode") == "segment_total_nbv")
        if hasattr(self, "_coverage_field") and self.config.get("controller") == "bc":
            self._coverage_field.enabled = False
        for widget in getattr(self, "_total_widgets", []):
            widget.enabled = idle and self.config.get("inspection_mode") == "total_nbv"
        if hasattr(self, "_apply_task"):
            self._apply_task.enabled = can_apply
            self._apply_task.text = "Start regional inspection · from 0%"
        if hasattr(self, "_resume_total"):
            self._resume_total.enabled = can_apply and state.get("inspection_mode") == "segment_total_nbv"
        if hasattr(self, "_region_history_field"):
            supported = (self.config.get("controller") == "scripted" and self.config.get("scene") == "group1"
                         and self.config.get("group1_scene_mode") in {"jwst", "solar"})
            self._region_history_field.enabled = (idle and supported) or "region_history" in commands
            if not idle:
                self._syncing = True
                try:
                    # A BC flight publishes no operator status; its history setting is fixed at launch.
                    self._region_history_field.model.set_value(
                        state.get("region_history_enabled", self.config.get("region_history_enabled")) is True)
                finally:
                    self._syncing = False
        if hasattr(self, "_solar_field"):
            self._solar_field.enabled = idle and self.config.get("controller") == "scripted" and (
                self.config.get("scene") == "group1" and self.config.get("group1_scene_mode") == "solar")

    def _refresh_capture_and_settings(self, state, *, running, active):
        """Show photo progress and synchronize worker-owned speed/light values without echoing UI edits."""
        photo = getattr(self.control, "capture_status", {})
        pending = photo.get("busy") or (self.root / "photo_request.json").exists()
        self._photo.enabled = bool(running and photo.get("available") and not pending)
        self._photo.text = "Capturing…" if pending else "Take photo · RT / PT"
        saved = photo.get("last_photo", {}).get("capture_id")
        self._photo_message.text = ("Capturing RT / PT…" if pending else photo.get("error")
                                    or ("Saved: " + saved if saved else photo.get("reason", "")))
        self._syncing = True
        try:
            for slider, name, limit in ((self._speed, "speed_mps", "max_speed_mps"),
                                         (self._turn, "turn_degps", "max_turn_degps")):
                slider.enabled = active and not self._pending_mode
                slider.max = state.get(limit, slider.max)
                slider.model.set_value(state.get(name, slider.model.as_float))
            for group, (toggle, slider) in self._lighting.items():
                light = state.get("lighting", {}).get(group, {})
                toggle.enabled = slider.enabled = running and light.get("available", False)
                if light.get("brightness") is not None:
                    slider.model.set_value(light["brightness"])
        finally:
            self._syncing = False

    def close(self):
        """Revoke input, release frame callbacks and destroy the window before closing the simulator."""
        self._release()
        self._closed = True
        if self._subscription is not None:
            self._subscription.unsubscribe()
            self._subscription = None
        if self.window is not None:
            self.window.destroy()
            self.window = None
