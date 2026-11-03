"""Native UI callback wiring with a Kit protocol double; actual rendering needs an Isaac session."""
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from interface.flight_control import FlightControl
from interface.isaac.isaac_flight_controls import IsaacFlightControls


class Model:
    def __init__(self): self.as_float, self.callbacks = 0., []
    def set_value(self, value):
        self.as_float = value
        for callback in self.callbacks: callback(self)
    def add_value_changed_fn(self, callback): self.callbacks.append(callback)
    def get_item_value_model(self): return self
    def add_item_changed_fn(self, callback): self.callbacks.append(lambda model: callback(model, None))
    @property
    def as_int(self): return int(self.as_float)
    @property
    def as_bool(self): return bool(self.as_float)
    @property
    def as_string(self): return str(self.as_float)


class Widget:
    def __init__(self, text="", *items, **kwargs):
        self.text, self.model, self.enabled = text, Model(), True
        self.visible = self.focused = True
        self.max, self.destroyed = kwargs.get("max", 1), False
        self.callbacks = kwargs
        if items: self.model.set_value(text)
    @property
    def frame(self): return self
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def set_focused_changed_fn(self, callback): self.focus_callback = callback
    def set_visibility_changed_fn(self, callback): self.visibility_callback = callback
    def deferred_dock_in(self, target, policy): self.dock_target, self.dock_policy = target, policy
    def destroy(self): self.destroyed = True


def install_kit(monkeypatch):
    """Register the omni.ui/omni.kit protocol doubles; returns the unsubscribe record of the frame stream."""
    ui, omni, kit, app = (ModuleType(name) for name in ("omni.ui", "omni", "omni.kit", "omni.kit.app"))
    for name in ("Window", "ScrollingFrame", "VStack", "HStack", "Button", "Label", "Spacer", "FloatSlider",
                 "CollapsableFrame", "ComboBox", "IntField", "FloatField", "StringField", "CheckBox"):
        setattr(ui, name, Widget)
    ui.DockPolicy = SimpleNamespace(CURRENT_WINDOW_IS_ACTIVE="current")
    unsubscribed = []
    stream = SimpleNamespace(create_subscription_to_pop=lambda *a, **k:
                             SimpleNamespace(unsubscribe=lambda: unsubscribed.append(True)))
    app.get_app = lambda: SimpleNamespace(get_update_event_stream=lambda: stream)
    omni.ui, omni.kit, kit.app = ui, kit, app
    for module in (ui, omni, kit, app): monkeypatch.setitem(sys.modules, module.__name__, module)
    return unsubscribed


def capability_model(directory, *, maneuvers, region_checks=()):
    """A saved BC model's capability records: Stage 5 families and post-publication region checks."""
    from autonomous.evaluation.artifact_io import atomic_json

    atomic_json(directory / "training_report.json", {"capabilities": {
        "nominal": True, "hover": maneuvers, "abort_return": maneuvers, "viewpoint": bool(region_checks)}})
    atomic_json(directory / "model_info.json", {"validations": {
        name: {"process": {"status": "qualified"}} for name in region_checks}})
    atomic_json(directory / "learning_context.json", {})
    return directory / "policy.pt"


@pytest.mark.parametrize("trained", [False, True])
def test_bc_panel_keeps_maneuvers_of_any_model_and_shows_launch_history(monkeypatch, tmp_path, trained):
    from interface.run_config import defaults

    install_kit(monkeypatch)
    control = FlightControl(tmp_path / "flight")
    control.capture_status = {"phase": "inspect"}       # a BC worker publishes no operator status
    config = {**defaults(), "controller": "bc", "region_history_enabled": True, "segment_coverage_target": .8,
              "checkpoint": str(capability_model(tmp_path / "model", maneuvers=trained))}
    session = SimpleNamespace(state={"state": "running"}, directory=tmp_path / "session")
    panel = IsaacFlightControls(control, config=config, session=session)
    try:
        panel._on_frame(None)
        assert panel._hover.enabled and panel._abort.enabled        # whether or not the model passed them
        assert panel._region_history_field.model.as_bool and not panel._region_history_field.enabled
        # BC component tasks always send the checked 95% target; its field never opens for editing.
        assert panel.config["segment_coverage_target"] == .95 and not panel._coverage_field.enabled
    finally:
        panel.close()
        control.close()


def test_panel_builds_for_every_group1_scene_mode(monkeypatch, tmp_path):
    """A scripted flight with a viewport builds the panel from its run config, so every mode must be listed there."""
    from interface.group1.group1_adapter import GROUP1_SCENE_MODES
    from interface.run_config import defaults, validate_config

    install_kit(monkeypatch)
    for mode in GROUP1_SCENE_MODES:
        control = FlightControl(tmp_path / mode)
        panel = IsaacFlightControls(control, config=validate_config({**defaults(), "scene": "group1",
                                                                     "group1_scene_mode": mode}))
        try:
            panel._on_frame(None)
            panel._change_scene(mode)
            assert validate_config(panel.config)["group1_scene_mode"] == mode
        finally:
            panel.close()
            control.close()


@pytest.mark.parametrize("scenario", ["normal", "close_up", "manual", "unsupported", "empty_permissions", "history_only",
                                      "bc_unchecked", "bc_launch_only", "bc_region_checked"])
def test_native_region_controls_follow_worker_permissions_without_loading_geometry(scenario, tmp_path):
    from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
    from autonomous.environment.inspection_environment import InspectionEnvironment
    from interface.run_config import defaults

    core = InspectionEnvironment(FreeFlyerConfig(), regional_geometry_factory=lambda: pytest.fail("eager geometry"))
    core.reset(seed=1)
    core._phase[:] = MissionPhase.HOVER if scenario == "close_up" else MissionPhase.INSPECT
    core._close_up_active[:] = scenario == "close_up"
    core.set_manual_control(scenario == "manual")
    state = {**core.flight_state(), "active": scenario == "manual"}
    assert "control_mode" not in state, "The native worker reports ownership with active"
    if scenario == "empty_permissions":
        state["available_commands"] = []
    if scenario == "history_only":
        state["available_commands"] = [command for command in state["available_commands"] if command == "region_history"]
    panel = object.__new__(IsaacFlightControls)
    panel.session, panel.config = None, defaults()
    if scenario == "unsupported":
        panel.config["scene"] = "simple"
    if scenario.startswith("bc_"):
        # A BC model's capability records never close the in-flight component commands.
        checks = {"bc_unchecked": (), "bc_launch_only": ("region_static",),
                  "bc_region_checked": ("region_static", "region_dynamic")}[scenario]
        panel.config.update(controller="bc", checkpoint=str(capability_model(
            tmp_path / "model", maneuvers=True, region_checks=checks)))
    panel.control = SimpleNamespace(command=lambda: "resume")
    panel._config_widgets = panel._segment_widgets = panel._total_widgets = []
    panel._pause, panel._stop, panel._close = Widget(), Widget(), Widget()
    panel._apply_task, panel._resume_total, panel._region_history_field = Widget(), Widget(), Widget()
    panel._refresh_session_controls(state, lifecycle="running", recovery="idle")
    opened = scenario in {"normal", "bc_unchecked", "bc_launch_only", "bc_region_checked"}
    assert panel._apply_task.enabled is opened
    assert panel._region_history_field.enabled is (opened or scenario == "history_only")
    assert not panel._region_history_field.model.as_bool
    assert core.regional.observer is None and core.segment_planner is None


def test_panel_press_release_focus_loss_and_teardown(monkeypatch, tmp_path):
    import interface.isaac.isaac_flight_controls as panel_module
    now = [100.]
    monkeypatch.setattr(panel_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    unsubscribed = install_kit(monkeypatch)
    control = FlightControl(tmp_path)
    control.publish_operator({"enabled": True, "state": "running", "active": True, "session": "abc",
                             "episode_id": 1, "phase": "inspect", "speed_mps": .1, "turn_degps": 2,
                             "max_speed_mps": .4, "max_turn_degps": 8}, force=True)
    from interface.run_config import defaults, validate_config
    initial = {**defaults(), "segment_regions": None, "segment_coverage_target": "inactive-old-value"}
    panel = IsaacFlightControls(control, config=initial)
    assert initial["segment_regions"] is None, "Native task drafts must not rewrite the caller's config"
    assert panel.config["segment_regions"] and panel.config["segment_coverage_target"] == .95
    window = panel.window
    try:
        panel._on_frame(None)
        assert len(panel._field_models) > 30 and all(not widget.enabled for widget in panel._config_widgets)
        option = next(model for keys, _, _, model in panel._field_models if keys == ['capture', 'option'])
        for index, expected in enumerate(('optionA', 'optionB', 'both')):
            option.set_value(index)
            assert validate_config(panel.config)['capture']['option'] == expected
            assert panel.config['capture']['semantic_gt'] is (index > 0)
        option.set_value(0)
        panel._change_scene("solar")
        solar = next(model for keys, _, _, model in panel._field_models if keys == ["solar_dynamics"])
        solar.set_value(True)
        assert validate_config(panel.config)["solar_dynamics"]
        panel._change_scene("jwst")
        assert not validate_config(panel.config)["solar_dynamics"]
        speed = next(model for keys, _, _, model in panel._field_models if keys == ["mission", "velocity_limit_mps"])
        speed.set_value(.55)
        assert all(panel.config['scripted'][name] <= .5
                   for name in ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps'))
        assert validate_config(panel.config)['mission']['velocity_limit_mps'] == .55
        orbit = next(model for keys, _, _, model in panel._field_models if keys == ["scripted", "orbit_speed_mps"])
        orbit.set_value(.8)
        assert orbit.as_float == panel.config['scripted']['orbit_speed_mps'] == .5
        orbit.set_value(.1)
        assert orbit.as_float == panel.config['scripted']['orbit_speed_mps'] == .4
        panel._change_scene('simple')
        orbit.set_value(.05)
        assert panel.config['scripted']['orbit_speed_mps'] == .05
        panel._change_scene('jwst')
        assert orbit.as_float == panel.config['scripted']['orbit_speed_mps'] == .4
        assert validate_config(panel.config)['scene'] == 'group1'
        panel.config = validate_config({'schema': 'jwst-run-config-v7'})
        panel._reload_fields()
        speed.set_value(.55)
        assert [panel.config['scripted'][name] for name in
                ('approach_speed_mps', 'orbit_speed_mps', 'abort_speed_mps')] == [.5, .45, .5]
        orbit.set_value(.8)
        assert orbit.as_float == panel.config['scripted']['orbit_speed_mps'] == .5
        forward = next(button for button in panel._motion_buttons if button.text == "\u2191 Forward")
        forward.callbacks["clicked_fn"]()
        panel._on_frame(None)
        held = json.loads((tmp_path / "manual_input.json").read_text())
        assert held["parameters"]["move"] == [1, 0, 0]
        assert "mouse_released_fn" not in forward.callbacks
        panel._press("turn", (0, 1, 0))
        panel._release_turn()
        command = json.loads((tmp_path / "manual_input.json").read_text())["parameters"]
        assert command["move"] == [1, 0, 0] and command["turn"] == [0, 0, 0]
        panel._press("turn", (0, 1, 0))
        panel._on_frame(None)
        window.focus_callback(False)
        assert panel._held is None
        panel._press("move", (1, 0, 0))
        now[0] += 6
        panel._on_frame(None)
        assert panel._move == [1, 0, 0]  # A move click stays active until Brake or focus loss.
        panel._send("brake")
        assert panel._move == [0, 0, 0] and panel._held is None
        assert panel._speed.max == .4 and panel._hover.enabled
        assert not panel._mode_buttons["manual"].enabled
        assert any(button.text == "⇧ Up · Closer" for button in panel._motion_buttons)
        assert any(button.text == "⇩ Down · Farther" for button in panel._motion_buttons)
        live = {**control.operator_status, "commanded_move": [0, 0, 1], "commanded_turn": [0, 0, 0],
                "input_state": "latched", "step": 1500, "manual_steps": 800, "automatic_steps": 700,
                "dt_s": .1, "recovery_state": "idle"}
        control.publish_operator(live, force=True)
        panel._on_frame(None)
        assert "Move: Closer" in panel._motion_status.text
        assert "Auto 700/8000 · Manual 800 · Total 1500 · 150.0 s actual" in panel._message.text
        panel._press("move", (1, 0, 0))
        control.publish_operator({**live, "last_command": {"id": "reject", "accepted": False,
                                                          "command": "manual_input", "reason": "Session expired"}}, force=True)
        panel._on_frame(None)
        assert panel._move == [0, 0, 0] and "Session expired" in panel._message.text
        panel._press("move", (1, 0, 0))
        control.publish_operator({**live, "input_state": "expired", "commanded_move": [0, 0, 0]}, force=True)
        held_before = (tmp_path / "manual_input.json").read_bytes()
        now[0] += .2
        panel._on_frame(None)
        assert panel._move == [0, 0, 0] and "Input expired" in panel._message.text
        assert (tmp_path / "manual_input.json").read_bytes() == held_before, "Expired input must not renew itself"
        panel._press("move", (1, 0, 0))
        panel._on_frame(None)
        assert panel._move == [1, 0, 0], "A fresh click may replace the previous expired command"
        assert panel._send("automatic")
        assert all(not button.enabled for button in panel._mode_buttons.values())
        assert "Requested automatic recovery" in panel._message.text
        for recovery in ("retreat", "return"):
            control.publish_operator({**live, "active": False, "recovery_state": recovery,
                                      "safety_failed": True}, force=True)
            panel._on_frame(None)
            assert panel._move == [0, 0, 0]
            assert not any(button.enabled for button in panel._motion_buttons)
            assert not any(button.enabled for button in panel._mode_buttons.values())
            assert panel._pause.enabled and panel._stop.enabled
            assert not panel._hover.enabled and not panel._abort.enabled
            assert "Recovery" in panel._status.text and "Safety failed" in panel._status.text
        control.publish_operator({**live, "active": False, "recovery_state": "completed", "safety_failed": True}, force=True)
        panel._on_frame(None)
        assert "Recovery completed" in panel._motion_status.text and "Safety failed" in panel._status.text
        assert panel._mode_buttons["manual"].enabled
        control.publish_operator({**live, "active": False, "recovery_state": "failed",
                                  "recovery_failure": "Return timed out"}, force=True)
        panel._on_frame(None)
        assert "Recovery failed" in panel._status.text and panel._motion_status.text == "Return timed out"
        control.publish_operator({**live, "enabled": False, "active": False, "state": "completed",
                                  "recovery_state": "failed", "safety_failed": True,
                                  "recovery_failure": "Return timed out"}, force=True)
        panel._on_frame(None)
        assert "Recovery failed" in panel._status.text and "Safety failed" in panel._status.text
        assert panel._motion_status.text == "Return timed out"
        assert not any(button.enabled for button in panel._mode_buttons.values())
        # Task form edits are a draft; both live actions use the same durable inspection_task protocol.
        region_state = {**live, "active": False, "inspection_mode": "total_nbv",
                        "region_inspection_available": True, "recovery_state": "idle", "control_mode": "automatic",
                        "close_up_active": False, "propellant_reserve_active": False}
        control.publish_operator(region_state, force=True)
        from autonomous.evaluation.artifact_io import atomic_json
        atomic_json(tmp_path / "status.json", {"state": "running", "latest": region_state})
        panel._on_frame(None)
        assert panel._apply_task.enabled and not panel._resume_total.enabled
        assert panel._region_history_field.enabled and not panel._region_history_field.model.as_bool
        assert all(widget.enabled for widget in panel._segment_widgets)
        assert not (tmp_path / "control.json").exists()
        panel._set_region("bus", False)
        assert not (tmp_path / "control.json").exists()
        panel._apply_task.callbacks["clicked_fn"]()
        requested = json.loads((tmp_path / "control.json").read_text())["flight_request"]
        assert requested["parameters"]["mode"] == "segment_total_nbv"
        assert "bus" not in requested["parameters"]["regions"]
        region_state.update(inspection_mode="segment_total_nbv", phase="hover", inspection_task_status="completed")
        control.publish_operator(region_state, force=True)
        atomic_json(tmp_path / "status.json", {"state": "running", "latest": region_state})
        panel._on_frame(None)
        assert panel._apply_task.enabled and panel._resume_total.enabled
        assert not panel._hover.enabled
        panel._resume_total.callbacks["clicked_fn"]()
        assert json.loads((tmp_path / "control.json").read_text())["flight_request"]["parameters"] == {
            "mode": "total_nbv",
        }
        region_state.update(inspection_mode="total_nbv")
        control.publish_operator(region_state, force=True)
        panel._on_frame(None)
        assert panel._hover.enabled, "A completed regional history cannot block Total's manual Hover resume"
        panel._region_history_field.model.set_value(True)
        history_request = json.loads((tmp_path / "control.json").read_text())["flight_request"]
        assert history_request["command"] == "region_history" and history_request["parameters"] == {"enabled": True}
        assert panel.config["region_history_enabled"] is False, "Runtime history does not rewrite next-flight draft"
        region_state.update(region_history_enabled=True, last_flight_command={
            "command": "region_history", "id": history_request["id"], "accepted": True})
        control.publish_operator(region_state, force=True)
        before_refresh = (tmp_path / "control.json").read_bytes()
        panel._on_frame(None)
        assert panel._region_history_field.model.as_bool
        assert (tmp_path / "control.json").read_bytes() == before_refresh, "Worker-state refresh never echoes commands"
        panel._region_history_field.model.set_value(False)
        assert json.loads((tmp_path / "control.json").read_text())["flight_request"]["parameters"] == {"enabled": False}
        FlightControl.request(tmp_path, "pause")
        panel._on_frame(None)
        assert not panel._apply_task.enabled and not panel._resume_total.enabled
        assert not panel._region_history_field.enabled
        FlightControl.request(tmp_path, "resume")
        control.publish_operator(live, force=True)
        control.publish_capture(force=True, state="running", available=True, episode_id=1)
        panel._on_frame(None)
        assert panel._photo.enabled
        panel._photo.callbacks["clicked_fn"]()
        panel._on_frame(None)
        assert not panel._photo.enabled and panel._photo.text == "Capturing\u2026"
        assert control.consume_photo_request(1) is not None
        control.finish_photo(error="test capture failed")
        panel._on_frame(None)
        assert panel._photo.enabled and panel._photo_message.text == "test capture failed"
    finally:
        panel.close()
        control.close()
    assert unsubscribed == [True] and window.destroyed


def test_runtime_factory_uses_one_scripted_controller_with_optional_native_ui(monkeypatch):
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.environment.definitions import FreeFlyerConfig
    from interface.isaac.isaac_simulation_adapter import _create_manual_controls
    import interface.isaac.isaac_flight_controls as panel_module

    for policy, automated in (("bc", False), ("ppo", False), ("scripted", True)):
        assert _create_manual_controls(SimpleNamespace(controller=policy), None, None, None, None,
                                       automated=automated) == (None, None, None)
    # Gate jobs cannot enter manual recovery or turn a bounded assessment into an open-ended flight.
    assert _create_manual_controls(SimpleNamespace(controller="scripted", require_green=True),
                                   None, None, None, object(), automated=False) == (None, None, None)
    lamp = SimpleNamespace(status=lambda: {"lamp": {"available": True}})
    panel = object()
    monkeypatch.setattr(panel_module, "IsaacFlightControls", lambda control, **kwargs: panel)
    environment = SimpleNamespace(mission_cfg=FreeFlyerConfig(), inspection_lighting=lamp,
                                  enable_interactive_recovery=lambda: None)
    controller = ScriptedFlightController(environment.mission_cfg)
    for viewport, visualizer, expected in ((None, [], None), (object(), ["kit"], panel)):
        args = SimpleNamespace(controller="scripted", visualizer=visualizer, runtime_metadata={}, resolved_run_config={},
                               scene_metadata={"inspector_prim": "/Inspector"})
        manual, lights, window = _create_manual_controls(args, environment, controller, SimpleNamespace(session=None), viewport, automated=False)
        assert manual.mission_cfg is environment.mission_cfg and lights is lamp and window is expected
        assert args.runtime_metadata["manual_controls"]["lighting"] == lamp.status()
