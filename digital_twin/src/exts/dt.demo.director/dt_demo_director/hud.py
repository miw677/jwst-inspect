"""On-screen telemetry and control panel for the demo director, built with omni.ui; every number comes from the director's validated tables.

The panel is a docked, scrolling column of collapsable sections (Clock, Transport, Cameras, View, Dynamics, Telemetry,
Provenance) whose buttons wrap in a grid, so it fits a 1080p stream and a small laptop window alike. Buttons that
cannot apply to the open stage are disabled with the reason in their tooltip instead of raising when pressed.
"""
from __future__ import annotations

import os
import time

import omni.ui as ui

from . import director as director_module

TELEMETRY_ROWS = (
    ("sun_distance_km", "Sun distance", "{:,.0f} km"),
    ("sun_speed_km_s", "Heliocentric speed", "{:.3f} km/s"),
    ("earth_distance_km", "Earth distance", "{:,.0f} km"),
    ("earth_speed_km_s", "Geocentric speed", "{:.3f} km/s"),
    ("moon_distance_km", "Moon distance", "{:,.0f} km"),
    ("l2_distance_km", "Distance to L2 marker (approx.)", "{:,.0f} km"),
    ("rot_speed_km_s", "Rotating-frame speed", "{:.4f} km/s"),
    ("sun_sc_earth_angle_deg", "Sun - spacecraft - Earth angle", "{:.2f} deg"),
    ("shield_normal_sun_angle_deg", "Sunward axis to Sun", "{:.2f} deg"),
    ("boresight_elongation_deg", "Boresight solar elongation", "{:.2f} deg"),
    ("a_sun_m_s2", "Solar gravity", "{:.3e} m/s^2"),
    ("a_earth_m_s2", "Earth gravity", "{:.3e} m/s^2"),
    ("a_moon_m_s2", "Lunar gravity", "{:.3e} m/s^2"),
    ("a_total_m_s2", "Total gravity", "{:.3e} m/s^2"),
    ("srp_modeled_m_s2", "Radiation pressure (modelled)", "{:.2e} m/s^2"),
    ("irradiance_w_m2", "Solar irradiance", "{:.1f} W/m^2"),
    ("sun_angular_diameter_deg", "Sun angular diameter", "{:.4f} deg"),
)


def knob(name: str, default: str) -> str:
    return os.environ.get(name, default)


class DemoHud:
    """A dockable window with the mission clock, the transport, the presets, the view and dynamics controls, and the telemetry block."""

    def __init__(self, director: director_module.Director, refresh_s: float) -> None:
        self.director = director
        self.refresh_s = refresh_s
        self._last = 0.0
        self.font = int(knob("DT_DEMO_HUD_FONT_PX", "13"))
        self.button_h = int(knob("DT_DEMO_HUD_BUTTON_PX", "24"))
        self.button_w = int(knob("DT_DEMO_HUD_BUTTON_W_PX", "118"))
        width = int(knob("DT_DEMO_HUD_WIDTH", "420"))
        height = int(knob("DT_DEMO_HUD_HEIGHT", "900"))
        self.window = ui.Window("Demo Director", width=width, height=height, dockPreference=ui.DockPreference.RIGHT_BOTTOM)
        # docked as a tab of the Property panel by default so the viewport stays clear and stays the active tab of its
        # own dock node (docking into "Viewport" hid the viewport behind this panel and the app waited for a viewport
        # handle forever, measured 2026-09-17); DT_DEMO_HUD_DOCK names another window or "none" to float at DT_DEMO_HUD_X/Y
        dock_target = knob("DT_DEMO_HUD_DOCK", "Property")
        if dock_target.lower() == "none" or (knob("DT_DEMO_HUD_X", "") and knob("DT_DEMO_HUD_Y", "")):
            self.window.position_x = int(knob("DT_DEMO_HUD_X", "1385"))
            self.window.position_y = int(knob("DT_DEMO_HUD_Y", "40"))
        else:
            try:
                self.window.deferred_dock_in(dock_target, ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
            except Exception:  # noqa: BLE001 - docking is a convenience; a floating panel is still a panel
                pass
        self._labels: dict[str, ui.Label] = {}
        self._buttons: dict[str, ui.Button] = {}
        self._build()

    # ------------------------------------------------------------------ widgets
    def _button(self, text: str, fn, key: str | None = None, tooltip: str = "") -> ui.Button:
        def _click():
            try:
                fn()
            except Exception as exc:  # the panel shows refusals; it never swallows them
                self.director.last_error = f"{type(exc).__name__}: {exc}"
        button = ui.Button(text, clicked_fn=_click, height=self.button_h, width=self.button_w, tooltip=tooltip, style={"font_size": self.font})
        if key:
            self._buttons[key] = button
        return button

    def _grid(self):
        # a VGrid with a fixed column width wraps buttons to however many columns the window affords
        return ui.VGrid(column_width=self.button_w + 4, row_height=self.button_h + 4)

    def _section(self, title: str, collapsed: bool = False):
        return ui.CollapsableFrame(title, collapsed=collapsed, height=0, style={"font_size": self.font + 1})

    def _label(self, key: str, size: int | None = None, color: int | None = None) -> ui.Label:
        style = {"font_size": size or self.font}
        if color is not None:
            style["color"] = color
        label = ui.Label("", word_wrap=True, style=style)
        self._labels[key] = label
        return label

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        d = self.director
        with self.window.frame, ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF), ui.VStack(spacing=4):
            self._label("header", self.font + 1)
            with self._section("Clock"):
                with ui.VStack(spacing=2):
                    self._label("clock", self.font + 5)
                    self._label("mode")
                    self._label("status")
            with self._section("Transport"):
                with ui.VStack(spacing=2):
                    with self._grid():
                        self._button("reset (day 1, Sun)", lambda: d.transport("reset"), "reset", "coverage start, paused, Sun-centred overview, sunward exposure")
                        self._button("|<  stop", lambda: d.transport("stop"), tooltip="coverage start, paused, camera unchanged")
                        self._button("<< reverse", lambda: d.transport("reverse"))
                        self._button("< step", lambda: d.transport("step_back"), tooltip="one source sample back")
                        self._button("pause", lambda: d.transport("pause"))
                        self._button("step >", lambda: d.transport("step_forward"), tooltip="one source sample forward")
                        self._button("play >>", lambda: d.transport("play"))
                        self._button("hold epoch", lambda: d.transport("hold"), "hold", "freeze mission time while the camera keeps moving")
                    ui.Label("rate", style={"font_size": self.font})
                    with self._grid():
                        for key, (_, label) in director_module.RATE_PRESETS.items():
                            self._button(label.split(" (")[0], lambda k=key: d.transport("rate", rate_key=k), f"rate:{key}", label)
            with self._section("Cameras"):
                with ui.VStack(spacing=2):
                    ui.Label("Sun-centred and L2 framings (fly)", style={"font_size": self.font})
                    with self._grid():
                        for name in director_module.GEOMETRY.OVERVIEW_PRESETS:
                            self._button(name.replace("_", " "), lambda n=name: d.set_preset(n), f"preset:{name}")
                    ui.Label("spacecraft framings (fly)", style={"font_size": self.font})
                    with self._grid():
                        for name in director_module.GEOMETRY.CLOSE_PRESETS:
                            self._button(name.replace("_", " "), lambda n=name: d.set_preset(n), f"preset:{name}")
                    ui.Label("focus", style={"font_size": self.font})
                    with self._grid():
                        for name in ("JWST", "Roman", "Sun", "Earth", "Moon"):
                            self._button(f"focus {name}", lambda n=name: d.focus_craft(n), f"focus:{name}")
            with self._section("View"):
                with ui.VStack(spacing=2):
                    with self._grid():
                        self._button("grid on", lambda: d.set_viewport_options(grid=True), "grid_on", "ecliptic reference grid and the viewport grid")
                        self._button("grid off", lambda: d.set_viewport_options(grid=False), "grid_off")
                        self._button("gizmos on", lambda: d.set_viewport_options(gizmos=True), tooltip="camera and light gizmos as the editor shows them")
                        self._button("gizmos off", lambda: d.set_viewport_options(gizmos=False))
                        self._button("camera hold", lambda: self._toggle_hold(), "camera_hold", "freeze the camera where it is; markers and paths keep updating")
                    ui.Label("exposure", style={"font_size": self.font})
                    with self._grid():
                        for name in director_module.Director.EXPOSURE_PRESETS:
                            self._button(name.replace("_", " "), lambda n=name: d.set_exposure(n), f"exposure:{name}", director_module.Director.EXPOSURE_PRESETS[name]["note"])
                    ui.Label("renderer", style={"font_size": self.font})
                    with self._grid():
                        self._button("RTX real-time", lambda: d.set_renderer("rtx_realtime"), "renderer:rtx_realtime", "rasterised RTX Real-Time")
                        self._button("RTX path traced", lambda: d.set_renderer("rtx_pathtracing"), "renderer:rtx_pathtracing", "RTX Path Tracing (interactive)")
            with self._section("Dynamics"):
                with ui.VStack(spacing=2):
                    self._label("dynamics")
                    with self._grid():
                        self._button("dynamics on", lambda: d.dynamics_command({"enable": True}), "dynamics_on", "forward N-body + radiation pressure integration from the Horizons state at this epoch")
                        self._button("dynamics off", lambda: d.dynamics_command({"enable": False}), "dynamics_off", "back to the Horizons replay")
                        self._button("reseed", lambda: d.dynamics_command({"reseed": True}), "dynamics_reseed", "restart the integration from the Horizons state at the current epoch")
                        self._button("inspect", lambda: d.inspect_command({"action": "open"}), "inspect", "physics inspector, PhysX debug, semantics editor, script editor, synthetic data recorder")
            with self._section("Telemetry (validated tables)"):
                with ui.VStack(spacing=2):
                    self._label("telemetry")
                    self._label("dual")
                    self._label("vectors")
            with self._section("Provenance", collapsed=True):
                self._label("provenance", self.font - 1)
            self._label("error", color=0xFF6B6BFF)

    def _toggle_hold(self) -> None:
        ts = self.director.truescale
        if ts is None:
            raise ValueError("camera hold applies to true-scale scenes only")
        ts.hold = not ts.hold
        ts.begin_follow()

    # ------------------------------------------------------------------ refresh
    def _set_enabled(self, key: str, enabled: bool, reason: str = "") -> None:
        button = self._buttons.get(key)
        if button is None:
            return
        button.enabled = bool(enabled)
        if not enabled and reason:
            button.tooltip = reason

    def _gate_buttons(self) -> None:
        d = self.director
        live = d.kind in ("overview", "close", "truescale")
        reason = f"no demo stage open (kind {d.kind}); open a truescale_*.usdc first"
        for name in director_module.GEOMETRY.OVERVIEW_PRESETS:
            ok = live and (d.kind == "truescale" or (d.kind == "overview" and bool(director_module.GEOMETRY.OVERVIEW_PRESETS[name])))
            self._set_enabled(f"preset:{name}", ok, reason if not live else f"{name} exists only in the true-scale scene")
        for name in director_module.GEOMETRY.CLOSE_PRESETS:
            ok = live and d.kind in ("close", "truescale") and bool(d.crafts)
            self._set_enabled(f"preset:{name}", ok, reason if not live else "no spacecraft in this stage")
        targets = d.focus_targets() if live else []
        for name in ("JWST", "Roman", "Sun", "Earth", "Moon"):
            self._set_enabled(f"focus:{name}", name in targets, f"{name} is not in this stage" if live else reason)
        for key in ("reset", "hold", "grid_on", "grid_off", "camera_hold"):
            self._set_enabled(key, live, reason)
        for key in list(self._buttons):
            if key.startswith("rate:"):
                self._set_enabled(key, live and d.mode != "Epoch Inspection", reason if not live else "an epoch stage holds one sample")
        dyn_ok = d.kind == "truescale" and bool(d.crafts)
        for key in ("dynamics_on", "dynamics_off", "dynamics_reseed"):
            self._set_enabled(key, dyn_ok, "forward dynamics needs a true-scale stage with a spacecraft")
        self._set_enabled("inspect", True)

    def refresh(self) -> None:
        """Repaint the labels from the director at the configured cadence."""
        now = time.time()
        if now - self._last < self.refresh_s:
            return
        self._last = now
        d = self.director
        self._gate_buttons()
        snap = d.telemetry_snapshot()
        row = snap["crafts"].get(d.focus, {}).get("telemetry", {})
        ts = d.truescale
        camera = "mouse (free, following " + (d.focus or "focus") + ")" if ts is not None and ts.user_nav else ("held" if ts is not None and ts.hold else (d.preset or d.camera_path or "viewport"))
        self._labels["header"].text = f"{d.kind} stage | crafts {', '.join(d.crafts) or 'none'} | focus {d.focus or 'none'} | camera {camera}"
        utc = row.get("datetime_utc", "")
        self._labels["clock"].text = f"{snap['epoch_tdb']} TDB" + (f"\n{utc} UTC" if utc else "")
        arrow = ">>" if d.direction > 0 else "<<"
        self._labels["mode"].text = f"mode {d.mode} | {'playing ' + arrow if d.playing else 'paused'} | rate {snap['rate']} | hold epoch {'on' if d.hold_epoch else 'off'}\ncoverage {d._tdb_string_from_jd(d.jd_first)[:10]} .. {d._tdb_string_from_jd(d.jd_last)[:10]} | day {((d.jd - d.jd_first) + 1):.2f} of {(d.jd_last - d.jd_first) + 1:.0f}"
        status = getattr(d, "status_line", None)
        self._labels["status"].text = status() if callable(status) else ""
        lines = []
        for key, label, fmt in TELEMETRY_ROWS:
            value = row.get(key)
            if isinstance(value, float) and value == value:
                lines.append(f"{label}: {fmt.format(value)}")
        window = ""
        if isinstance(row.get("elongation_in_window"), float):
            window = "inside window" if row["elongation_in_window"] >= 0.5 else "OUTSIDE WINDOW"
        self._labels["telemetry"].text = "\n".join(lines) + (f"\nElongation: {window}" if window else "") if lines else f"no telemetry table for focus {d.focus or 'none'} (bodies carry no craft telemetry)"
        dual = snap.get("dual", {})
        self._labels["dual"].text = f"JWST - Roman separation {dual['separation_km']:,.0f} km, relative speed {dual['relative_speed_km_s']:.3f} km/s" if dual and isinstance(dual.get("separation_km"), float) else ""
        state = snap["crafts"].get(d.focus, {}).get("state", {})
        self._labels["vectors"].text = f"sun dir ({state.get('sun_dir_x', 0):+.3f}, {state.get('sun_dir_y', 0):+.3f}, {state.get('sun_dir_z', 0):+.3f})  velocity dir ({state.get('vel_dir_x', 0):+.3f}, {state.get('vel_dir_y', 0):+.3f}, {state.get('vel_dir_z', 0):+.3f}) ecliptic frame, forward-time convention" if state else ""
        dyn = getattr(d, "dynamics", None)
        self._labels["dynamics"].text = dyn.hud_text() if dyn is not None and hasattr(dyn, "hud_text") else "forward dynamics off: positions are the Horizons replay"
        craft = snap["crafts"].get(d.focus, {})
        validation = snap.get("validation", {})
        self._labels["provenance"].text = f"trajectory: {craft.get('trajectory_kind', 'unknown')} | attitude: {craft.get('attitude_kind', 'unknown')} | alignment: {craft.get('alignment', 'unknown')} | physics validation: {validation.get('run_id', 'none')} {'green' if validation.get('green') else ''}"
        self._labels["error"].text = d.last_error

    def destroy(self) -> None:
        if self.window:
            self.window.destroy()
            self.window = None
