"""Apply and measure the screen layout a film is recorded under; the receipt proves the Console, Director and FPS readout are visible."""

import json
from pathlib import Path

from .common import knob
from .layout import config_dir

SCHEMA = "observatory-film-layout-v1"
AA_SETTING = "/rtx/post/aa/op"
# the HUD statistic keys of omni.kit.viewport.window 110.0.1: memory readouts are keyed by their configured type (this build lists device and process), so processMemory is the "Process Memory" line
HUD_KEYS = ("renderFPS", "renderResolution", "deviceMemory", "hostMemory", "processMemory", "renderProgress", "cameraSpeed", "streamingStatus", "toastMessage")
MODES = ("application", "graphics")
HIDE_UI_SETTING = "/app/window/hideUi"


def load_layout(name):
    path = Path(name)
    if not path.is_absolute():
        path = config_dir() / (name if name.endswith(".json") else f"{name}.json")
    if not path.is_file():
        raise FileNotFoundError(f"film layout not found: {path}")
    spec = json.loads(path.read_text())
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"film layout schema must be {SCHEMA}; found {spec.get('schema')}")
    mode = spec.get("mode", "application")
    if mode not in MODES:
        raise ValueError(f"film layout mode must be one of {MODES}; found {mode!r}")
    spec["mode"] = mode
    console = spec.get("console", {})
    director = spec.get("director", {})
    if mode == "application":
        for section, key in ((console, "fraction"), (director, "fraction")):
            value = section.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1:
                raise ValueError(f"film layout {key} must lie strictly between zero and one")
    if not isinstance(spec.get("hidden_windows", []), list) or any(not isinstance(item, str) for item in spec.get("hidden_windows", [])):
        raise ValueError("film layout hidden_windows must be a list of window titles")
    wall = spec.get("sensor_wall")
    if wall is not None:
        fraction = wall.get("fraction")
        if wall.get("dock") not in ("top", "bottom", "left") or not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not 0 < fraction < 1:
            raise ValueError("film layout sensor_wall needs dock top, bottom or left of the Director and a fraction strictly between zero and one")
        override = knob("OBS_WALL_DOCK_FRACTION", "")
        if override:
            wall["fraction"] = spec.setdefault("overrides", {})["OBS_WALL_DOCK_FRACTION"] = float(override)
    # a launcher may size the two docks without a new layout file: the knobs override the layout's fractions and are validated like them
    spec["overrides"] = {}
    for section, name in ((director, "OBS_DIRECTOR_DOCK_FRACTION"), (console, "OBS_CONSOLE_DOCK_FRACTION")):
        override = knob(name, "")
        if override and mode == "application":
            section["fraction"] = spec["overrides"][name] = float(override)
            if not 0 < section["fraction"] < 1:
                raise ValueError(f"{name}={override} must lie strictly between zero and one")
    level = console.get("minimum_level", "info")
    if level not in ("info", "warn", "error"):
        raise ValueError(f"film layout console minimum_level must be info, warn or error; found {level!r}")
    if any(key not in HUD_KEYS for key in spec.get("hud", {})):
        raise ValueError(f"film layout hud keys must be among {HUD_KEYS}")
    settle = spec.get("settle_frames", 3)
    if not isinstance(settle, int) or settle < 1:
        raise ValueError("film layout settle_frames must be a positive integer")
    return {"path": str(path), "spec": spec}


def antialiasing_check(settings):
    """The antialiasing operator the film was pinned to, read back; a drift to the upscaler is a contract failure because its history breaks flash white on every origin shift."""
    configured = int(knob("OBS_ANTIALIASING_OP", -1))
    detected = settings.get(AA_SETTING)
    row = {"key": AA_SETTING, "configured": configured if configured >= 0 else None, "detected": detected}
    if configured >= 0 and detected != configured:
        return row, f"antialiasing operator detected {detected} against configured {configured}"
    return row, None


def window_geometry(window):
    if window is None:
        return None
    return {
        "visible": bool(getattr(window, "visible", False)),
        "docked": bool(getattr(window, "docked", False)),
        "x": float(getattr(window, "position_x", 0.0)),
        "y": float(getattr(window, "position_y", 0.0)),
        "width": float(getattr(window, "width", 0.0)),
        "height": float(getattr(window, "height", 0.0)),
    }


def hud_setting_key(viewport_id, name):
    return f"/persistent/app/viewport/{viewport_id}/hud/{name}/visible"


# persisted Kit preferences of omni.physx.ui that drive rigid-body property queries from viewport selection
PHYSX_MASS_DISPLAY_SETTING = "/persistent/physics/visualizationDisplayMassProperties"
PHYSX_MASS_MANIPULATOR_SETTING = "/persistent/physics/massDistributionManipulator"


def physx_gizmo_check(settings):
    """The PhysX mass display and mass manipulator preferences must be off: on, a viewport selection queries PhysX for bodies the observatory propagator owns and logs a timeout error."""
    display = settings.get(PHYSX_MASS_DISPLAY_SETTING)
    manipulator = settings.get(PHYSX_MASS_MANIPULATOR_SETTING)
    problems = []
    if display not in (None, 0):
        problems.append(f"PhysX mass property display is {display} at {PHYSX_MASS_DISPLAY_SETTING}; selecting a body would query PhysX for properties the observatory owns")
    if manipulator:
        problems.append(f"PhysX mass distribution manipulator is on at {PHYSX_MASS_MANIPULATOR_SETTING}")
    return {"display": display, "manipulator": manipulator, "problems": problems}


def guide_setting_key(viewport_id, kind):
    """Kit's per-viewport show-by-type switch for camera and light manipulator drawings."""
    return f"/persistent/app/viewport/{viewport_id}/scene/{kind}/visible"


def grid_setting_key(viewport_id):
    """Kit's per-viewport switch for the editor ground grid."""
    return f"/persistent/app/viewport/{viewport_id}/guide/grid/visible"


def grid_check(viewport_id, settings):
    """The editor grid is a modelling aid, not part of the scene; the demo draws it only when OBS_VIEWPORT_SHOW_GRID asks."""
    key = grid_setting_key(viewport_id)
    visible = bool(settings.get(key))
    problems = [f"viewport draws the editor grid over the scene at {key}"] if visible and not bool(knob("OBS_VIEWPORT_SHOW_GRID", 0)) else []
    return {"key": key, "visible": visible, "problems": problems}


def apply_film_layout(runtime, spec, workspace, dock_position, settings):
    """Dock the Console under the viewport, hide the editing tabs, give the Director the right dock, and enable the HUD readouts; the graphics mode hides every panel and lets the viewport fill the window."""
    from .inspectors import enable_console_activity

    viewport = workspace.get_window(spec["viewport"])
    if viewport is None:
        raise RuntimeError(f"native viewport window {spec['viewport']!r} is required for the film layout")
    viewport_id = getattr(runtime.view, "id", None)
    if viewport_id is None:
        raise RuntimeError("active viewport id is required to address its HUD settings")
    if spec["mode"] == "graphics":
        hud = {}
        for name, wanted in spec.get("hud", {}).items():
            key = hud_setting_key(viewport_id, name)
            settings.set(key, bool(wanted))
            hud[name] = {"key": key, "requested": bool(wanted)}
        # Kit's own hide-UI switch: menu, docks and toolbars go away and the viewport fills the application window
        settings.set(HIDE_UI_SETTING, True)
        return {
            "mode": "graphics",
            "console": None,
            "hidden_windows": {},
            "hud": hud,
            "viewport_id": viewport_id,
            "hide_ui": {"key": HIDE_UI_SETTING, "requested": True},
        }
    console_spec = spec["console"]
    console = workspace.get_window(console_spec["window"])
    if console is None:
        raise RuntimeError("native Console window is required for the film layout")
    hidden = {}
    for title in spec.get("hidden_windows", []):
        window = workspace.get_window(title)
        if window is None:
            hidden[title] = "absent"
            continue
        window.visible = False
        hidden[title] = "hidden"
    # the Director takes the right dock over the full height first; the Console then splits only the viewport column beneath it
    director = runtime.window
    director.visible = True
    director.dock_in(viewport, dock_position.RIGHT, float(spec["director"]["fraction"]))
    director.focus()
    wall_state = dock_sensor_wall(runtime, spec, dock_position)
    console.visible = True
    console.dock_in(viewport, dock_position.BOTTOM, float(console_spec["fraction"]))
    console_state = enable_console_activity(console_spec.get("minimum_level", "info"))
    hud = {}
    for name, wanted in spec.get("hud", {}).items():
        key = hud_setting_key(viewport_id, name)
        settings.set(key, bool(wanted))
        hud[name] = {"key": key, "requested": bool(wanted)}
    settings.set(HIDE_UI_SETTING, False)
    return {
        "mode": "application",
        "console": console_state,
        "hidden_windows": hidden,
        "hud": hud,
        "viewport_id": viewport_id,
        "hide_ui": {"key": HIDE_UI_SETTING, "requested": False},
        "sensor_wall": wall_state,
    }


def dock_sensor_wall(runtime, spec, dock_position):
    """Dock the Sensor Wall at the layout's side of the Director, in the same right column as its buttons; a layout that places no wall hides it, so it never floats over the scene."""
    wall = getattr(getattr(runtime, "sensor_wall", None), "window", None)
    if wall is None:
        return None
    placement = spec.get("sensor_wall")
    if not placement:
        wall.visible = False
        runtime.sensor_wall.visible = False
        return {"placement": "hidden: this layout places no Sensor Wall"}
    wall.visible = True
    runtime.sensor_wall.visible = True
    side = {"top": dock_position.TOP, "bottom": dock_position.BOTTOM, "left": dock_position.LEFT}[placement["dock"]]
    wall.dock_in(runtime.window, side, float(placement["fraction"]))
    return {"placement": f"{placement['dock']} of the Director", "fraction": float(placement["fraction"])}


def redock_film_layout(runtime, spec, workspace, dock_position):
    """Re-issue the two dock requests for whichever of the Director and Console came back floating; Kit drops a dock_in issued before its dock nodes exist."""
    if spec["mode"] == "graphics":
        return {}
    viewport = workspace.get_window(spec["viewport"])
    if viewport is None:
        return {}
    redocked = {}
    director = runtime.window
    if director is not None and director.visible and not getattr(director, "docked", False):
        director.dock_in(viewport, dock_position.RIGHT, float(spec["director"]["fraction"]))
        redocked["director"] = "right"
    console = workspace.get_window(spec["console"]["window"])
    if console is not None and console.visible and not getattr(console, "docked", False):
        console.dock_in(viewport, dock_position.BOTTOM, float(spec["console"]["fraction"]))
        redocked["console"] = "bottom"
    wall = getattr(getattr(runtime, "sensor_wall", None), "window", None)
    if wall is not None and wall.visible and spec.get("sensor_wall") and not getattr(wall, "docked", False) and director is not None:
        dock_sensor_wall(runtime, spec, dock_position)
        redocked["sensor_wall"] = spec["sensor_wall"]["dock"]
    return redocked


def headroom_probe(runtime):
    """Free pixels under the tallest Director section column, from the director module when the native UI is present; None where no probe exists."""
    probe = getattr(runtime, "director_headroom", None)
    return None if probe is None else float(probe())


def measure_film_layout(runtime, spec, workspace, settings, applied, strict=True):
    """Read back geometries and the scroll extent after the UI settled; refuse a layout that hides the Console or scrolls the Director, or a graphics layout whose viewport does not fill the window."""
    if spec["mode"] == "graphics":
        return measure_graphics_layout(runtime, spec, workspace, settings, applied, strict)
    viewport = workspace.get_window(spec["viewport"])
    console = workspace.get_window(spec["console"]["window"])
    windows = {
        "viewport": window_geometry(viewport),
        "console": window_geometry(console),
        "director": window_geometry(runtime.window),
        "sensor_wall": window_geometry(getattr(getattr(runtime, "sensor_wall", None), "window", None)),
    }
    for title in spec.get("hidden_windows", []):
        windows[title] = window_geometry(workspace.get_window(title))
    scroll = getattr(runtime, "director_scroll", None)
    scroll_max = float(getattr(scroll, "scroll_y_max", 0.0)) if scroll is not None else None
    content = getattr(runtime, "director_content", None)
    director_measure = {
        "scroll_y_max_px": scroll_max,
        "frame_height_px": float(getattr(scroll, "computed_height", 0.0)) if scroll is not None else None,
        "content_height_px": float(getattr(content, "computed_content_height", 0.0)) if content is not None else None,
        "columns": [int(getattr(grid, "column_count", 0)) for grid in getattr(runtime, "director_grids", [])],
        "controls_loaded": len(getattr(runtime, "director_controls", [])),
        "headroom_px": headroom_probe(runtime),
    }
    hud = {}
    for name, request in applied["hud"].items():
        hud[name] = {**request, "detected": bool(settings.get(request["key"]))}
    # the render resolution is part of the contract: a window-manager resize can silently drop the viewport to Kit's default
    view = getattr(runtime, "view", None)
    detected_resolution = [int(v) for v in view.resolution] if view is not None and getattr(view, "resolution", None) is not None else None
    wanted_resolution = [int(knob("OBS_RENDER_WIDTH", 2560)), int(knob("OBS_RENDER_HEIGHT", 1440))]
    render = {"detected": detected_resolution, "configured": wanted_resolution}
    problems = []
    if detected_resolution != wanted_resolution:
        problems.append(f"viewport render resolution detected {detected_resolution} against configured {wanted_resolution}")
    antialiasing, problem = antialiasing_check(settings)
    if problem:
        problems.append(problem)
    guides = {}
    for kind in ("cameras", "lights"):
        key = guide_setting_key(applied["viewport_id"], kind)
        guides[kind] = {"key": key, "visible": bool(settings.get(key))}
        if guides[kind]["visible"]:
            problems.append(f"viewport draws {kind} manipulators over the scene; the film hides camera and light guides")
    guides["physx_mass"] = physx_gizmo_check(settings)
    problems.extend(guides["physx_mass"]["problems"])
    guides["grid"] = grid_check(applied["viewport_id"], settings)
    problems.extend(guides["grid"]["problems"])
    if not windows["console"] or not windows["console"]["visible"]:
        problems.append("Console is not visible")
    if (
        windows["console"]
        and windows["viewport"]
        and windows["console"]["height"] < spec["console"]["fraction"] * windows["viewport"]["height"] * knob("OBS_FILM_LAYOUT_CONSOLE_MIN_RATIO", 0.5)
    ):
        problems.append(f"Console height {windows['console']['height']:.0f} px is under half the requested fraction of the viewport")
    for title in spec.get("hidden_windows", []):
        if windows[title] and windows[title]["visible"]:
            problems.append(f"{title} is still visible")
    if not windows["director"]["visible"]:
        problems.append("Director is not visible")
    elif not windows["director"]["docked"]:
        problems.append("Director is floating; it must occupy the right dock")
    if windows["console"] and windows["console"]["visible"] and not windows["console"]["docked"]:
        problems.append("Console is floating; it must occupy the bottom dock")
    if spec.get("sensor_wall"):
        if not windows["sensor_wall"] or not windows["sensor_wall"]["visible"]:
            problems.append("Sensor Wall is not visible")
        elif not windows["sensor_wall"]["docked"]:
            problems.append(f"Sensor Wall is floating; it must sit at the {spec['sensor_wall']['dock']} of the Director")
    if spec["director"].get("require_no_scroll", True):
        if scroll_max is None:
            problems.append("Director scroll extent could not be measured")
        elif scroll_max > float(spec["director"].get("scroll_tolerance_px", 1.0)):
            problems.append(f"Director scrolls by {scroll_max:.0f} px; widen the dock or add columns until every control is visible")
        headroom = float(spec["director"].get("min_headroom_px", 0.0))
        measured = director_measure["headroom_px"]
        if headroom and measured is not None and measured < headroom:
            problems.append(f"Director sections leave {measured:.0f} px of headroom, under the {headroom:.0f} px the layout requires")
    for name, row in hud.items():
        if row["requested"] != row["detected"]:
            problems.append(f"viewport HUD {name} is {'not enabled' if row['requested'] else 'still drawn over the viewport'}")
    receipt = {
        "schema": SCHEMA,
        "mode": "application",
        "overrides": spec.get("overrides", {}),
        "console_level": spec["console"].get("minimum_level", "info"),
        "windows": windows,
        "director": director_measure,
        "hud": hud,
        "render_resolution": render,
        "antialiasing": antialiasing,
        "guides": guides,
        "hide_ui": {**applied.get("hide_ui", {"key": HIDE_UI_SETTING}), "detected": bool(settings.get(HIDE_UI_SETTING))},
        "problems": problems,
        "status": "applied" if not problems else "failed",
    }
    if receipt["hide_ui"]["detected"]:
        problems.append("Kit hide-UI is on under the application layout")
        receipt["status"] = "failed"
    if problems and strict:
        raise RuntimeError("film layout contract not met: " + "; ".join(problems))
    return receipt


def measure_graphics_layout(runtime, spec, workspace, settings, applied, strict=True):
    """The graphics layout: Kit hide-UI on, the viewport frame the size of the application window, the HUD readouts requested, the render resolution as configured."""
    viewport = workspace.get_window(spec["viewport"])
    windows = {"viewport": window_geometry(viewport)}
    hud = {name: {**request, "detected": bool(settings.get(request["key"]))} for name, request in applied["hud"].items()}
    view = getattr(runtime, "view", None)
    detected_resolution = [int(v) for v in view.resolution] if view is not None and getattr(view, "resolution", None) is not None else None
    wanted_resolution = [int(knob("OBS_RENDER_WIDTH", 2560)), int(knob("OBS_RENDER_HEIGHT", 1440))]
    hide_ui = bool(settings.get(HIDE_UI_SETTING))
    problems = []
    if not hide_ui:
        problems.append("Kit hide-UI is off under the graphics layout")
    if detected_resolution != wanted_resolution:
        problems.append(f"viewport render resolution detected {detected_resolution} against configured {wanted_resolution}")
    antialiasing, problem = antialiasing_check(settings)
    if problem:
        problems.append(problem)
    guides = {}
    for kind in ("cameras", "lights"):
        key = guide_setting_key(applied["viewport_id"], kind)
        guides[kind] = {"key": key, "visible": bool(settings.get(key))}
        if guides[kind]["visible"]:
            problems.append(f"viewport draws {kind} manipulators over the scene; the film hides camera and light guides")
    guides["physx_mass"] = physx_gizmo_check(settings)
    problems.extend(guides["physx_mass"]["problems"])
    guides["grid"] = grid_check(applied["viewport_id"], settings)
    problems.extend(guides["grid"]["problems"])
    frame = windows["viewport"]
    tolerance = float(spec.get("fill_tolerance_px", 2.0))
    if frame is None or not frame["visible"]:
        problems.append("viewport window is not visible")
    elif detected_resolution is not None and (
        abs(frame["width"] - wanted_resolution[0]) > tolerance or abs(frame["height"] - wanted_resolution[1]) > tolerance
    ):
        problems.append(f"viewport frame {frame['width']:.0f}x{frame['height']:.0f} px does not fill the {wanted_resolution[0]}x{wanted_resolution[1]} window")
    for name, row in hud.items():
        if row["requested"] != row["detected"]:
            problems.append(f"viewport HUD {name} is {'not enabled' if row['requested'] else 'still drawn over the viewport'}")
    receipt = {
        "schema": SCHEMA,
        "mode": "graphics",
        "windows": windows,
        "director": {
            "scroll_y_max_px": None,
            "frame_height_px": None,
            "content_height_px": None,
            "columns": [],
            "controls_loaded": len(getattr(runtime, "director_controls", [])),
            "headroom_px": None,
        },
        "hud": hud,
        "render_resolution": {"detected": detected_resolution, "configured": wanted_resolution},
        "antialiasing": antialiasing,
        "hide_ui": {"key": HIDE_UI_SETTING, "requested": True, "detected": hide_ui},
        "problems": problems,
        "status": "applied" if not problems else "failed",
    }
    if problems and strict:
        raise RuntimeError("film layout contract not met: " + "; ".join(problems))
    return receipt


def layout_signature(receipt):
    """The geometry a settling layout must hold steady across consecutive frames before its receipt counts."""
    return (
        tuple((name, tuple(sorted(row.items())) if row else None) for name, row in sorted(receipt["windows"].items())),
        receipt["director"]["scroll_y_max_px"],
        receipt["director"]["frame_height_px"],
        receipt["director"]["content_height_px"],
        tuple(receipt["director"]["columns"]),
        tuple(receipt["render_resolution"]["detected"] or ()),
    )
