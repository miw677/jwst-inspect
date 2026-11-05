"""Build documented operator controls from capabilities and report their prerequisites."""

import calendar
import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import knob
from .presentation import (
    action_status,
    actuator_status,
    button_style,
    control_help,
    encounter_status,
    presentation_palette,
    selected_control,
    title_label,
    ui_color,
)


@dataclass(frozen=True)
class Control:
    label: str
    action: str
    params: dict = field(default_factory=dict)
    model: tuple | None = None
    help: str = ""

    def __post_init__(self):
        description = control_help(self.action, self.params)
        object.__setattr__(self, "help", description + (" " + self.help if self.help else ""))

    @property
    def display_label(self):
        label = self.label.replace("VERITAS", "VERITAS H").replace("EarthTelescopes", "Earth + Telescopes")
        return title_label(label)

    @property
    def identifier(self):
        # the camera sections share their action labels; the mount path keeps each section's controls distinct
        camera = self.params.get("camera_path") if isinstance(self.params, dict) else None
        # area buttons share labels between telescopes; the target keeps each tracking section's controls distinct
        scope = self.params.get("target") if isinstance(self.params, dict) and self.action == "track" else None
        return f"observatory:{self.action}:{self.label}" + (f"@{camera}" if camera else "") + (f"@{scope}" if scope else "")


def veritas_focus_control(label="Focus VERITAS"):
    return Control(label, "focus", {"target": "VERITAS", "preset": "body"})


def short_text(text, cap):
    """The first sentence of a description, cut back to a clause boundary when it still exceeds the cap; a tooltip is a line, the full text stays in the Console record of the action."""
    text = " ".join(str(text).split())
    if not text:
        return text
    for stop in (". ", "; "):
        index = text.find(stop)
        if 0 < index < len(text) - 1:
            text = text[:index]
            break
    text = text.rstrip(".;: ")
    if len(text) <= cap:
        return text
    cut = max(text.rfind(mark, 0, cap) for mark in (", ", "; ", ": ", " ("))
    if cut < cap // 2:
        cut = text.rfind(" ", 0, cap)
    return text[:cut].rstrip(",;:( ")


def control_tooltip(control, status):
    cap = int(knob("OBS_DIRECTOR_TOOLTIP_CHARS", 80))
    line = short_text(control.help, cap)
    if status["reason"]:
        line += "\nUnavailable: " + short_text(status["reason"], cap)
    elif status.get("plan"):
        line += "\nFirst: " + short_text(status["plan"].get("note") or status["plan"].get("noop", ""), cap)
    return line


def control_groups(configuration, targets, surface_targets):
    day = knob("OBS_DIRECTOR_DAY_STEP_S", 86400.0)
    zoom = knob("OBS_DIRECTOR_ZOOM_FACTOR", 2.0)
    turn = knob("OBS_DIRECTOR_ORBIT_DEGREES", 15.0)
    pan = knob("OBS_DIRECTOR_PAN_FRACTION", 0.15)
    if day <= 0 or zoom <= 1 or turn <= 0 or pan <= 0:
        raise ValueError("director navigation increments must be positive and zoom factor must exceed one")
    groups = {
        "Transport": [
            Control("Play", "play"),
            Control("Pause", "pause"),
            Control("Reset", "reset", help="Return to the session start epoch after the current physical state and recording finish."),
            Control("Frame +", "step"),
            Control("Day -", "step", {"seconds": -day}),
            Control("Day +", "step", {"seconds": day}),
            Control("Set year", "year", model=("value", "year_model", "as_int")),
            Control("Reference", "mode", {"mode": "reference"}),
            Control("Dynamics", "mode", {"mode": "dynamics"}),
            Control("Seek to selected day", "seek", model=("day", "day_model", "as_float")),
        ],
        "Playback Rate": [
            Control(label, "rate", {"value": knob(name, value)})
            for label, name, value in (
                ("Slow 0.1x", "OBS_DIRECTOR_RATE_SLOW", 0.1),
                ("Realtime", "OBS_DIRECTOR_RATE_REALTIME", 1.0),
                ("10x", "OBS_DIRECTOR_RATE_INSPECTION", 10.0),
                ("Coast hour/s", "OBS_DIRECTOR_RATE_HOUR", 3600.0),
                ("Coast day/s", "OBS_DIRECTOR_RATE_DAY", 86400.0),
                ("Coast week/s", "OBS_DIRECTOR_RATE_WEEK", 604800.0),
            )
        ],
        "Focus": [Control(name, "focus", {"target": name}) for name in targets if name != "VERITAS"] + [veritas_focus_control("VERITAS")],
        "Telescope Sky": [
            Control(
                f"{body['name']} boresight",
                "focus",
                {"target": body["name"], "preset": "sky"},
                help="Align with the registered spacecraft boresight. This is a navigation visualization; field of view and exposure remain explicit controls.",
            )
            for body in configuration["bodies"]
            if "state_file" in body and body["name"] in targets
        ],
        "Navigation": [
            Control(
                "Navigation tool",
                "navigation_tool",
                help="Disable object transform handles while retaining native camera gestures. Geometry editing remains an explicit native-toolbar action.",
            ),
            Control("Zoom in", "zoom", {"factor": 1 / zoom}),
            Control("Zoom out", "zoom", {"factor": zoom}),
            Control("Orbit left", "orbit", {"yaw_degrees": -turn, "pitch_degrees": 0.0}),
            Control("Orbit right", "orbit", {"yaw_degrees": turn, "pitch_degrees": 0.0}),
            Control("Orbit up", "orbit", {"yaw_degrees": 0.0, "pitch_degrees": turn}),
            Control("Orbit down", "orbit", {"yaw_degrees": 0.0, "pitch_degrees": -turn}),
            Control("Pan left", "pan", {"horizontal": -pan, "vertical": 0.0}),
            Control("Pan right", "pan", {"horizontal": pan, "vertical": 0.0}),
            Control("Pan up", "pan", {"horizontal": 0.0, "vertical": pan}),
            Control("Pan down", "pan", {"horizontal": 0.0, "vertical": -pan}),
            Control("Follow target", "follow", {"enabled": True}),
            Control("Free camera", "follow", {"enabled": False}),
        ],
        "Demo Scenes": [
            Control("Reset", "scene", {"name": "day_zero"}),
            Control("Demo Day", "scene", {"name": "demo_day"}),
            Control("Inspect JWST", "scene", {"name": "inspect_jwst"}),
            Control("Inspect Roman", "scene", {"name": "inspect_roman"}),
        ],
        "Context & Views": [Control(preset.replace("_", " "), "preset", {"preset": preset}) for preset in configuration["presets"]],
        "Guided Visits": [Control("Start tour", "tour", {"running": True}), Control("Stop tour", "tour", {"running": False})]
        + [Control(f"{name} flyover", "flyover", {"target": name}) for name in surface_targets]
        + [Control("Stop flyover", "flyover", {"running": False})],
        "Reference Frames": [
            Control(name.replace("_", " "), "frame", {"frame": name}, help="Change trajectory coordinates while retaining the camera pose.")
            for name in configuration["frames"]
        ],
        "Annotations & Exposure": [
            Control("Paths on", "paths", {"visible": True}),
            Control("Paths off", "paths", {"visible": False}),
            Control("Design paths on", "design_paths", {"visible": True}),
            Control("Design paths off", "design_paths", {"visible": False}),
            Control("Physical exposure", "sky", {"enhanced": False}),
            Control("Enhanced sky (educational)", "sky", {"enhanced": True}),
            Control("Daylight camera", "exposure", {"mode": "daylight"}),
            Control("Dark-sky camera", "exposure", {"mode": "dark_sky"}),
        ],
        "Ocean Data": [
            Control("Ocean at simulation date", "ocean"),
            Control(
                "Dated ocean reference",
                "ocean",
                {"reference_utc": "nearest"},
                help="Use the nearest retained wind center to session startup; this is an explicitly dated reference, not current weather.",
            ),
        ],
        "Diagnostics & Capture": [
            Control(tool, "inspect", {"tool": tool}) for tool in ("state", "forces", "sky", "physics", "semantics", "recorder", "trajectories")
        ]
        + [
            Control("Physics Inspector", "inspect", {"tool": "physics_inspector"}),
            Control("Script Editor", "script_editor"),
            Control("Capture RGB + data", "capture"),
            Control("Record sequence", "record_sequence", {"running": True}),
            Control("Stop recording", "record_sequence", {"running": False}),
            Control("Reseed branch", "reseed"),
            Control("RTX realtime", "renderer", {"mode": "realtime"}),
            Control("RTX path traced", "renderer", {"mode": "pathtraced"}),
        ],
    }
    identifiers = [control.identifier for controls in groups.values() for control in controls]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("director control identifiers are not unique")
    return groups


def encounter_action_reason(action, params, encounter):
    status = encounter.get("status")
    advancing = action in ("play", "step", "encounter_abort") or action == "record_sequence" and params.get("running", True)
    if status and status != "running" and advancing:
        return f"Encounter status is {status} ({encounter.get('phase', 'unspecified phase')}). Reset the selected encounter or stop it before advancing time; navigation and single captures remain available."
    return ""


def control_status(control, context):
    action = control.action
    diagnostic = action in ("inspect", "script_editor")
    stopping = action in ("pause", "reset") or action == "record_sequence" and control.params.get("running") is False
    from .inspectors import authoring_action_reason

    prerequisites = context.get("inspection_prerequisites", {})
    authoring_reason = authoring_action_reason(action, control.params, prerequisites.get("physics_authoring", {}))
    reason = ""
    encounter = context.get("encounter", {})
    # a context that predates the recorded mission names only "active"; there an active encounter is a solver-owned one
    solver_owned = encounter.get("solver_owned", encounter.get("active", False))
    encounter_reason = encounter_action_reason(action, control.params, encounter)
    if action not in context["actions"]:
        reason = "This action is not registered in the connected runtime."
    elif authoring_reason:
        reason = authoring_reason
    elif encounter_reason:
        reason = encounter_reason
    elif action == "inspect" and control.params.get("tool") == "physics_inspector" and prerequisites.get("physics_inspector_open"):
        reason = prerequisites["physics_inspector_open"]
    elif not context["ready"] and not diagnostic:
        reason = "Wait for the first frame."
    elif not context["update_active"] and not diagnostic and action != "encounter_recover":
        reason = "Runtime halted; see the Console."
    elif action == "scene" and not encounter.get("configured"):
        reason = "Prepare the VERITAS adapter first."
    elif action == "scene" and (context.get("provider_transition") or context.get("external_owner")):
        reason = "Release the external physical owner first."
    elif action == "encounter_recover" and not context.get("encounter_failure"):
        reason = "Nothing to recover."
    elif context["capture_active"] and not diagnostic and not stopping:
        reason = "Wait for the capture."
    elif context["recording_active"] and not diagnostic and not stopping:
        reason = "Stop the recording first."
    elif context.get("provider_transition") and not diagnostic and action != "pause":
        reason = "Wait for physical owner drainage and state application."
    elif context.get("external_owner") and (
        action in ("play", "reset", "seek", "year", "mode", "reseed", "step")
        or action == "record_sequence"
        and not stopping
        and control.params.get("running", True)
    ):
        reason = "External physical ownership is active; explicitly release it with a reseed epoch and reason to restore built-in temporal controls."
    elif context.get("external_owner") and action == "inspect" and control.params.get("tool") == "forces":
        reason = "The external state contract does not supply force diagnostics."
    elif context["calendar_pending"] and action in ("seek", "year", "mode", "reseed", "step", "play"):
        reason = "Wait for the calendar trajectory update."
    elif context["physics_pending"] and action in ("seek", "year", "mode", "reseed", "step"):
        reason = "Wait for the pending physical snapshot to be applied."
    elif (
        action in ("capture", "record_sequence")
        and not stopping
        and (
            context.get("transition_active")
            or context.get("tour_active")
            or context.get("flyover_active")
            or context["physics_pending"]
            or context["calendar_pending"]
            or context.get("recorder_busy")
        )
    ):
        reason = "Pause and settle navigation and propagation before recording."
    elif action == "record_sequence" and not stopping and context.get("playing") and control.params.get("sampling") != "encounter":
        reason = "Pause playback before starting an epoch sequence."
    elif action == "camera_calibration" and (context.get("playing") or context["physics_pending"] or context.get("recorder_busy")):
        reason = "Pause and settle the world, inspector and recorder before restoring declared calibration."
    elif (
        action == "inspector_geometry"
        and control.params.get("restore")
        and (context.get("playing") or context["physics_pending"] or encounter.get("busy") or context.get("recorder_busy"))
    ):
        reason = "Pause and settle the world, inspector and recorder before restoring the validated vehicle geometry."
    elif action == "ocean" and context.get("ocean", {}).get("unavailable"):
        reason = context["ocean"]["unavailable"]
    elif action == "ocean" and control.params.get("reference_utc") is None and context.get("ocean", {}).get("simulation_date_unavailable"):
        reason = context["ocean"]["simulation_date_unavailable"]
    elif action in ("capture", "camera_calibration", "record_sequence") and control.params.get("camera_path") and not encounter.get("active"):
        reason = "Initialize an encounter first."
    elif action == "encounter" and encounter.get("lifecycle"):
        reason = "Wait for the encounter to settle."
    elif action == "encounter" and control.params.get("running", True) and solver_owned:
        reason = "Encounter already active; Stop it before another scenario."
    elif action == "encounter" and control.params.get("running", True) and encounter.get("recorded") and not encounter.get("handover_target"):
        reason = "Available inside a station dwell of the recorded mission."
    elif action == "mission" and encounter.get("lifecycle"):
        reason = "Wait for the encounter to settle."
    elif action == "mission" and control.params.get("running", True) and encounter.get("active"):
        reason = "VERITAS H is already flying; Stop it first."
    elif action == "mission" and control.params.get("running") is False and not encounter.get("recorded"):
        reason = "No mission is running."
    elif action == "mission" and control.params.get("running", True) and not encounter.get("configured"):
        reason = encounter.get("selection_error") or "Prepare the VERITAS adapter first."
    elif action == "mission" and control.params.get("running", True) and not encounter.get("mission_archive_prepared", True):
        reason = "Prepare the mission archive first."
    elif action == "mission" and control.params.get("running", True) and (context.get("playing") or context["physics_pending"] or context.get("transition_active") or encounter.get("busy")):
        reason = "Pause first."
    elif action == "encounter" and control.params.get("running") is False and not encounter.get("active"):
        reason = "No encounter is active."
    elif action == "encounter" and control.params.get("running", True) and not encounter.get("configured"):
        reason = encounter.get("selection_error") or "Prepare the VERITAS adapter first."
    elif (
        action == "encounter"
        and control.params.get("running", True)
        and (context.get("playing") or context["physics_pending"] or context.get("transition_active") or encounter.get("busy"))
    ):
        reason = "Pause first."
    elif action == "encounter_abort" and not encounter.get("active"):
        reason = "Initialize an encounter first."
    elif solver_owned and action in ("year", "mode", "reseed", "seek"):
        reason = "Stop the encounter first."
    elif solver_owned and action == "rate" and abs(float(control.params.get("value", 0.0))) > knob("OBS_DIRECTOR_ENCOUNTER_RATE_LIMIT", 600.0):
        # the proximity solver flies at most two 5 s intervals per exchange, so a coast rate past this limit would crawl at the solver's pace
        reason = "Coasting this fast needs VERITAS H back on its recorded mission; stop the encounter first."
    elif (
        solver_owned
        and action == "step"
        and (control.params.get("seconds", 0) < 0 or control.params.get("seconds", 0) > encounter.get("maximum_step_s", float("inf")))
    ):
        reason = "An active encounter accepts bounded forward steps; reverse navigation requires retained physical checkpoints."
    elif action in ("veritas_lamp", "veritas_strobes", "veritas_array") and not context["active"].get("VERITAS"):
        reason = "No VERITAS H state at this epoch; pick one between liftoff and arrival." if encounter.get("recorded") else "Fly the mission or initialize an encounter first."
    elif action in ("veritas_lamp", "veritas_array") and not (context.get("veritas_actuators") or {}).get("articulated", True):
        reason = "This VERITAS H adapter has no articulated lamps or wings; compose the v5 adapter."
    elif action == "veritas_strobes" and not ((context.get("veritas_actuators") or {}).get("strobes") or {}).get("heads"):
        reason = "This VERITAS H carries no strobe heads; compose the v7 adapter with the v3 payload."
    elif action in ("veritas_lamp", "veritas_strobes", "veritas_array", "veritas_flight") and context["physics_pending"]:
        reason = "Wait for the pending physical snapshot to be applied."
    elif action == "track" and control.params.get("view") is None and control.params.get("mode") != "off" and not solver_owned:
        reason = "Tracking turns VERITAS H under its proximity controller; Initialize Encounter at a station first."
    elif action == "track" and control.params.get("target") and control.params["target"] != encounter.get("target"):
        reason = f"These areas belong to {control.params['target']}; VERITAS H is at {encounter.get('target') or 'no telescope'}."
    elif action == "veritas_flight" and not solver_owned:
        reason = "VERITAS H flies by hand only under its proximity controller; Initialize Encounter at a station first."
    elif action == "veritas_flight" and (encounter.get("status") != "running" or encounter.get("phase") in ("retreat", "abort")):
        reason = f"The encounter is {encounter.get('status')} in {encounter.get('phase')}; hand flight needs a running encounter outside retreat."
    elif action == "veritas_flight" and control.params.get("command") == "resume" and encounter.get("phase") != "operator":
        reason = "Resume applies after flying VERITAS H by hand."
    elif action == "focus" and control.params["target"] == "VERITAS" and (not encounter.get("active") or not context["active"].get("VERITAS")):
        reason = (
            "No VERITAS H state at this epoch; pick one between liftoff and arrival."
            if encounter.get("recorded")
            else "Fly the mission or initialize an encounter first."
        )
    elif action == "focus" and not context["active"].get(control.params["target"], False):
        reason = f"{control.params['target']} has no state at this epoch; select a covered epoch."
    elif (
        action == "preset" and control.params["preset"] in context.get("telescope_presets", ()) and context["focus"] not in context.get("telescope_targets", ())
    ):
        reason = "Focus JWST or Roman first."
    elif action == "preset" and control.params["preset"].startswith("inspector_") and (context["focus"] != "VERITAS" or not context["active"].get("VERITAS")):
        reason = "Focus VERITAS H first."
    elif (
        action == "preset"
        and not context["active"].get(context["focus"], False)
        and control.params["preset"] not in ("solar_overview", "solar_system")
        and not control.params["preset"].startswith("orbit_")
    ):
        reason = f"{context['focus']} has no state at this epoch; select a covered epoch before choosing this view."
    elif action == "preset" and control.params["preset"] == "surface":
        if context["focus"] not in context["surface_targets"]:
            reason = "Select a body with a measured surface dataset."
        elif not context["terrain_ready"]:
            reason = "Wait for measured terrain readiness."
    elif action == "flyover" and control.params.get("running", True):
        if control.params.get("target", context["focus"]) not in context["surface_targets"]:
            reason = "Select a body with a measured surface dataset."
        elif not context["terrain_ready"]:
            reason = "Wait for measured terrain readiness."
    if not reason and action == "inspect":
        reason = context.get("unavailable_inspectors", {}).get(control.params.get("tool"), "")
    return {"enabled": not reason, "reason": reason}


def ocean_prerequisites(runtime):
    terrain = getattr(runtime, "terrain", None)
    selection_error = getattr(terrain, "ocean_selection_error", None)
    if selection_error:
        return {"unavailable": f"{selection_error} Select a verified ocean color manifest and an explicit observation date through the ocean action."}
    service = getattr(terrain, "ocean_service", None)
    if service is None:
        return {"unavailable": "Wait for ocean source initialization; inspect the retained failure if initialization failed."}
    if getattr(terrain, "ocean_request", None) is not None or getattr(terrain, "ocean_future", None) is not None or getattr(terrain, "ocean_apply_queue", None):
        return {"unavailable": "Wait for the current ocean material operation to finish."}
    times = service.wind.times
    epoch = np.datetime64(runtime.snapshot["clock"]["utc"], "us")
    if epoch < times[0] or epoch > times[-1]:
        return {
            "simulation_date_unavailable": f"Wind observations cover {times[0]} through {times[-1]}, outside the displayed simulation date. Use Dated ocean reference explicitly, or supply observations for this date."
        }
    return {}


def handover_target(runtime):
    """The station the recorded mission holds at the displayed epoch, the same answer the encounter's own state gives; None in flight or without a recorded mission."""
    encounter = getattr(runtime, "encounter", None)
    archive = getattr(encounter, "archive", None)
    if not getattr(encounter, "recorded", False) or archive is None:
        return None
    try:
        return archive.handover_target(float(runtime.snapshot["et"]))
    except (KeyError, TypeError, ValueError):
        return None


HANDOVER_ACTIONS = ("mission", "seek", "reseed", "encounter", "exposure", "sky", "focus")


def station_handover_steps(target):
    """The handover chapter of the target's Inspect scene without its rate and play: the recorded mission, the station dwell epoch, the proximity controller and the chase camera; the flight command sets its own rate and starts playback."""
    from .film import load_script

    chapter = load_script(f"scene_inspect_{target.lower()}_v1")["script"]["chapters"][0]
    return [(action, dict(params)) for action, params in chapter["actions"] if action in HANDOVER_ACTIONS]


def prerequisite_plan(control, context, reason):
    """What a control does first when its prerequisite is a state the observatory reaches by itself: steps to dispatch before it, a substitute action, or a stated no-op; None when the reason is a failure or a wait."""
    action, params = control.action, control.params
    encounter = context.get("encounter", {})
    solver = encounter.get("solver_owned", False)
    recorded = encounter.get("recorded", False) and not solver
    station = encounter.get("handover_target")
    focus = context.get("focus")
    telescopes = tuple(context.get("telescope_targets", ()))
    stop_encounter = ("encounter", {"running": False})
    start_encounter = ("encounter", {"running": True})
    if not reason:
        return None
    if action == "preset" and params.get("preset") in context.get("telescope_presets", ()) and focus not in telescopes and telescopes:
        target = encounter.get("target") if encounter.get("target") in telescopes else station if station in telescopes else telescopes[0]
        return {"steps": [("focus", {"target": target})], "note": f"Focused {target} first for this view."}
    if action == "preset" and str(params.get("preset", "")).startswith("inspector_") and focus != "VERITAS":
        if context.get("active", {}).get("VERITAS"):
            return {"steps": [("focus", {"target": "VERITAS"})], "note": "Focused VERITAS H first for this view."}
        if recorded and station:
            return {"steps": [start_encounter, ("focus", {"target": "VERITAS"})], "note": f"Started the encounter at the {station} station and focused VERITAS H first."}
        return None
    if action == "preset" and params.get("preset") == "surface" and focus not in context.get("surface_targets", ()) and context.get("surface_targets") and context.get("terrain_ready"):
        target = "Earth" if "Earth" in context["surface_targets"] else context["surface_targets"][0]
        return {"steps": [("focus", {"target": target})], "note": f"Focused {target}, the nearest body with a measured surface, first."}
    if solver and (action in ("year", "mode", "reseed", "seek") or action == "step" and reason.startswith("An active encounter accepts") or action == "rate" and reason.startswith("Coasting this fast")):
        return {"steps": [stop_encounter], "note": "Stopped the encounter first; VERITAS H follows the recorded mission again."}
    if action == "mission" and params.get("running", True) and reason.startswith("VERITAS H is already flying"):
        if solver:
            return {"steps": [stop_encounter], "note": "Stopped the encounter first, then flew the recorded mission."}
        return {"noop": "VERITAS H is already flying the recorded mission."}
    if action == "mission" and params.get("running") is False and reason == "No mission is running.":
        return {"noop": "No recorded mission is running; nothing to stop."}
    if action in ("mission", "encounter") and params.get("running", True) and reason == "Pause first.":
        return {"steps": [("pause", {})], "note": "Paused first."}
    if action == "encounter" and params.get("running", True) and solver and reason.startswith("Encounter already active"):
        target = encounter.get("target")
        restart = ("encounter", {"running": True, "config": f"encounter_{target.lower()}.json"}) if target else start_encounter
        return {"steps": [stop_encounter], "substitute": restart, "note": f"Stopped the running encounter first and started it again{f' at {target}' if target else ''}."}
    if action == "encounter" and params.get("running") is False and reason == "No encounter is active.":
        return {"noop": "No encounter is active; nothing to stop."}
    if action == "encounter_abort" and reason == "Initialize an encounter first.":
        return {"noop": "No encounter is active; nothing to abort."}
    if action == "encounter_recover" and reason == "Nothing to recover.":
        return {"noop": "No rejected interval to recover."}
    if action == "veritas_flight" and params.get("command") == "resume" and reason.startswith("Resume applies"):
        return {"noop": "VERITAS H is already flying its survey."}
    # tracking turns VERITAS H under its proximity controller, so in a station dwell it starts the encounter first like hand flight and the lamps
    if action in ("veritas_flight", "veritas_lamp", "veritas_strobes", "veritas_array", "track") or action == "focus" and params.get("target") == "VERITAS":
        if recorded and station and not solver:
            return {"steps": [start_encounter], "note": f"Started the encounter at the {station} station first."}
        if action == "veritas_flight" and not solver and telescopes and knob("OBS_DIRECTOR_MANUAL_HANDOVER", 1):
            # away from a station dwell, hand flight first takes VERITAS H to the station of the telescope in view, the way its Inspect scene does
            target = station if station in telescopes else focus if focus in telescopes else encounter.get("target") if encounter.get("target") in telescopes else telescopes[0]
            return {"steps": station_handover_steps(target), "note": f"Took VERITAS H to the {target} station under its proximity controller first."}
        return None
    if action == "ocean" and params.get("reference_utc") is None and context.get("ocean", {}).get("simulation_date_unavailable"):
        return {"substitute": ("ocean", {"reference_utc": "nearest"}), "note": "No wind observations cover the simulation date; showing the dated ocean reference instead."}
    return None


def operable_status(control, context):
    """The control's status, enabled with its plan when OBS_DIRECTOR_SELF_PREREQUISITES lets it reach its own prerequisite."""
    status = control_status(control, context)
    if status["enabled"] or not knob("OBS_DIRECTOR_SELF_PREREQUISITES", 0):
        return status
    plan = prerequisite_plan(control, context, status["reason"])
    if plan is None:
        return status
    return {"enabled": True, "reason": "", "plan": plan, "deferred_reason": status["reason"]}


def director_context(runtime):
    from .inspectors import inspection_prerequisites

    terrain = getattr(runtime, "terrain", None)
    factory = getattr(terrain, "factory", None)
    surface_targets = list(factory.models) if factory is not None else list(getattr(runtime, "director_surface_targets", ()))
    from .telescope_views import PRESETS

    return {
        "preset": getattr(runtime, "preset", None),
        "rate": getattr(runtime, "rate", None),
        "reference_frame": getattr(runtime, "frame", None),
        "mode": runtime.snapshot.get("mode"),
        "paths_visible": getattr(runtime, "paths_visible", None),
        "design_paths_visible": getattr(runtime, "design_paths_visible", None),
        "sky_enhanced": getattr(runtime, "sky_enhanced", None),
        "exposure_mode": getattr(runtime, "exposure_mode", None),
        "follow_enabled": getattr(runtime, "follow_enabled", None),
        "inspection_prerequisites": inspection_prerequisites(runtime),
        "ocean": ocean_prerequisites(runtime),
        "external_owner": getattr(getattr(runtime.physics, "provider", None), "mode", "builtin") != "builtin",
        "provider_transition": getattr(runtime, "provider_transition", None) is not None,
        "telescope_presets": PRESETS,
        "telescope_targets": tuple(runtime.ref.crafts),
        "actions": set(runtime.actions),
        "ready": bool(runtime.first_frame),
        "update_active": runtime.sub is not None,
        "capture_active": bool(runtime.capture_hold),
        "recording_active": bool(getattr(getattr(runtime, "recording", None), "active", False)),
        "calendar_pending": runtime.calendar_task is not None and not runtime.calendar_task.done(),
        "physics_pending": runtime.physics.future is not None,
        "focus": runtime.focus,
        "active": {
            **{name: bool(runtime.snapshot["active"][index]) for index, name in enumerate(runtime.ref.names)},
            **{name: bool(runtime.framing_active(name)) for name in (runtime.framing_targets() if hasattr(runtime, "framing_targets") else ())},
            **({"VERITAS": True} if getattr(runtime, "encounter", None) and runtime.encounter.packet else {}),
        },
        "encounter_failure": bool(getattr(runtime, "encounter_failure", None)),
        "encounter": {
            **{key: (getattr(getattr(runtime, "encounter", None), "packet", None) or {}).get(key) for key in ("status", "phase")},
            "lifecycle": getattr(getattr(runtime, "encounter", None), "lifecycle", None),
            "busy": bool(getattr(getattr(runtime, "encounter", None), "busy", False)),
            "active": bool(getattr(runtime, "encounter", None) and runtime.encounter.active),
            "solver_owned": bool(getattr(getattr(runtime, "encounter", None), "solver_owned", False)),
            "recorded": bool(getattr(getattr(runtime, "encounter", None), "recorded", False)),
            "mission": copy.deepcopy(getattr(getattr(runtime, "encounter", None), "mission", None)),
            "mission_archive_prepared": bool(getattr(runtime, "root", None)) and (runtime.root / "outputs/mission/veritas_mission_v1/archive/latest.json").is_file(),
            "configured": bool(getattr(getattr(runtime, "encounter", None), "selection", None)),
            "handover_target": handover_target(runtime),
            "target": getattr(getattr(runtime, "encounter", None), "target", None),
            "selection_error": getattr(getattr(runtime, "encounter", None), "selection_error", ""),
            "maximum_step_s": getattr(getattr(runtime, "encounter", None), "maximum_step_s", float("inf")),
        },
        "terrain_ready": bool(getattr(terrain, "ready", False)),
        "surface_targets": surface_targets,
        "unavailable_inspectors": dict(getattr(runtime, "unavailable_inspectors", {})),
        "playing": runtime.playing,
        "transition_active": bool(runtime.transition),
        "tour_active": bool(runtime.tour),
        "flyover_active": bool(runtime.flyover),
        "recorder_busy": bool(getattr(getattr(runtime, "recorder", None), "busy", False)),
        "profiling_active": bool(getattr(runtime, "profiling_active", False)),
        "veritas_actuators": veritas_actuator_context(runtime),
    }


def veritas_actuator_context(runtime):
    """The commanded lamp and wing state for button highlighting; before the vehicle is first posed nothing is known about its articulation."""
    actuators = getattr(getattr(runtime, "encounter", None), "actuators", None)
    if actuators is None or actuators.composed is None:
        return None
    return actuators.state()


def pointer_state():
    """Where the pointer is and which mouse buttons are down when a Director button fires, so an unexpected operator action during a film can be traced to a hand or to the interface itself."""
    try:
        import carb.input
        import omni.appwindow

        interface = carb.input.acquire_input_interface()
        mouse = omni.appwindow.get_default_app_window().get_mouse()
        coords = interface.get_mouse_coords_pixel(mouse)
        buttons = {name: bool(interface.get_mouse_value(mouse, getattr(carb.input.MouseInput, name))) for name in ("LEFT_BUTTON", "RIGHT_BUTTON", "MIDDLE_BUTTON")}
        return {"pointer_px": [float(coords[0]), float(coords[1])], "buttons": buttons}
    except Exception as error:  # noqa: BLE001 - diagnostics never block a control
        return {"error": f"{type(error).__name__}: {error}"}


def run_plan(runtime, control, plan, parameters):
    """Dispatch a control's prerequisite steps the way a film does (pause before an owner or epoch change, wait for each accepted operation), then the control or its substitute; the note goes to the activity line."""
    import omni.kit.app

    def note(text, warning=False):
        # the event suffix sets the Console level: a step that did not complete is a warning, a note is info
        runtime.activity.emit("director.prerequisite.warning" if warning else "director.prerequisite", control=control.identifier, action=control.action, note=text)
        if getattr(runtime, "activity_label", None) is not None:
            runtime.activity_label.text = text

    async def settle():
        app = omni.kit.app.get_app()
        while getattr(runtime.physics, "future", None) is not None or bool(getattr(getattr(runtime, "encounter", None), "busy", False)) or getattr(runtime, "transition", None) is not None:
            await app.next_update_async()

    async def complete(result):
        app = omni.kit.app.get_app()
        if result.get("status") == "accepted":
            while True:
                operation = runtime.activity.operations.get(result["operation"], {})
                if operation.get("event") in ("action.completed", "action.failed", "action.cancelled"):
                    return operation
                await app.next_update_async()
        return result

    async def run():
        for action, params in plan.get("steps", ()):
            await settle()
            if action in ("seek", "reseed", "mission", "encounter") and runtime.playing:
                await complete(runtime.dispatch("pause", source="button"))
            outcome = await complete(runtime.dispatch(action, source="button", **params))
            if outcome.get("status") == "error" or outcome.get("event") in ("action.failed", "action.cancelled"):
                note(f"{control.display_label}: the first step {action} did not complete: {outcome.get('message', outcome.get('event'))}", warning=True)
                return outcome
        await settle()
        action, params = plan.get("substitute") or (control.action, parameters)
        outcome = await complete(runtime.dispatch(action, source="button", **params))
        if action == "rate":
            await settle()
            play_after_rate(runtime, control)
        note(plan["note"])
        return outcome

    if plan.get("noop"):
        note(plan["noop"])
        return {"status": "success", "noop": plan["noop"]}
    return {"status": "accepted", "plan": plan, "task": runtime.track_task(run(), f"director:{control.identifier}")}


def play_after_rate(runtime, control):
    """A playback-rate button moves time: paused at the press, it starts playback at the chosen rate once Play is operable (OBS_DIRECTOR_RATE_PLAYS)."""
    if not knob("OBS_DIRECTOR_RATE_PLAYS", 1) or getattr(runtime, "playing", True):
        return
    play = control_status(Control("Play", "play"), director_context(runtime))
    if play["enabled"]:
        runtime.dispatch("play", source="button")
    else:
        runtime.activity.emit("director.prerequisite", control=control.identifier, action="play", note=f"Rate set; playback waits: {play['reason']}")


def invoke_control(runtime, control):
    parameters = dict(control.params)
    # the widget's value (Set Year's year, Seek's day) is read before any prerequisite plan, which dispatches the control with these parameters
    if control.model:
        argument, model, attribute = control.model
        parameters[argument] = getattr(getattr(runtime, model), attribute)
    if knob("OBS_DIRECTOR_SELF_PREREQUISITES", 0):
        status = operable_status(control, director_context(runtime))
        if status.get("plan"):
            if getattr(runtime, "film", None) is not None:
                runtime.cancel_film(f"operator action: {control.action}")
            return run_plan(runtime, control, status["plan"], parameters)
    if getattr(runtime, "film", None) is not None:
        runtime.activity.emit("director.button_during_film", control=control.identifier, action=control.action, **pointer_state())
    result = runtime.dispatch(control.action, source="button", **parameters)
    if control.action == "rate":
        play_after_rate(runtime, control)
    if getattr(runtime, "activity_label", None) is not None and runtime.activity.last_action:
        record = runtime.activity.operations.get(runtime.activity.last_action.get("operation"), runtime.activity.last_action)
        runtime.activity_label.text = action_status(record)
    return result


def section_columns(available_width=None):
    """How many control sections sit side by side: the configured count, reduced only when the dock cannot give every section column one button width (on a 567 px half-width dock three single-button columns scroll less than one three-button column, 1680 against 1960 px measured)."""
    columns = knob("OBS_DIRECTOR_SECTION_COLUMNS", 1)
    if columns < 1:
        raise ValueError("director section columns must be positive")
    if available_width is None:
        return columns
    minimum = knob("OBS_DIRECTOR_MIN_SECTION_WIDTH", 135.0)
    if minimum <= 0:
        raise ValueError("director minimum section width must be positive")
    return max(1, min(int(columns), int(max(1.0, float(available_width)) / minimum)))


def balance_sections(sections, available_width, button_height):
    """Assign sections to the configured number of columns, always adding the next section to the shortest column by estimated height."""
    columns = section_columns(available_width)
    header = knob("OBS_DIRECTOR_SECTION_HEADER_HEIGHT", 30.0)
    width = max(1.0, available_width / columns)
    heights = [0.0] * columns
    assignment = [[] for _ in range(columns)]
    for title, controls in sections:
        minimum = max(
            (len(control.display_label) * knob("OBS_DIRECTOR_CHARACTER_WIDTH", 7.0) + knob("OBS_DIRECTOR_BUTTON_PADDING", 24.0) for control in controls),
            default=0.0,
        )
        count = len(controls)
        grid_columns = director_columns(width, minimum)
        estimate = header + ((count + grid_columns - 1) // grid_columns) * button_height
        index = min(range(columns), key=lambda i: heights[i])
        assignment[index].append((title, controls))
        heights[index] += estimate
    return assignment


def director_columns(available_width, minimum_width=None):
    maximum = knob("OBS_DIRECTOR_COLUMNS", 3)
    minimum = knob("OBS_DIRECTOR_MIN_COLUMN_WIDTH", 135.0)
    if minimum_width is not None:
        minimum = max(minimum, float(minimum_width))
    if maximum < 1 or minimum <= 0:
        raise ValueError("director columns and minimum width must be positive")
    return max(1, min(maximum, int(available_width / minimum)))


def section_height(grid_height):
    """Pixel height of a collapsable section: its header plus the rows of its grid plus the frame's own padding."""
    return float(grid_height) + knob("OBS_DIRECTOR_SECTION_HEADER_HEIGHT", 30.0) + knob("OBS_DIRECTOR_SECTION_PADDING", 4.0)


def row_pitch(button_height):
    """Vertical pitch of one grid row: the button height plus the button's own style margin, which the grid lays out but a fixed grid height would clip (measured 28 px for 24 px buttons on session f81fb3c)."""
    return float(button_height) + knob("OBS_DIRECTOR_ROW_MARGIN", 4.0)


def section_pixels(runtime, controls, button_height):
    """Pixel height a section needs at the current dock width: header plus the rows its grid will take."""
    minimum = max(
        (len(control.display_label) * knob("OBS_DIRECTOR_CHARACTER_WIDTH", 7.0) + knob("OBS_DIRECTOR_BUTTON_PADDING", 24.0) for control in controls),
        default=0.0,
    )
    available = runtime.window.width - knob("OBS_DIRECTOR_SCROLLBAR_SPACE", 20.0)
    columns = director_columns(available / section_columns(), minimum)
    return section_height(((len(controls) + columns - 1) // columns) * row_pitch(button_height))


def columns_height(runtime):
    """Pixel height of the tallest section column: its frames plus the spacing between them."""
    spacing = knob("OBS_DIRECTOR_SPACING", 4)
    heights = []
    for members in getattr(runtime, "director_column_members", []):
        frame_heights = [getattr(runtime.director_grid_frames[index].height, "value", runtime.director_grid_frames[index].height) for index in members]
        heights.append(sum(float(h) for h in frame_heights) + spacing * max(0, len(members) - 1))
    return max(heights, default=0.0)


def director_geometry(runtime):
    """Every measured Director size: window, scroll frame, content, each grid and its frame, the column stacks and the row; the numbers behind a layout finding."""

    def length(value):
        return float(getattr(value, "value", value)) if value is not None else None

    def widget(w):
        return {"height": length(getattr(w, "height", None)), "computed_height": float(getattr(w, "computed_height", 0.0)), "computed_width": float(getattr(w, "computed_width", 0.0))}

    frames = getattr(runtime, "director_grid_frames", {})
    return {
        "window_width": float(runtime.window.width),
        "frame_computed_width": float(runtime.window.frame.computed_width),
        "scroll": widget(getattr(runtime, "director_scroll", None)),
        "content": {**widget(getattr(runtime, "director_content", None)), "computed_content_height": float(getattr(getattr(runtime, "director_content", None), "computed_content_height", 0.0))},
        "sections_row": widget(getattr(runtime, "director_sections", None)),
        "column_stacks": [widget(stack) for stack in getattr(runtime, "director_column_stacks", [])],
        "column_members": getattr(runtime, "director_column_members", []),
        "grids": [
            {"index": index, "columns": int(grid.column_count), "count": count, **widget(grid), "frame": widget(frames[index]) if index in frames else None}
            for index, (grid, count) in enumerate(zip(runtime.director_grids, runtime.director_grid_counts, strict=False))
        ],
        "columns_height": columns_height(runtime),
    }


def director_headroom(runtime):
    """Pixels the scrolling frame leaves free below its content: every section now takes exactly the height of its rows, so the slack is the frame height minus the content height."""
    scroll = getattr(runtime, "director_scroll", None)
    content = getattr(runtime, "director_content", None)
    if scroll is None or content is None:
        return None
    return float(scroll.computed_height) - float(content.computed_content_height)


def photograph_caption(photograph):
    """One line naming when, of what and with which mounted camera the newest onboard photograph was taken."""
    camera = str(photograph.get("camera_path") or "").rsplit("/", 1)[-1] or "mounted camera"
    target = photograph.get("target") or "no encounter target"
    sequence = f" sequence {photograph['sequence'][:8]}" if photograph.get("sequence") else ""
    return f"{photograph['utc']} UTC, {target}, {camera}{sequence}"


def fixed_text_frame(height):
    """A frame of exactly this height with both scrollbars off, so a wrapped label inside cannot change the Director's content height."""
    import omni.ui as ui

    return ui.ScrollingFrame(
        height=height,
        width=ui.Fraction(1),
        horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
        vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
    )


def director_available_width(runtime):
    """Content width the Director lays out in: the laid-out frame width, or the window width before the first layout, less the scrollbar."""
    width = runtime.window.frame.computed_width
    if width <= 0:
        width = runtime.window.width
    return max(1.0, width - knob("OBS_DIRECTOR_SCROLLBAR_SPACE", 20.0))


def resize_director(runtime, pixel=None):
    if pixel is None:
        from omni.ui import Pixel

        pixel = Pixel
    available = director_available_width(runtime)
    width_changed = available != getattr(runtime, "director_content_width", None)
    frames = getattr(runtime, "director_grid_frames", {})
    # a grid that laid out taller than its pitch predicted grows to its measured height; the frame and the row follow, so no last row is ever clipped
    grown = False
    for index, grid in enumerate(runtime.director_grids):
        measured = float(getattr(grid, "computed_height", 0.0))
        requested = getattr(grid, "height", 0.0)
        current = float(getattr(requested, "value", requested))
        if measured > current:
            grid.height = pixel(measured)
            if index in frames:
                frames[index].height = pixel(section_height(measured))
            grown = True
    if not width_changed and not grown:
        return
    # a dock that crossed a section-width boundary is rebuilt with the section count that fits it; the grids alone cannot move sections between columns
    built = getattr(runtime, "director_section_columns", None)
    # never from inside a build: the build's own update would otherwise rebuild again (session 48d4c321 recursed until Python's limit on 2026-09-23)
    rebuild = width_changed and built is not None and section_columns(available) != built and getattr(runtime, "director_sections", None) is not None
    if rebuild and not getattr(runtime, "director_building", False):
        runtime.director_content_width = available
        build_director(runtime)
        return
    if width_changed:
        runtime.director_content_width = available
        runtime.director_content.width = pixel(available)
        widths = getattr(runtime, "director_grid_widths", [None] * len(runtime.director_grids))
        sectioned = getattr(runtime, "director_grid_sectioned", [False] * len(runtime.director_grids))
        for index, (grid, count, minimum, in_section) in enumerate(zip(runtime.director_grids, runtime.director_grid_counts, widths, sectioned, strict=False)):
            columns = director_columns(available / (built or section_columns(available)) if in_section else available, minimum)
            grid.column_count = columns
            rows = ((count + columns - 1) // columns) * row_pitch(knob("OBS_BUTTON_HEIGHT", 27))
            grid.height = pixel(rows)
            # the section frame follows its grid so a column change can neither clip the last row nor leave a blank band
            if index in frames:
                frames[index].height = pixel(section_height(rows))
    sections = getattr(runtime, "director_sections", None)
    if sections is not None and frames:
        tallest = columns_height(runtime)
        sections.height = pixel(tallest)
        for stack in getattr(runtime, "director_column_stacks", []):
            stack.height = pixel(tallest)


def veritas_controls(camera_paths=()):
    """The VERITAS H control sections: each lamp switched and aimed on its own, each wing opened, closed or folded, the vehicle flown and turned by hand, and a photograph from each mounted camera."""
    from .array_drive import closed_angle
    from .presentation import lamp_label
    from .veritas_actuators import LAMPS, WINGS

    lamp_step = knob("OBS_DIRECTOR_VERITAS_LAMP_STEP_DEG", 10.0)
    wing_step = knob("OBS_DIRECTOR_VERITAS_WING_STEP_DEG", 10.0)
    if lamp_step <= 0 or wing_step <= 0:
        raise ValueError("VERITAS H lamp and wing steps must be positive degrees")
    lamps = [Control(f"Select {lamp_label(name)}", "veritas_lamp", {"lamp": name, "select": True}) for name in LAMPS]
    lamps += [Control(f"{lamp_label(name)} light", "veritas_lamp", {"lamp": name, "on": "toggle"}) for name in LAMPS]
    lamps += [
        Control("All lamps on", "veritas_lamp", {"lamp": "all", "on": True}),
        Control("All lamps off", "veritas_lamp", {"lamp": "all", "on": False}),
        Control("Lamp pan left", "veritas_lamp", {"lamp": "selected", "pan_step_deg": lamp_step}),
        Control("Lamp pan right", "veritas_lamp", {"lamp": "selected", "pan_step_deg": -lamp_step}),
        Control("Lamp tilt up", "veritas_lamp", {"lamp": "selected", "tilt_step_deg": lamp_step}),
        Control("Lamp tilt down", "veritas_lamp", {"lamp": "selected", "tilt_step_deg": -lamp_step}),
        Control("Center lamp", "veritas_lamp", {"lamp": "selected", "center": True}),
        Control("Center all lamps", "veritas_lamp", {"lamp": "all", "center": True}),
        Control("Strobes on", "veritas_strobes", {"on": True}, help="The v3 strobe heads, fixed and aimed with the telephoto pair; the battery carries their average power at the selected duty."),
        Control("Strobes off", "veritas_strobes", {"on": False}),
    ]
    arrays = []
    for wing in WINGS:
        # aft is the closing direction, positive about +Z for the left wing and negative for the right
        aft = math.copysign(wing_step, closed_angle(wing))
        arrays += [
            Control(f"Open {wing.lower()} wing", "veritas_array", {"wing": wing, "mode": "open"}),
            Control(f"Close {wing.lower()} wing", "veritas_array", {"wing": wing, "mode": "close"}),
            Control(f"{wing} wing aft", "veritas_array", {"wing": wing, "step_deg": aft}),
            Control(f"{wing} wing fore", "veritas_array", {"wing": wing, "step_deg": -aft}),
        ]
    arrays += [Control("Open both wings", "veritas_array", {"wing": "both", "mode": "open"}), Control("Close both wings", "veritas_array", {"wing": "both", "mode": "close"})]
    flight = [
        Control(
            "Manual control",
            "veritas_flight",
            {"command": "hold"},
            help="Take VERITAS H by hand: at a station it holds where it is under the proximity controller; anywhere else it is taken to the station of the telescope in view first.",
        )
    ]
    flight += [Control(f"Fly {word}", "veritas_flight", {"command": word}) for word in ("forward", "back", "left", "right", "up", "down")]
    flight += [Control(label, "veritas_flight", {"command": command}) for label, command in (("Yaw left", "yaw_left"), ("Yaw right", "yaw_right"), ("Pitch up", "pitch_up"), ("Pitch down", "pitch_down"), ("Roll left", "roll_left"), ("Roll right", "roll_right"))]
    flight += [Control("Hold here", "veritas_flight", {"command": "hold"}), Control("Look at target", "veritas_flight", {"command": "look"}), Control("Resume survey", "veritas_flight", {"command": "resume"})]
    # the section title says Snapshots; a label repeating it with the camera name outgrew its column and drew over the next section (owner screenshot 2026-10-02)
    snapshots = [Control(path.rsplit("/", 1)[-1], "capture", {"camera_path": path}) for path in camera_paths] + [Control("Current view", "capture")]
    return {"VERITAS Lamps": lamps, "VERITAS Arrays": arrays, "VERITAS Flight": flight, "VERITAS Snapshots": snapshots}


def tracking_controls(catalogs=None, sensors=()):
    """The tracking sections: auto, off and the camera aim, a centre-in button per mounted sensor, and one button per inspection area of each loaded telescope from its semantic labels."""
    controls = [
        Control("Track auto", "track", {"mode": "auto"}),
        Control("Track off", "track", {"mode": "off"}),
        Control("Camera tracks target", "track", {"view": True}),
        Control("Camera free aim", "track", {"view": False}),
    ]
    controls += [Control(f"Center in {name}", "track", {"sensor": name}) for name in sensors]
    if sensors:
        controls.append(Control("Default sensor", "track", {"sensor": "default"}))
    groups = {"VERITAS Tracking": controls}
    groups["VERITAS Views"] = [
        Control("Sensor wall on", "sensor_wall", {"visible": True}),
        Control("Sensor wall off", "sensor_wall", {"visible": False}),
        Control("Safety zones on", "zones", {"visible": True}),
        Control("Safety zones off", "zones", {"visible": False}),
    ]
    for target, catalog in (catalogs or {}).items():
        groups[f"Track {target}"] = [Control(row["label"], "track", {"area": row["area"], "target": target}) for row in catalog["areas"]]
    return groups


def tracking_catalogs(runtime):
    """Inspection areas of every telescope the stage has loaded; a telescope whose labels cannot be read is left out and named in the activity log."""
    tracker = getattr(runtime, "tracker", None)
    if tracker is None:
        return {}
    catalogs = {}
    for target in ("JWST", "Roman"):
        try:
            catalogs[target] = tracker.catalog(target)
        except (ValueError, RuntimeError) as exc:
            runtime.activity.emit("director.track_areas.unavailable", target=target, message=f"{type(exc).__name__}: {exc}")
    return catalogs


def conditional_controls(camera_paths=(), geometry=True, thermal_paths=(), catalogs=None):
    groups = {
        "VERITAS Encounter Test": [
            Control("Fly mission", "mission", {"running": True}),
            Control("Stop mission", "mission", {"running": False}),
            Control("Initialize encounter", "encounter", {"running": True}),
            Control("Stop encounter", "encounter", {"running": False}),
            veritas_focus_control(),
            Control("VERITAS camera", "focus", {"target": "VERITAS", "preset": "inspector_camera"}),
            Control("VERITAS chase", "focus", {"target": "VERITAS", "preset": "inspector_chase"}),
            Control("Abort and retreat", "encounter_abort", {"reason": "operator requested retreat"}),
            Control(
                "Recover rejected interval", "encounter_recover", {"reason": "operator discards the rejected encounter and retains the last accepted world"}
            ),
        ]
    }
    if geometry:
        groups["VERITAS Encounter Test"] += [
            Control("Check vehicle geometry", "inspector_geometry"),
            Control("Restore vehicle geometry", "inspector_geometry", {"restore": True}),
        ]
    groups.update(veritas_controls(camera_paths))
    groups.update(tracking_controls(catalogs, tuple(path.rsplit("/", 1)[-1] for path in (*camera_paths, *thermal_paths))))
    for path in camera_paths:
        name = path.rsplit("/", 1)[-1]
        # the section is titled with the camera, so its buttons name only the action and fit one column
        groups[name] = [
            Control("View", "focus", {"target": "VERITAS", "preset": "inspector_camera", "camera_path": path}),
            Control("Capture", "capture", {"camera_path": path}),
            Control(
                "Record",
                "record_sequence",
                {"running": True, "camera_path": path, "sampling": "encounter", "frames": "survey", "step_seconds": knob("OBS_DIRECTOR_SENSOR_STEP_S", 30.0)},
            ),
            Control("Restore calibration", "camera_calibration", {"camera_path": path}),
        ]
    for path in thermal_paths:
        # an LWIR camera is imaged by the LWIR Sensor window from the target's surface thermal state, not by the renderer
        groups[path.rsplit("/", 1)[-1]] = [
            Control("Thermal view", "thermal_view", {"camera_path": path}, help="Open the LWIR Sensor window on this camera: the target in view traced live through the camera model from its published surface thermal state."),
            Control("Thermal snapshot", "thermal_snapshot", {"camera_path": path}, help="Write this camera's current frame as apparent temperature, false colour and a sidecar."),
        ]
    return groups


def declared_camera_paths(runtime):
    from .common import sha256

    encounter = getattr(runtime, "encounter", None)
    receipt = getattr(encounter, "receipt", None) or {}
    if receipt.get("cameras"):
        return tuple(receipt["cameras"]), {"source": "current encounter composition receipt"}
    record = getattr(encounter, "selection_record", None)
    if not record:
        return (), {
            "source": "no verified engineering selection",
            "unavailable": "Select a verified inspector engineering asset before listing its mount-specific controls.",
        }
    try:
        item = record["engineering"]
        path = Path(item["path"])
        if not path.is_absolute() or sha256(path) != item["sha256"]:
            raise ValueError("selected engineering checksum differs")
        engineering = json.loads(path.read_text())
        from .veritas_asset import DERIVED_SCHEMA

        if engineering["schema"] != DERIVED_SCHEMA:
            raise ValueError("selected engineering schema differs")
        from .veritas_asset import payload_camera_names

        names = [mount["name"] for mount in engineering["camera"]["mounts"]] + payload_camera_names(engineering)
        if len(names) != len(set(names)) or any(not name or "/" in name for name in names):
            raise ValueError("selected camera mount names are invalid")
        return tuple("/World/Inspector/Sensors/" + name for name in names), {
            "source": "checksummed selected engineering; mounts are declared, not initialized",
            "path": str(path),
            "sha256": item["sha256"],
        }
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return (), {"source": "rejected selected engineering", "unavailable": f"{type(exc).__name__}: {exc}"}


def catalog_section(section, control):
    if section == "Diagnostics & Capture":
        return "Capture" if control.action in ("capture", "record_sequence") else "Diagnostics"
    if section.startswith("VERITAS"):
        return "VERITAS"
    if control.params.get("camera_path"):
        return "Capture"
    return {"Context & Views": "Context Views", "Guided Visits": "Tours", "VERITAS Encounter Test": "VERITAS", "Demo Scenes": "Scenes"}.get(section, title_label(section))


def director_catalog(runtime):
    cameras, source = declared_camera_paths(runtime)
    thermal = tuple((getattr(getattr(runtime, "encounter", None), "receipt", None) or {}).get("thermal_sensors", ()))
    context = director_context(runtime)
    groups = control_groups({**runtime.config, "presets": runtime.camera_presets()}, runtime.targets(), context["surface_targets"])
    groups.update(conditional_controls(cameras, True, thermal, tracking_catalogs(runtime)))
    rows = []
    built = {control.identifier for control, widget in getattr(runtime, "director_controls", ())}
    for section, controls in groups.items():
        for control in controls:
            status = operable_status(control, context)
            if control.action == "inspector_geometry" and not (getattr(getattr(runtime, "encounter", None), "receipt", None) or {}):
                status = {"enabled": False, "reason": "Initialize a verified VERITAS H encounter before inspecting composed vehicle geometry."}
            camera_only = control.action in ("focus", "preset", "zoom", "orbit", "pan", "follow", "navigation_tool", "flyover", "tour")
            changes_time = (
                control.action in ("play", "step", "reset", "year", "seek", "mode", "reseed", "encounter", "encounter_abort", "encounter_recover", "mission", "veritas_flight", "veritas_array")
                or control.action == "track"
                and control.params.get("view") is None
                or control.action == "record_sequence"
                and control.params.get("running", True)
            )
            rows.append(
                {
                    "section": catalog_section(section, control),
                    "label": control.display_label,
                    "legacy_identifier": control.identifier,
                    "action": control.action,
                    "params": dict(control.params),
                    "input_model": control.model,
                    "help": control.help,
                    "tooltip": control_tooltip(control, status),
                    "prerequisite": status["reason"],
                    "available": status["enabled"],
                    "instantiated_in_current_director": control.identifier in built,
                    "conditional_definition": section.startswith("VERITAS") or bool(control.params.get("camera_path")),
                    "effects": {
                        "camera_or_view_control": camera_only,
                        "can_change_physical_time_or_state": changes_time,
                        "qualification": "Capture holds time; recording advancement follows its declared sampling. Tours may own exposure/renderer settings while leaving physical state unchanged.",
                    },
                    "logs": ["Isaac console", str(runtime.root / "logs/activity.jsonl")],
                    "outputs": str(runtime.root / ("outputs/sequences" if control.action == "record_sequence" else "outputs/scientific"))
                    if control.action in ("capture", "record_sequence")
                    else "Completed dispatcher result; diagnostic output paths are returned by the action.",
                    "tests": ["tests/test_director.py", "tests/test_presentation.py"],
                    "limits": "Source routing and current prerequisites only; neither native click acceptance nor mission/photometry completion is implied.",
                }
            )
    return {"schema": "observatory-director-catalog-v1", "palette": presentation_palette()["source"], "conditional_camera_source": source, "controls": rows}


LEAD_TITLES = {"Demo Scenes": "Scenes"}


def lead_groups(groups):
    """The control groups OBS_DIRECTOR_LEAD_GROUPS names, in its order, that exist in this Director; Transport always keeps its own place."""
    names = [name.strip() for name in str(knob("OBS_DIRECTOR_LEAD_GROUPS", "")).split(",") if name.strip()]
    return [name for name in names if name in groups and name != "Transport"]


def build_director(runtime):
    runtime.director_building = True
    try:
        _build_director(runtime)
    finally:
        runtime.director_building = False


def _build_director(runtime):
    import omni.ui as ui

    from .calendar_time import coordinate

    definition = json.loads((runtime.root / "outputs/terrain/latest.json").read_text())
    terrain = json.loads((Path(definition["directory"]) / "manifest.json").read_text())
    runtime.director_surface_targets = list(terrain["bodies"])
    groups = control_groups({**runtime.config, "presets": runtime.camera_presets()}, runtime.targets(), runtime.director_surface_targets)
    receipt = getattr(getattr(runtime, "encounter", None), "receipt", None) or {}
    runtime.director_camera_paths = tuple(receipt.get("cameras", ()))
    runtime.director_thermal_paths = tuple(receipt.get("thermal_sensors", ()))
    if hasattr(runtime, "encounter"):
        groups.update(conditional_controls(runtime.director_camera_paths, bool(receipt), runtime.director_thermal_paths, tracking_catalogs(runtime)))
    runtime.director_controls = []
    runtime.director_categories = {}
    runtime.director_palette = presentation_palette()["source"]
    runtime.director_hovered = set()
    runtime.director_last_context = None
    runtime.director_content_width = None
    runtime.director_grids = []
    runtime.director_grid_frames = {}
    runtime.director_grid_counts = []
    runtime.director_grid_widths = []
    runtime.director_grid_sectioned = []
    if getattr(runtime, "window", None) is None:
        runtime.window = ui.Window("Solar System Observatory", width=knob("OBS_DIRECTOR_WIDTH", 540), height=knob("OBS_DIRECTOR_HEIGHT", 1000))
    else:
        runtime.window.frame.clear()
    height = knob("OBS_BUTTON_HEIGHT", 27)
    columns = director_columns(runtime.window.width - knob("OBS_DIRECTOR_SCROLLBAR_SPACE", 20.0))

    def button(control, category="Transport"):
        def hover(entered):
            if entered:
                runtime.director_hovered.add(control.identifier)
            else:
                runtime.director_hovered.discard(control.identifier)

        widget = ui.Button(
            control.display_label,
            identifier=control.identifier,
            clicked_fn=lambda: invoke_control(runtime, control),
            mouse_hovered_fn=hover,
            height=height,
            width=ui.Fraction(1),
            tooltip=control_tooltip(control, {"reason": ""}),
            style=button_style(control, category),
        )
        runtime.director_categories[control.identifier] = category
        runtime.director_controls.append((control, widget))

    def grid(count, controls=(), in_section=False):
        minimum = max(
            (len(control.display_label) * knob("OBS_DIRECTOR_CHARACTER_WIDTH", 7.0) + knob("OBS_DIRECTOR_BUTTON_PADDING", 24.0) for control in controls),
            default=0.0,
        )
        available = runtime.window.width - knob("OBS_DIRECTOR_SCROLLBAR_SPACE", 20.0)
        columns = director_columns(available / section_columns() if in_section else available, minimum)
        widget = ui.VGrid(column_count=columns, width=ui.Fraction(1), height=ui.Pixel(((count + columns - 1) // columns) * row_pitch(height)))
        runtime.director_grids.append(widget)
        runtime.director_grid_counts.append(count)
        runtime.director_grid_widths.append(minimum)
        runtime.director_grid_sectioned.append(in_section)
        return widget

    def rows(controls, category="Transport", in_section=False):
        with grid(len(controls), controls, in_section):
            for control in controls:
                button(control, category)

    with runtime.window.frame:
        with ui.VStack(spacing=knob("OBS_DIRECTOR_SPACING", 4), width=ui.Fraction(1)):
            runtime.clock_label = ui.Label("Loading physical state...", height=knob("OBS_CLOCK_LABEL_HEIGHT", 94), word_wrap=True, width=ui.Fraction(1))
            runtime.mission_label = ui.Label("", height=0, visible=False, word_wrap=True, width=ui.Fraction(1))
            # the photograph panel shows the newest frame a mounted camera retained, with its epoch and target; hidden until the first exists
            runtime.photograph_frame = ui.CollapsableFrame("Onboard Photograph", width=ui.Fraction(1), visible=False, collapsed=False)
            with runtime.photograph_frame:
                with ui.VStack(spacing=knob("OBS_DIRECTOR_SPACING", 4), width=ui.Fraction(1)):
                    runtime.photograph_image = ui.Image(
                        "", height=knob("OBS_PHOTOGRAPH_PANEL_HEIGHT", 180), width=ui.Fraction(1), fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT
                    )
                    runtime.photograph_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
            runtime.photograph_shown = None
            with ui.ScrollingFrame(
                height=knob("OBS_ACTIVITY_LABEL_HEIGHT", 68), width=ui.Fraction(1), horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF
            ):
                runtime.activity_label = ui.Label(
                    "Every action reports its progress and errors here and in the Isaac console.", height=0, word_wrap=True, width=ui.Fraction(1)
                )
            runtime.prerequisite_label = ui.Label("", height=knob("OBS_DIRECTOR_PREREQUISITE_HEIGHT", 40), word_wrap=True, width=ui.Fraction(1))
            runtime.director_scroll = ui.ScrollingFrame(width=ui.Fraction(1), horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF)
            with runtime.director_scroll:
                with ui.VStack(spacing=knob("OBS_DIRECTOR_SPACING", 4), width=ui.Fraction(1)) as runtime.director_content:
                    # groups named in OBS_DIRECTOR_LEAD_GROUPS open the content above Transport, so a narrow demo dock shows them without scrolling
                    for lead in lead_groups(groups):
                        controls = groups.pop(lead)
                        label = LEAD_TITLES.get(lead, title_label(lead))
                        lead_palette = presentation_palette()
                        ui.Label(label, height=height, style={"color": ui_color(lead_palette["categories"].get(label, lead_palette["theme"]["accent"]))})
                        rows(controls, label)
                    transport = groups.pop("Transport")
                    palette = presentation_palette()
                    ui.Label(
                        "Transport",
                        height=height,
                        style={"color": ui_color(palette["categories"]["Transport"])},
                        tooltip="One shared transport controls accepted physical time; camera navigation remains independent.",
                    )
                    rows([control for control in transport if control.action not in ("year", "mode", "seek")])
                    year_controls = [control for control in transport if control.action == "year"]
                    with grid(1 + len(year_controls), year_controls):
                        runtime.year_model = ui.SimpleIntModel(runtime.year)
                        runtime.year_field = ui.IntField(
                            model=runtime.year_model,
                            width=ui.Fraction(1),
                            tooltip="UTC year; Set Year seeks to its January 1 (editing alone does not change simulation time)",
                        )
                        for control in year_controls:
                            button(control)
                    rows([control for control in transport if control.action == "mode"])
                    runtime.day_selection_label = ui.Label(
                        "Selected UTC day; the year-end endpoint opens the next year.",
                        height=knob("OBS_DAY_SELECTION_LABEL_HEIGHT", 42),
                        word_wrap=True,
                        width=ui.Fraction(1),
                    )
                    runtime.day_model = ui.SimpleFloatModel(coordinate(runtime.ref, runtime.et)["day"])
                    runtime.day_slider = ui.FloatSlider(
                        model=runtime.day_model,
                        min=0,
                        max=366 if calendar.isleap(runtime.year) else 365,
                        height=height,
                        width=ui.Fraction(1),
                        tooltip="Elapsed UTC day of the year; Seek To Selected Day applies it (dragging alone does not advance physics)",
                    )
                    for control in transport:
                        if control.action == "seek":
                            button(control)
                    with fixed_text_frame(knob("OBS_PATH_LEGEND_HEIGHT", 96)):
                        runtime.paths_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
                    sections = []
                    titles = {
                        "Context & Views": "Context Views",
                        "Guided Visits": "Tours",
                        "Demo Scenes": "Scenes",
                        "VERITAS Encounter Test": "VERITAS",
                        "Telescope Sky": "Telescope Sky",
                    }
                    for name, controls in groups.items():
                        if name == "Diagnostics & Capture":
                            for title, selected in (
                                ("Capture", {"capture", "record_sequence"}),
                                ("Diagnostics", {"inspect", "script_editor", "reseed", "renderer"}),
                            ):
                                sections.append((title, [control for control in controls if control.action in selected]))
                        else:
                            sections.append((titles.get(name, title_label(name)), controls))
                    palette = presentation_palette()

                    def section(title, controls):
                        category = (
                            "VERITAS"
                            if title.startswith("VERITAS")
                            else "Capture"
                            if title in runtime.director_camera_paths or any(control.params.get("camera_path") for control in controls)
                            else "Context Views"
                            if title == "Telescope Sky"
                            else title
                        )
                        accent = palette["categories"].get(category, palette["theme"]["accent"])
                        # the frame is constructed at exactly its header plus its rows: a stretched frame shares the column equally and clips a tall section under the next header, and a content-sized frame omits its own header
                        pixels = section_pixels(runtime, controls, height)
                        frame = ui.CollapsableFrame(
                            title,
                            width=ui.Fraction(1),
                            height=ui.Pixel(pixels),
                            style={
                                "CollapsableFrame": {"border_color": ui_color(accent), "border_width": 1, "color": ui_color(palette["theme"]["heading"])},
                                "CollapsableFrame.Header": {"color": ui_color(palette["theme"]["heading"])},
                            },
                        )
                        with frame:
                            with ui.VStack(width=ui.Fraction(1), height=ui.Pixel(pixels - section_height(0))):
                                rows(controls, category, in_section=True)
                        runtime.director_grid_frames[len(runtime.director_grids) - 1] = frame
                        runtime.director_column_members[-1].append(len(runtime.director_grids) - 1)

                    # sections spread over OBS_DIRECTOR_SECTION_COLUMNS balanced columns so a film dock shows every control without scrolling
                    # the same width resize_director checks against, so a build always agrees with the check that triggered it
                    assignment = balance_sections(sections, director_available_width(runtime), height)
                    # the row of columns and each column fit their content, so nothing below a section can overlap it and the scroll extent is the true content height
                    runtime.director_column_members = []
                    runtime.director_column_stacks = []
                    runtime.director_section_columns = len(assignment)
                    # the row and every column are constructed at the tallest column's height, so no column runs under the telemetry below it
                    tallest = max(
                        (
                            sum(section_pixels(runtime, controls, height) for _, controls in column) + knob("OBS_DIRECTOR_SPACING", 4) * max(0, len(column) - 1)
                            for column in assignment
                        ),
                        default=0.0,
                    )
                    with ui.HStack(spacing=knob("OBS_DIRECTOR_SPACING", 4), width=ui.Fraction(1), height=ui.Pixel(tallest)) as runtime.director_sections:
                        for column in assignment:
                            runtime.director_column_members.append([])
                            with ui.VStack(spacing=knob("OBS_DIRECTOR_SPACING", 4), width=ui.Fraction(1), height=ui.Pixel(tallest)) as stack:
                                runtime.director_column_stacks.append(stack)
                                for title, controls in column:
                                    section(title, controls)
                    # a wrapped label grows past its requested height with its text; the fixed frame keeps the Director height independent of telemetry length
                    with fixed_text_frame(knob("OBS_TELEMETRY_LABEL_HEIGHT", 280)):
                        runtime.telemetry_label = ui.Label("", height=0, word_wrap=True, width=ui.Fraction(1))
    runtime.director_headroom = lambda: director_headroom(runtime)
    update_director(runtime)
    runtime.director_inventory = [
        {
            "identifier": control.identifier,
            "label": control.display_label,
            "action": control.action,
            "params": control.params,
            "help": control.help,
            "category": runtime.director_categories[control.identifier],
        }
        for control, widget in runtime.director_controls
    ]
    runtime.activity.emit(
        "director.ready",
        controls=len(runtime.director_controls),
        surface_targets=runtime.director_surface_targets,
        feedback="persistent activity and prerequisites above scrollable controls",
        presentation_palette=runtime.director_palette,
    )


def update_director(runtime):
    if getattr(runtime, "mission_label", None) is not None:
        from .capture_status import camera_check_status

        packet = getattr(getattr(runtime, "encounter", None), "packet", None)
        text = encounter_status(packet, runtime.snapshot["et"], runtime.playing, camera_check_status(runtime)) if packet else ""
        actuators = veritas_actuator_context(runtime) if packet else None
        if actuators:
            text += "\n" + actuator_status(actuators)
        runtime.mission_label.visible = bool(text)
        if runtime.mission_label.text != text:
            runtime.mission_label.text = text
    photograph = getattr(runtime, "latest_photograph", None)
    if getattr(runtime, "photograph_frame", None) is not None and photograph is not None and photograph is not getattr(runtime, "photograph_shown", None):
        runtime.photograph_image.source_url = photograph["rgb"]
        runtime.photograph_label.text = photograph_caption(photograph)
        runtime.photograph_frame.visible = True
        runtime.photograph_shown = photograph
    receipt = getattr(getattr(runtime, "encounter", None), "receipt", None) or {}
    if hasattr(runtime, "director_camera_paths") and runtime.director_camera_paths != tuple(receipt.get("cameras", ())):
        build_director(runtime)
        return
    resize_director(runtime)
    context = director_context(runtime)
    if context == getattr(runtime, "director_last_context", None):
        return
    runtime.director_last_context = context
    unavailable = []
    for control, widget in runtime.director_controls:
        status = operable_status(control, context)
        if widget.enabled != status["enabled"]:
            widget.enabled = status["enabled"]
        tooltip = control_tooltip(control, status)
        if widget.tooltip != tooltip:
            widget.tooltip = tooltip
        widget.style = button_style(
            control, getattr(runtime, "director_categories", {}).get(control.identifier, "Transport"), status["enabled"] and selected_control(control, context)
        )
        if status["reason"] and status["reason"] not in unavailable:
            unavailable.append(status["reason"])
    text = "Unavailable controls explain their prerequisites on hover."
    if not context["ready"] or not context["update_active"] or context["recording_active"] or context["capture_active"]:
        text = " ".join(unavailable)
    elif context["profiling_active"]:
        text = "Performance measurement is active. Navigation remains available and cancels the measurement."
    if runtime.prerequisite_label.text != text:
        runtime.prerequisite_label.text = text
