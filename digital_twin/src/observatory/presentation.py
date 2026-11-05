"""Format operator feedback while preserving complete structured evidence in the action log."""

import hashlib
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path

from .layout import package_root


@lru_cache(maxsize=1)
def presentation_palette():
    path = Path(os.environ.get("OBS_PRESENTATION_PALETTE", package_root() / "config/observatory/director_palette.json")).resolve()
    source = path.read_bytes()
    value = json.loads(source)
    if value.get("schema") != "observatory-presentation-palette-v1":
        raise ValueError("unsupported presentation palette schema")
    for group in ("targets", "theme", "categories"):
        if not isinstance(value.get(group), dict) or not value[group]:
            raise ValueError(f"empty presentation palette group: {group}")
        for name, color in value[group].items():
            if not isinstance(color, str) or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
                raise ValueError(f"invalid presentation color: {group}/{name}")
    return {**value, "source": {"path": str(path), "sha256": hashlib.sha256(source).hexdigest()}}


def target_color(name):
    color = presentation_palette()["targets"][name]
    return tuple(int(color[index : index + 2], 16) / 255 for index in (1, 3, 5))


def ui_color(value):
    red, green, blue = (int(value[index : index + 2], 16) for index in (1, 3, 5))
    return (255 << 24) | (blue << 16) | (green << 8) | red


def title_label(text):
    acronyms = {
        "jwst": "JWST",
        "veritas": "VERITAS",
        "rgb": "RGB",
        "rtx": "RTX",
        "l2": "L2",
        "utc": "UTC",
        "tdb": "TDB",
        "icrs": "ICRS",
        "usd": "USD",
        "mdl": "MDL",
        "fov": "FOV",
    }
    return re.sub(
        r"(?<![\w.])[A-Za-z][A-Za-z0-9]*",
        lambda match: acronyms.get(match[0].lower(), match[0].capitalize()),
        re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text.replace("_", " ")),
    )


# display names of targets whose runtime identifier is not their label: the inspector's full designation and the two framing targets (D-293)
TARGET_LABELS = {"VERITAS": "VERITAS H", "L2": "Sun-Earth L2", "EarthTelescopes": "Earth + Telescopes"}


def target_label(name):
    return TARGET_LABELS.get(name, name)


def lamp_label(name):
    """LeftTop reads as left top."""
    for side in ("Left", "Right"):
        if name.startswith(side):
            return f"{side.lower()} {name[len(side):].lower()}"
    return name


def actuator_status(state):
    """One line each for the VERITAS H lamps and wings as commanded and applied."""
    if not state or not state.get("articulated"):
        return ""
    lamps = ", ".join(
        f"{lamp_label(name)}{' (selected)' if row['selected'] else ''} {'on' if row['on'] else 'off'} pan {row['pan_deg']:+.0f} tilt {row['tilt_deg']:+.0f}" for name, row in state["lamps"].items()
    )
    wings = ", ".join(
        f"{name.lower()} {'closed' if row['mode'] == 'closed' else 'tracking the Sun' if row['mode'] == 'track' else 'held'}" + (f" at {row['applied_deg']:+.0f} deg" if row["applied_deg"] is not None else "")
        for name, row in state["wings"].items()
    )
    return f"Lamps: {lamps}\nWings: {wings} | power model: {state['wing_power_model']}"


def control_help(action, params):
    required = {
        "focus": ("target",),
        "rate": ("value",),
        "mode": ("mode",),
        "zoom": ("factor",),
        "orbit": ("yaw_degrees", "pitch_degrees"),
        "pan": ("horizontal", "vertical"),
        "follow": ("enabled",),
        "frame": ("frame",),
        "preset": ("preset",),
        "paths": ("visible",),
        "design_paths": ("visible",),
        "sky": ("enhanced",),
        "exposure": ("mode",),
        "renderer": ("mode",),
        "inspect": ("tool",),
        "camera_calibration": ("camera_path",),
    }
    if any(key not in params for key in required.get(action, ())):
        return f"Request {title_label(action)} through the shared dispatcher with its declared arguments; missing arguments are reported explicitly."
    camera = "Moves only the camera; simulation time and physical state are unchanged."
    if action == "focus":
        preset = params.get("preset", "body")
        target = target_label(params["target"])
        if params["target"] == "L2" and preset == "body":
            return f"Frame the circular {target} point itself with the retained JWST and Roman halo paths around it, seen obliquely in the Sun-Earth rotating frame; the camera rides on the point as Earth moves. {camera}"
        if params["target"] == "EarthTelescopes" and preset == "body":
            return f"Frame Earth, JWST and Roman together in one view from a sunward three-quarter angle, sized to the sphere that holds all three at their present positions; the camera rides on Earth. {camera}"
        if preset == "body":
            return f"Approach {target} for an external view of its geometry at true physical scale. This is distinct from the mounted onboard inspection camera. {camera}"
        if preset == "inspector_camera" and params.get("camera_path"):
            return f"Show the viewpoint of the {str(params['camera_path']).rsplit('/', 1)[-1]} camera mounted on {target}, with its own focal length, aperture and exposure. Calibrated sensor outputs require the mounted Capture or Record controls. {camera}"
        if preset == "inspector_camera":
            return f"Show the viewpoint of the first declared mounted inspection camera on {target}, including its optical and exposure settings. Calibrated sensor outputs require the mounted Capture or Record controls. {camera}"
        return f"Approach {target} using the {title_label(preset)} view at true physical scale. {camera}"
    if action == "rate":
        return (
            f"Set playback to {params['value']:g} simulated seconds per real second and start playback if paused. Applied states remain solver-owned."
        )
    if action == "step":
        return (
            f"Advance by {params['seconds']:g} simulated seconds using the selected physical provider and retained checkpoints."
            if "seconds" in params
            else "Advance one native timeline frame interval in simulated seconds; wait for its physical snapshot before completing."
        )
    if action == "mode":
        return (
            "Use labeled source-ephemeris replay for positions at the selected epoch; this changes the state provider and is not active spacecraft propagation."
            if params["mode"] == "reference"
            else "Use active numerical force integration for the selected branch; changing the provider requires a settled world and does not start playback."
        )
    if action == "zoom":
        return f"Multiply camera distance by {params['factor']:g}, preserving true object dimensions and surface clearance. {camera}"
    if action == "orbit":
        return f"Orbit the camera around its target by yaw {params['yaw_degrees']:g} degrees and pitch {params['pitch_degrees']:g} degrees. {camera}"
    if action == "pan":
        return f"Pan by horizontal {params['horizontal']:g} and vertical {params['vertical']:g} viewport-span fractions. {camera}"
    if action == "follow":
        return (
            "Track the target with the camera as accepted physical states advance. "
            if params["enabled"]
            else "Release target tracking and retain free camera navigation. "
        ) + camera
    if action == "frame":
        return f"Display trajectories in {title_label(params['frame'])} coordinates. Retain the inertial camera pose, epoch and physical state; this changes the reference origin/axes only."
    if action == "preset":
        meaning = {
            "solar_overview": "the inner solar-system context",
            "solar_system": "the outer solar-system context",
            "orbit_oblique": "an oblique view of retained orbit context",
            "orbit_top": "the top of the current trajectory frame",
            "orbit_side": "the side of the current trajectory frame",
            "body": "the selected physical body",
            "limb": "the selected body horizon",
            "north_pole": "the north pole",
            "south_pole": "the south pole",
            "terminator": "the day/night boundary",
            "surface": "a measured Earth or Moon surface location",
            "follow": "the selected target",
            "sky": "the selected target sky direction; telescope views use registered boresights",
            "sunward_three_quarter": "the telescope sunward side",
            "optics_three_quarter": "the telescope optics side",
            "shield_edge": "the sunshield edge",
            "orbital_follow": "the telescope orbital direction",
            "body_inspection": "the reconstructed telescope geometry",
            "inspector_camera": "the declared VERITAS H camera mount",
            "inspector_chase": "a chase pose behind VERITAS H",
            "inspector_overview": "both the inspector and its telescope target",
        }
        return f"Move smoothly from the current pose to {meaning.get(params['preset'], title_label(params['preset']))}. Required target coverage and terrain readiness are checked. {camera}"
    if action in ("paths", "design_paths"):
        return (
            ("Show" if params["visible"] else "Hide")
            + (
                " separately qualified engineering-prediction trajectories"
                if action == "design_paths"
                else "reference and accepted-state trajectory annotations"
            )
            + ". Pixel-width lines never change dynamics, lighting, reflections or scientific depth/labels."
        )
    if action == "sky":
        return (
            "Enable a labeled educational sky-brightness enhancement; it is not calibrated physical radiance. Physical states remain unchanged."
            if params["enhanced"]
            else "Disable educational sky enhancement and retain physical sky radiance; faint stars may need the explicitly exposed Dark-Sky Camera view. This does not reset camera exposure."
        )
    if action == "exposure":
        return f"Apply the declared {title_label(params['mode'])} camera exposure (f-number, ISO and shutter seconds). Scene radiance and physical state stay unchanged; dark-sky exposure can saturate sunlit objects."
    if action == "ocean":
        return (
            "Bind NASA water color and wind-based ocean reflectance for the simulation date, only within actual observation coverage. Observation dates and application outputs are logged; no orbital state changes."
            if params.get("reference_utc") is None
            else "Use an explicitly dated retained NASA ocean/wind reference. Its observation date is displayed separately from simulation time; this does not claim contemporaneous weather."
        )
    if action == "scene":
        return {
            "day_zero": "Back to day zero: Earth two minutes before VERITAS H liftoff, paused.",
            "demo_day": "Demo day: JWST and Roman on their L2 halos with VERITAS H at the Roman station.",
            "inspect_jwst": "Fly VERITAS H to JWST and around it on the chase camera until the survey completes.",
            "inspect_roman": "Fly VERITAS H to Roman and around it on the chase camera until the survey completes.",
        }.get(params.get("name"), "Run a Director demo scene.")
    if action == "tour":
        return (
            "Start the camera-only guided chapters from the current world state; explicit physical/exposure prerequisites still apply. Manual navigation cancels the tour, and chapters do not propel spacecraft."
            if params.get("running", True)
            else "Stop the guided camera sequence, release its owned visual settings and retain the current physical state."
        )
    if action == "flyover":
        return (
            f"Prepare measured {params.get('target', 'selected-body')} terrain and run its camera flyover. Wait for source tiles and terrain readiness; no spacecraft trajectory is changed."
            if params.get("running", True)
            else "Cancel the terrain flyover and retain the current physical state and camera takeover."
        )
    if action == "capture":
        return f"Capture synchronized RGB, depth, semantic/instance labels, camera calibration and physical metadata from {params.get('camera_path', 'the active operator camera')}. Requires a settled world and valid calibration; outputs go to the attempt scientific directory."
    if action == "record_sequence":
        return (
            f"Start a scientific sequence from {params.get('camera_path', 'the active operator camera')}, with synchronized images and state sidecars. Declared sampling controls physical advancement; pending writes apply backpressure."
            if params.get("running", True)
            else "Stop the scientific sequence and drain its accepted writes; retained captures and failure records remain in the attempt directory."
        )
    if action == "renderer":
        return f"Select RTX {'Path Traced' if params['mode'] == 'pathtraced' else 'Realtime'} rendering without changing physical state. Renderer-specific sky, solar and radiometric acceptance limits remain visible."
    if action == "inspect":
        tool = params["tool"]
        meanings = {
            "state": "physical state, branch, units, frames and epoch",
            "forces": "orbital force contributions and solver telemetry, separate from PhysX",
            "sky": "catalog alignment, exposure and source dates",
            "physics": "installed Physics Debug visualization; orbital propagation is a separate solver",
            "semantics": "the semantic-label editor for authored scene labels",
            "recorder": "the installed Synthetic Data Recorder panel without starting a recording",
            "trajectories": "retained reference and prediction provenance",
            "physics_inspector": "Physics Inspector authoring, only while the world and capture pipeline are paused and settled; finish and close its authoring mode before physical playback or scientific capture",
        }
        return f"Open or report {meanings.get(tool, tool)}. Applicability, panel readiness and output paths are reported in the Director and Isaac console."
    if action == "encounter":
        return (
            "Initialize the selected verified local VERITAS H encounter while paused; creates its physical branch and preserves input provenance. This is an encounter test, not the complete Earth round trip."
            if params.get("running", True)
            else "Stop the active local encounter after its worker settles; preserve accepted state and evidence before selecting another scenario."
        )
    if action == "mission":
        return (
            "Fly the recorded VERITAS H mission: the vehicle appears at liftoff and replays the archived ascent and transfer legs at any playback rate and in either direction; at the station, Initialize Encounter hands it to the proximity controller with the propellant the legs left. "
            + VERITAS_TRANSFER_DISCLOSURE
            + " Each leg's recorded delta-v is shown beside the reference line it was solved against, which is not a budget claim."
            if params.get("running", True)
            else "Stop following the recorded mission; the archive and its evidence stay on disk."
        )
    if action == "camera_calibration":
        return f"Explicitly restore source optics/exposure for {params['camera_path']} while paused and settled. Retain before/after evidence; this action does not silently repair a moved camera mount."
    if action == "inspector_geometry":
        return (
            "Explicitly restore source vehicle geometry overrides with a recovery receipt; physical state and mounted-camera calibration remain separate."
            if params.get("restore")
            else "Compare vehicle geometry against the verified source and retain the integrity result; no geometry or physical state is changed."
        )
    if action == "veritas_lamp":
        which = {"all": "all four VERITAS H lamps", "selected": "the selected VERITAS H lamp"}.get(params.get("lamp", "selected"), f"the {lamp_label(params.get('lamp', ''))} lamp")
        if params.get("select"):
            return f"Select {which} for the aim buttons. The lamp's power and aim are unchanged."
        if "on" in params:
            verb = {True: "Switch on", False: "Switch off", "toggle": "Switch on or off"}[params["on"]]
            return f"{verb} {which}: its LEDs glow and its beam lights the target, or both go dark. Presentation and sensor lighting only; the encounter power budget does not carry the lamp load."
        if params.get("center"):
            return f"Return {which} to its rest aim along the camera boresight."
        axis, step = ("pan", params["pan_step_deg"]) if "pan_step_deg" in params else ("tilt", params.get("tilt_step_deg", 0.0))
        toward = {("pan", True): "toward the left arm", ("pan", False): "toward the right arm", ("tilt", True): "up", ("tilt", False): "down"}[(axis, step > 0)]
        return f"Turn {which} {abs(step):g} degrees {toward} on its {'pan base' if axis == 'pan' else 'trunnion'}, inside the travel the asset declares."
    if action == "veritas_array":
        which = "both VERITAS H solar wings" if params.get("wing", "both") == "both" else f"the {params['wing'].lower()} VERITAS H solar wing"
        if params.get("mode") == "open":
            return f"Open {which} and let the drive track the Sun, as the power model assumes by default."
        if params.get("mode") == "close":
            return f"Close {which}: folded a quarter turn aft, flat over the arm's equipment bays, only its outboard face lit."
        return f"Hold {which} at its present angle {params.get('step_deg', 0.0):+g} degrees about the hinge. A proximity solver takes the new angle into its power model from the next interval."
    if action == "veritas_flight":
        command = params.get("command", "")
        flight = "VERITAS H's proximity controller flies it on its thrusters from the next interval, inside the survey ring and abort shell; Play or Step advances time."
        texts = {
            "forward": "Move the waypoint forward along the boresight",
            "back": "Move the waypoint back along the boresight",
            "left": "Move the waypoint toward the left arm",
            "right": "Move the waypoint toward the right arm",
            "up": "Move the waypoint up along the arms",
            "down": "Move the waypoint down along the arms",
            "yaw_left": "Turn the boresight toward the left arm",
            "yaw_right": "Turn the boresight toward the right arm",
            "pitch_up": "Pitch the boresight up",
            "pitch_down": "Pitch the boresight down",
            "roll_left": "Roll the arms' top toward the left",
            "roll_right": "Roll the arms' top toward the right",
            "hold": "Stop and hold station where VERITAS H is now",
            "look": "Point the boresight back at the target, or at the tracked area when tracking is on",
            "resume": "Hand VERITAS H back to its survey plan",
        }
        return f"{texts.get(command, 'Fly VERITAS H by hand')}. {flight}"
    if action == "sensor_wall":
        if params.get("select"):
            return f"Show {params['select']} as the Sensor Wall's large feed; the tracker then centres the tracked point in it."
        return (
            "Show the Sensor Wall in the Director: every inspector sensor type live at once (RGB navigation and telephoto pairs, wide and zoom LWIR, range, IMU and attitude estimate), with telemetry and performance."
            if params.get("visible", True)
            else "Hide the Sensor Wall and release its render products; the encounter and its sensors are unchanged."
        )
    if action == "zones":
        return (
            "Draw the proximity controller's safety shells around the target (keep-out at the minimum clearance, the survey ring, the abort shell) and the approach corridor. Annotation lines only; hidden in scientific captures."
            if params.get("visible", True)
            else "Hide the safety shells and the approach corridor. The controller keeps enforcing them."
        )
    if action == "track":
        turn = "VERITAS H turns on its thrusters from the next interval; every sensor is fixed to the body, so the whole vehicle turns, and a Sun hold or a plume-safe burn attitude is reported, never hidden."
        if params.get("view") is not None:
            return (
                "Keep the chase and orbit cameras aimed at the tracked point as the telescope and VERITAS H move. Moves only the camera."
                if params["view"]
                else "Release the camera's aim at the tracked point; it follows the target without re-aiming. Moves only the camera."
            )
        if params.get("mode") == "auto":
            return f"Track automatically: keep the whole telescope centred in the navigation camera, and during the survey step through each part on the inspector's side for the telephoto and zoom sensors. {turn}"
        if params.get("mode") == "off":
            return "Stop tracking: VERITAS H points its body axis at the target's bounding-box centre again, as before tracking."
        if params.get("area"):
            return f"Hold the telephoto and zoom sensors on the {str(params['area']).replace('_', ' ')} of {params.get('target', 'the target')}, its centre taken from the published semantic labels. {turn}"
        if params.get("sensor"):
            return f"Centre the tracked point in the {params['sensor']} sensor rather than the default. {turn}" if params["sensor"] != "default" else f"Return to the default sensor for the tracked point. {turn}"
        return f"Track the live target. {turn}"
    descriptions = {
        "play": "Advance physical time through the shared transport at the selected seconds-per-second rate. The displayed clock follows accepted solver snapshots.",
        "pause": "Pause the shared transport and hold the last accepted physical state after pending work settles; retain the current camera.",
        "reset": "Return the selected encounter or session scenario to its initial checkpoint after pending physical work and recording settle; this changes physical time and scenario state.",
        "year": "Seek to January 1 of the entered UTC calendar year and prepare its retained trajectory context. This changes the epoch; leap-year handling remains explicit.",
        "seek": "Seek to the selected UTC day of the displayed year through the current provider/checkpoints. The year-end endpoint enters the next year; physical time changes explicitly.",
        "navigation_tool": "Select camera navigation and disable object transform handles. Native camera gestures remain available; no physical transform is edited.",
        "script_editor": "Open a populated diagnostic Script Editor tab describing the current session and available queries; text is displayed without automatically running new commands.",
        "reseed": "Create an explicitly new built-in dynamics branch from the current epoch reference initial condition. Requires a settled world and retains the replaced branch evidence.",
        "encounter_abort": "Request the encounter controller to retreat using its actual actuators and safety limits; this changes the physical mission, not just the camera.",
        "encounter_recover": "Discard a retained rejected interval while keeping the last accepted world state and failure evidence; recovery does not certify the rejected interval.",
    }
    return descriptions.get(
        action,
        f"Request {title_label(action)} through the shared action dispatcher. Runtime prerequisites and a completed result or explicit failure are reported in the Director and Isaac console.",
    )


def button_style(control, category, selected=False):
    palette = presentation_palette()
    theme = palette["theme"]
    target = control.params.get("target")
    accent = palette["targets"].get(target, palette["categories"].get(category, theme["accent"]))
    normal = {
        "background_color": ui_color(theme["selected"] if selected else theme["panel"]),
        "border_color": ui_color(accent),
        "border_width": 2 if selected else 1,
        "border_radius": 3,
        "margin": 2,
        "padding": 4,
    }
    return {
        "Button": normal,
        "Button.Label": {"color": ui_color(theme["text"])},
        "Button:hovered": {"background_color": ui_color(theme["hover"]), "border_color": ui_color(accent)},
        "Button:pressed": {"background_color": ui_color(theme["pressed"]), "border_color": ui_color(accent)},
        "Button:disabled": {
            "background_color": ui_color(theme["background"]),
            "border_color": ui_color(accent if target in palette["targets"] else theme["border"]),
        },
        "Button.Label:disabled": {"color": ui_color(theme["disabled"])},
    }


def selected_control(control, context):
    action = control.action
    params = control.params
    if action == "focus":
        return params["target"] == context["focus"] and ("preset" not in params or params["preset"] == context.get("preset"))
    if action in ("play", "pause"):
        return bool(context["playing"]) == (action == "play")
    mappings = {
        "rate": ("value", "rate"),
        "frame": ("frame", "reference_frame"),
        "preset": ("preset", "preset"),
        "mode": ("mode", "mode"),
        "paths": ("visible", "paths_visible"),
        "design_paths": ("visible", "design_paths_visible"),
        "sky": ("enhanced", "sky_enhanced"),
        "follow": ("enabled", "follow_enabled"),
    }
    if action in mappings:
        parameter, key = mappings[action]
        return key in context and params[parameter] == context[key]
    actuators = context.get("veritas_actuators") or {}
    if action == "veritas_lamp" and actuators.get("articulated"):
        lamp = params.get("lamp")
        if params.get("select"):
            return actuators["lamps"].get(lamp, {}).get("selected", False)
        if "on" in params and lamp in actuators["lamps"]:
            return actuators["lamps"][lamp]["on"] if params["on"] == "toggle" else actuators["lamps"][lamp]["on"] == params["on"]
    if action == "veritas_array" and actuators.get("articulated") and params.get("mode") in ("open", "close"):
        wanted = "track" if params["mode"] == "open" else "closed"
        wings = actuators["wings"] if params.get("wing", "both") == "both" else {params["wing"]: actuators["wings"].get(params["wing"], {})}
        return all(row.get("mode") == wanted for row in wings.values())
    if action == "veritas_flight" and params.get("command") == "hold":
        return context.get("encounter", {}).get("phase") == "operator"
    return False


VERITAS_TRANSFER_DISCLOSURE = "The VERITAS transfer is a replay of archived trajectories, not a navigation solution."


def mission_status(packet, world_et, playing):
    """Status rows for VERITAS while the recorded mission archive serves it: leg, owner, stores, the recorded delta-v beside its reference line, and the replay disclosure."""
    summary = packet["mission"]
    segment = packet["segment"]
    resources = packet["resources"]
    lines = summary.get("legs", {}).get(packet["phase"], {}).get("allocations", {})
    stated = f"{summary['inspector_delta_v_m_s']:.1f} m/s recorded for the mission"
    if lines:
        stated += "; this leg " + ", ".join(f"{value['delta_v_m_s']:.1f} m/s recorded, {line} reference line {value['m_s']:.0f} m/s" for line, value in lines.items())
    epoch = "synchronized" if packet["et"] == world_et else "mismatch"
    upcoming = summary.get("next_event")
    rows = [
        f"VERITAS mission | {packet['phase']} | recorded {segment['owner']} segment | {'playing' if playing else 'paused'}",
        VERITAS_TRANSFER_DISCLOSURE,
        f"Mass {resources['mass_kg']:.2f} kg | hydrazine {resources.get('hydrazine_kg', 0.0):.2f} kg | cold gas {resources['propellant_kg']:.2f} kg",
        f"Inspector delta-v {stated}; upper stage {summary['upper_stage_delta_v_m_s']:.0f} m/s",
    ]
    if upcoming:
        rows.append(f"Next event: {upcoming['event']} at {upcoming['utc']} (in {(float(upcoming['et']) - float(packet['et'])) / 86400.0:.2f} days)")
    rows.append(f"World/inspector epoch {epoch} | {packet['qualification']}")
    return "\n".join(rows)


def encounter_status(packet, world_et, playing, camera_checks=None):
    if not packet:
        return ""
    if packet.get("state_kind") == "recorded":
        return mission_status(packet, world_et, playing)
    resources = packet["resources"]
    safety = packet["safety"]
    synchronized = packet["et"] == world_et
    acquisition = "eligible" if safety["camera_valid"] else "ineligible"
    epoch = "synchronized" if synchronized else "mismatch; acquisition unavailable"
    rows = [
        f"VERITAS local encounter test | {packet['phase']} | {packet['status']} | {'playing' if playing else 'paused'}",
        f"Clearance bound {safety['surface_clearance_bound_m']:.3f} m | relative speed {safety['relative_speed_m_s']:.4f} m/s",
        f"Propellant {resources['propellant_kg']:.6g} kg"
        + (f" | hydrazine {resources['hydrazine_kg']:.4g} kg" if "hydrazine_kg" in resources else "")
        + f" | battery {resources['battery_fraction']:.1%}",
    ]
    operator = packet.get("operator") or {}
    if packet["phase"] == "operator":
        turn = math.degrees(math.hypot(*operator.get("attitude_offset_rotvec_rad", [0.0, 0.0, 0.0])))
        low, high = operator.get("clearance_range_m", [float("nan"), float("nan")])
        rows.append(f"Operator flight | pointing turned {turn:.0f} deg off the target | waypoints between {low:.1f} and {high:.1f} m clearance | resume returns to {operator.get('resume_phase')}")
    arrays = (packet.get("actuators") or {}).get("solar_arrays")
    if arrays:
        power = (packet.get("actuators") or {}).get("solar_power_w")
        rows.append(f"Arrays lit {arrays['total_area_m2']:.3f} m2" + (f" | solar {power:.0f} W" if power is not None else "") + (" | wings commanded" if arrays.get("commanded") else " | wings tracking the Sun"))
    rows += [f"Modeled pointing {acquisition} | world/inspector epoch {epoch}", camera_integrity_status(camera_checks)]
    return "\n".join(rows)


def camera_integrity_status(status):
    cameras = (status or {}).get("cameras", {})
    if not cameras:
        return "Mounted source/mount/optics: not checked; pointing eligibility is separate."
    lines = []
    for path, value in cameras.items():
        name = path.rsplit("/", 1)[-1]
        check = value.get("last_integrity_check")
        attempt = value.get("last_attempt")
        if check is None:
            text = "not checked"
        else:
            history = "historical identity; " if not value["identity_matches"] else ""
            epoch = "same physical state" if value["same_physical_state"] else "earlier physical state"
            text = f"{history}last check {check['outcome']} ({epoch}, {value['age_s']:.1f} s ago)"
            if check.get("error"):
                text += f"; {check['error']['message']}"
        if attempt and attempt["outcome"] == "unavailable":
            text += f"; latest attempt unavailable: {attempt['error']['message']}"
        lines.append(f"Mount/optics {name}: {text}.")
    return "\n".join([*lines, "Checks are point-in-time; native detector acceptance remains separate."])


def action_status(record):
    event = record.get("event", "activity").removeprefix("action.")
    lines = [f"{record.get('action', 'Action')}: {event}"]
    if record.get("params"):
        lines.append("Arguments: " + json.dumps(record["params"], ensure_ascii=False, sort_keys=True))
    if record.get("message"):
        lines.append(str(record["message"]))
    if "fraction" in record and event not in ("completed", "failed", "cancelled"):
        lines.append(f"Progress: {float(record['fraction']):.1%}")
    for key in ("phase", "warning", "prerequisite"):
        if record.get(key):
            lines.append(f"{key.capitalize()}: {record[key]}")
    if event == "progress" and "elapsed_s" in record:
        lines.append(f"Elapsed: {record['elapsed_s']:.1f} s | rendered samples: {record.get('render_samples', 'unavailable')}")
    result = record.get("result")
    if isinstance(result, dict):
        for key in ("message", "warning", "prerequisite", "path", "diagnostic_script"):
            if result.get(key):
                lines.append(f"{key.replace('_', ' ').capitalize()}: {result[key]}")
    if record.get("operation"):
        lines.append("Operation: " + record["operation"])
    lines.append("Complete results and exceptions: Isaac console and activity.jsonl.")
    return "\n".join(lines)
