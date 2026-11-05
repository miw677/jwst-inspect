"""Run a scripted film as chapters that wait for every dispatched action, keep the camera moving, and fail on any cancellation."""

import asyncio
import json
import time
import uuid
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, utc
from .frames import orbit_pose
from .launching import require_capture_render_policy
from .layout import config_dir

SCHEMA = "observatory-film-v1"
UNTIL_KINDS = ("elapsed_s", "et_at_least", "encounter_packet", "mission_event")
MOTION_KINDS = ("orbit", "none")
SKY_ROLES = ("planet", "planet_compare", "zoomed_out", "shadowed_side")
# operator actions that read state without changing it; they never interrupt a film
PASSIVE_ACTIONS = frozenset({"inspect", "state", "status"})
ENCOUNTER_COMPLETE = {"kind": "encounter_packet", "key": "status", "equals": "complete"}
# epoch and owner transitions that hold the main thread and keep loading after it returns; each waits behind a long curtain
TRANSITION_ACTIONS = ("mission", "seek", "reseed", "encounter")
# presets that frame a body or telescope at physical dimensions; every other preset is a zoomed-out framing
CLOSE_PRESETS = (
    "body",
    "limb",
    "north_pole",
    "south_pole",
    "terminator",
    "surface",
    "sunward_three_quarter",
    "optics_three_quarter",
    "shield_edge",
    "body_inspection",
    "inspector_camera",
    "inspector_chase",
)


def curtain_alpha(plan, frame):
    """Curtain opacity at one frame of its plan: a linear fade in, a black hold, a linear fade out."""
    if frame < plan["fade"]:
        return (frame + 1) / plan["fade"]
    if frame < plan["fade"] + plan["hold"]:
        return 1.0
    return max(0.0, 1.0 - (frame - plan["fade"] - plan["hold"] + 1) / plan["fade"])


def curtain_plan(fade, hold, current=None):
    """A new curtain plan; one requested while another is on screen continues from the darkness already shown instead of restarting its fade from clear."""
    plan = {"fade": fade, "hold": hold, "frame": 0, "total": 2 * fade + hold}
    if current and current["frame"] > 0:
        shown = curtain_alpha(current, current["frame"] - 1)
        start = max(0, min(fade - 1, int(np.ceil(shown * fade)) - 1))
        # the fade frames it skips join the hold, so the continued curtain covers as long as a fresh one (a shorter one bared the dark-sky camera's white Earth, graphics take 20260925T103558Z_383e214d)
        plan.update(frame=start, hold=hold + start, total=2 * fade + hold + start)
    return plan


def sky_after(actions, camera, enhanced):
    """Camera exposure mode and enhanced-sky flag once a chapter's actions have run, given the state they started from."""
    for action, params in actions:
        if action == "exposure":
            camera = params.get("mode", "daylight")
        elif action == "sky":
            enhanced = bool(params.get("enhanced", False))
    return camera, enhanced


def check_sky_rule(chapters):
    """Enforce the owner's sky rule across the script: the daylight camera and the physical sky at every close arrival, both switched on in every zoomed-out chapter, a compare chapter only after a daylight arrival; returns the per-chapter state the film will run under."""
    camera, enhanced = "daylight", False
    states = []
    previous_role = None
    for chapter in chapters:
        role = chapter.get("sky")
        if role is not None and role not in SKY_ROLES:
            raise ValueError(f"chapter {chapter['id']} sky role must be one of {SKY_ROLES}")
        focus = [params for action, params in chapter.get("actions", []) if action in ("focus", "preset")]
        camera, enhanced = sky_after(chapter.get("actions", []), camera, enhanced)
        if role is None and focus:
            role = "planet" if focus[-1].get("preset", "body") in CLOSE_PRESETS else "zoomed_out"
        if role == "planet" and (camera != "daylight" or enhanced):
            raise ValueError(
                f"chapter {chapter['id']} frames a body at physical dimensions but runs camera={camera} enhanced_sky={enhanced}; the rule is daylight camera and physical sky on arrival"
            )
        if role == "zoomed_out" and (camera != "dark_sky" or not enhanced):
            raise ValueError(
                f"chapter {chapter['id']} is zoomed out but runs camera={camera} enhanced_sky={enhanced}; the rule is dark-sky camera and enhanced sky"
            )
        if role == "planet_compare" and previous_role not in ("planet", "planet_compare"):
            raise ValueError(f"chapter {chapter['id']} compares the sky without a daylight arrival before it")
        # a telescope's shadowed side is shown at the floodlights' design exposure, a custom exposure under the physical sky, right after a daylight arrival there
        if role == "shadowed_side" and (camera != "custom" or enhanced or previous_role not in ("planet", "shadowed_side")):
            raise ValueError(f"chapter {chapter['id']} shows a shadowed side but runs camera={camera} enhanced_sky={enhanced} after {previous_role}; the rule is the custom floodlight exposure and the physical sky after a daylight arrival")
        if role == "planet_compare" and focus:
            raise ValueError(f"chapter {chapter['id']} moves the camera during a sky compare; a compare holds the framing so only the sky changes")
        states.append({"id": chapter["id"], "role": role, "camera": camera, "enhanced_sky": enhanced})
        previous_role = role or previous_role
    return states


def load_script(name):
    """Load a film script by name from the observatory configuration or by absolute path, refusing malformed chapters."""
    path = Path(name)
    if not path.is_absolute():
        path = config_dir() / (name if name.endswith(".json") else f"{name}.json")
    if not path.is_file():
        raise FileNotFoundError(f"film script not found: {path}")
    script = json.loads(path.read_text())
    if script.get("schema") != SCHEMA:
        raise ValueError(f"film script schema must be {SCHEMA}; found {script.get('schema')}")
    chapters = script.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        raise ValueError("film script needs a nonempty chapters list")
    years = script.get("years")
    if not isinstance(years, list) or not years or any(not isinstance(year, int) or isinstance(year, bool) for year in years):
        raise ValueError("film script needs a nonempty list of integer calendar years it crosses, so path pyramids can be prefetched")
    playback = script.get("playback")
    if (
        not isinstance(playback, dict)
        or not isinstance(playback.get("rate_s_per_s"), (int, float))
        or isinstance(playback.get("rate_s_per_s"), bool)
        or playback["rate_s_per_s"] <= 0
    ):
        raise ValueError("film script needs playback.rate_s_per_s, the one transport rate the whole film runs at")
    rate = float(playback["rate_s_per_s"])
    # a mission film names the other rates its chapters may set (an ascent that would pass in a frame at the cruise rate, a proximity chapter the solver bounds); every rate a chapter sets is declared here or is the cruise rate
    named = playback.get("chapter_rates", {})
    if not isinstance(named, dict) or any(not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0 for value in named.values()):
        raise ValueError("playback.chapter_rates must map names to positive seconds-per-second rates")
    allowed_rates = {rate, *(float(value) for value in named.values())}
    seen = set()
    encounter_open = False
    encounter_completed = False
    require_encounter_complete = bool(script.get("transport", {}).get("require_encounter_complete", False))
    mission_loaded = False
    for index, chapter in enumerate(chapters):
        if not isinstance(chapter, dict) or not isinstance(chapter.get("id"), str) or not chapter["id"]:
            raise ValueError(f"chapter {index} needs a string id")
        if chapter["id"] in seen:
            raise ValueError(f"duplicate chapter id {chapter['id']}")
        seen.add(chapter["id"])
        if not isinstance(chapter.get("title"), str) or not chapter["title"]:
            raise ValueError(f"chapter {chapter['id']} needs a title")
        actions = chapter.get("actions", [])
        if not isinstance(actions, list) or any(
            not (isinstance(step, list) and len(step) == 2 and isinstance(step[0], str) and isinstance(step[1], dict)) for step in actions
        ):
            raise ValueError(f"chapter {chapter['id']} actions must be [name, params] pairs")
        for action, params in actions:
            if action == "rate" and float(params.get("value", 0.0)) not in allowed_rates:
                raise ValueError(f"chapter {chapter['id']} sets rate {params.get('value')} against the film's declared playback rates {sorted(allowed_rates)}")
        if index == 0 and not any(action == "rate" for action, _ in actions):
            raise ValueError("the first chapter must set the film's playback rate so the whole film runs at the declared rate")
        for action, params in actions:
            if action == "renderer" and params.get("mode") not in ("realtime", "pathtraced"):
                raise ValueError(f"chapter {chapter['id']} renderer mode {params.get('mode')} must be realtime or pathtraced")
        # Rebase the target environment explicitly while retaining the arriving inspector state and stores.
        aligned = False
        local_seed = False
        paused = False
        for action, params in actions:
            if action == "mission":
                if params.get("running", True) and encounter_open:
                    raise ValueError(f"chapter {chapter['id']} reloads the mission while an earlier chapter's encounter is still open; stop the encounter first")
                mission_loaded = bool(params.get("running", True))
                local_seed = not mission_loaded
            elif action == "seek":
                aligned = False
                paused = True
            elif action == "reseed":
                aligned = True
                paused = True
            elif action == "play":
                paused = False
            elif action == "encounter":
                if encounter_open and require_encounter_complete and not encounter_completed:
                    raise ValueError(f"chapter {chapter['id']} replaces or stops an encounter before its complete wait")
                encounter_open = bool(params.get("running", True))
                if encounter_open:
                    encounter_completed = False
                    if mission_loaded and not aligned:
                        raise ValueError(f"chapter {chapter['id']} must explicitly reseed the environment after its last seek before handing over the recorded mission")
                    if not mission_loaded and not local_seed:
                        raise ValueError(f"chapter {chapter['id']} must load the recorded mission or explicitly stop it before a local encounter seed")
                    mission_loaded = False
        if paused and script.get("transport", {}).get("require_playing", True):
            raise ValueError(f"chapter {chapter['id']} must resume play after seeking or reseeding before its dwell")
        dwell = chapter.get("dwell", {})
        if not isinstance(dwell, dict):
            raise ValueError(f"chapter {chapter['id']} dwell must be an object")
        seconds = dwell.get("seconds", 0.0)
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds < 0:
            raise ValueError(f"chapter {chapter['id']} dwell seconds must be nonnegative")
        motion = dwell.get("motion", {"kind": "orbit"})
        if not isinstance(motion, dict) or motion.get("kind", "orbit") not in MOTION_KINDS:
            raise ValueError(f"chapter {chapter['id']} dwell motion kind must be one of {MOTION_KINDS}")
        for key in ("yaw_deg_per_s", "pitch_deg_per_s"):
            value = motion.get(key, 0.0)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"chapter {chapter['id']} dwell motion {key} must be a finite number")
        until = chapter.get("until")
        if until is not None and (not isinstance(until, dict) or until.get("kind") not in UNTIL_KINDS):
            raise ValueError(f"chapter {chapter['id']} until kind must be one of {UNTIL_KINDS}")
        if until is not None and until["kind"] == "encounter_packet":
            key = until.get("key")
            if not isinstance(key, str) or not all(key.split(".")) or "equals" not in until:
                raise ValueError(f"chapter {chapter['id']} encounter wait needs a dotted packet key and equals value")
        if until == ENCOUNTER_COMPLETE:
            if seconds != 0:
                raise ValueError(f"chapter {chapter['id']} must close immediately when the encounter completes")
            encounter_completed = True
        wait = chapter.get("wait", {})
        if not isinstance(wait, dict) or any(key not in ("terrain", "dark_sky") for key in wait):
            raise ValueError(f"chapter {chapter['id']} wait accepts only terrain and dark_sky flags")
        if seconds == 0 and until is None and motion.get("kind", "orbit") != "none":
            raise ValueError(f"chapter {chapter['id']} has motion but nothing to dwell on; give it seconds or an until condition")
    if require_encounter_complete and encounter_open and not encounter_completed:
        raise ValueError("film ends before the open encounter's complete wait")
    return {"path": str(path), "script": script, "sky_states": check_sky_rule(chapters)}


def capture_preflight(script, settings=None):
    """Require effective synchronous rendering before a film that collects scientific frames."""
    captures = [
        {"chapter": chapter["id"], "action": action, "camera_path": params.get("camera_path")}
        for chapter in script["chapters"]
        for action, params in chapter.get("actions", [])
        if action == "capture" or action == "record_sequence" and params.get("running", True)
    ]
    if not captures:
        return {"scientific_capture_required": False, "captures": [], "render_policy": None}
    if settings is None:
        import carb.settings

        settings = carb.settings.get_settings()
    try:
        policy = require_capture_render_policy(settings)
    except RuntimeError as exc:
        raise RuntimeError(f"film chapter {captures[0]['chapter']} requires scientific capture: {exc}") from exc
    return {"scientific_capture_required": True, "captures": captures, "render_policy": policy}


class Film:
    """Chapter runner with GuidedTour semantics: dispatch through the observable action path, wait for completion, dwell in motion."""

    def __init__(self, runtime, name):
        self.runtime = runtime
        self.curtain_covering = False
        loaded = load_script(name)
        self.capture_preflight = capture_preflight(loaded["script"])
        self.script_path = loaded["path"]
        self.script = loaded["script"]
        self.chapters = self.script["chapters"]
        self.sky_states = loaded["sky_states"]
        self.require_playing = bool(self.script.get("transport", {}).get("require_playing", True))
        self.index = 0
        self.action_index = 0
        self.pending = None
        self.arrived = None
        self.dwell_started = None
        self.dwell_epoch = None
        self.last_motion = None
        self.last_progress = 0.0
        self.started = time.perf_counter()
        self.history = []
        self.timeline = []
        self.dark = None
        self.phase = "actions"
        self.id = uuid.uuid4().hex
        self.future = asyncio.get_event_loop().create_future()
        self.seen_operations = set(getattr(runtime.activity, "operations", {}))
        self.directory = runtime.root / "outputs/film" / runtime.session / self.id
        atomic_json(
            self.directory / "chapters.json",
            {
                "schema": SCHEMA,
                "film": self.id,
                "session": runtime.session,
                "script_path": self.script_path,
                "title": self.script.get("title"),
                "playback": self.script["playback"],
                "sky_states": self.sky_states,
                "chapters": self.chapters,
                "require_playing": self.require_playing,
                "capture_preflight": self.capture_preflight,
                "epoch_policy": "the transport plays through chapter dwells; epoch and owner transitions pause and drain accepted work before resuming",
                "camera_policy": "every dispatched camera action completes before the next; dwells move the camera every frame",
            },
        )
        self._open_chapter(time.perf_counter())

    def state(self):
        current = self.chapters[self.index] if self.index < len(self.chapters) else None
        return {
            "id": self.id,
            "title": self.script.get("title"),
            "chapter": self.index,
            "chapters": len(self.chapters),
            "chapter_id": current["id"] if current else None,
            "chapter_title": current["title"] if current else "Complete",
            "phase": self.phase,
            "elapsed_s": time.perf_counter() - self.started,
            "dark_sky": self.dark.state() if self.dark else None,
            "playback": self._dwell_progress(time.perf_counter()),
        }

    def _dwell_progress(self, now):
        """Measure accepted simulation progress within the dwell, excluding epoch seeks."""
        elapsed = now - self.dwell_started if self.dwell_started is not None else None
        advanced = float(self.runtime.snapshot["et"]) - self.dwell_epoch if self.dwell_epoch is not None else None
        return {
            "requested_s_per_s": getattr(self.runtime, "rate", None),
            "elapsed_s": elapsed,
            "advanced_s": advanced,
            "achieved_s_per_s": advanced / elapsed if elapsed is not None and elapsed > 0 else None,
        }

    def _encounter_completion(self, now):
        """Bind successful retreat completion to the configured pass and angular requirements."""
        encounter = getattr(self.runtime, "encounter", None)
        packet = getattr(encounter, "packet", None) or {}
        if packet.get("status") != "complete" or packet.get("phase") != "retreat":
            raise RuntimeError("encounter has not completed its survey and retreat")
        evidence = packet["evidence"]
        parameters = encounter.config["parameters"]
        tolerance = float(parameters["arrival_position_tolerance_m"]) / float(evidence["survey_ring_radius_m"])
        required = float(parameters["survey_angle_rad"])
        actual = float(evidence["actual_survey_angle_rad"])
        passes = int(parameters["survey_passes"])
        aborts = sum(event.get("event") == "abort" for event in packet.get("events", []))
        if (
            not np.all(np.isfinite([actual, required, tolerance]))
            or passes <= 0
            or int(evidence["survey_passes"]) != passes
            or int(evidence["survey_pass"]) < passes
            or actual < required - tolerance
            or packet.get("reason")
            or aborts
        ):
            raise RuntimeError("encounter completion lacks all configured survey passes or has abort evidence")
        return {
            "epoch_tdb_s": float(packet["tdb_et_s"]),
            "status": packet["status"],
            "phase": packet["phase"],
            "survey_pass": int(evidence["survey_pass"]),
            "survey_passes": passes,
            "actual_survey_angle_rad": actual,
            "required_survey_angle_rad": required,
            "angle_tolerance_rad": tolerance,
            "reason": packet.get("reason"),
            "abort_events": aborts,
            "elapsed_s": now - self.started,
        }

    def _open_chapter(self, now):
        current = self.chapters[self.index]
        self.timeline.append({"chapter": self.index, "id": current["id"], "title": current["title"], "utc_start": utc(), "elapsed_start_s": now - self.started})
        self._write_timeline()
        self.runtime.activity.emit("film.chapter.started", chapter=self.index, chapter_id=current["id"], title=current["title"], film=self.id)

    def _close_chapter(self, now, outcome):
        row = self.timeline[-1]
        r = self.runtime
        expected = self.sky_states[self.index]
        # the sky the chapter actually ran under, read from the live runtime, beside what the script promised
        observed = {"camera": getattr(r, "exposure_mode", None), "enhanced_sky": bool(getattr(r, "sky_enhanced", False))}
        row.update(
            utc_end=utc(),
            elapsed_end_s=now - self.started,
            outcome=outcome,
            playback=self._dwell_progress(now),
            sky={"role": expected["role"], "expected": {"camera": expected["camera"], "enhanced_sky": expected["enhanced_sky"]}, "observed": observed},
        )
        if outcome == "completed" and (observed["camera"] != expected["camera"] or observed["enhanced_sky"] != expected["enhanced_sky"]):
            raise RuntimeError(
                f"chapter {row['id']} ended under camera={observed['camera']} enhanced_sky={observed['enhanced_sky']} against the script's {expected['camera']} {expected['enhanced_sky']}"
            )
        self._write_timeline()

    def _write_timeline(self):
        with (self.directory / "timeline.jsonl").open("w") as handle:
            for row in self.timeline:
                handle.write(json.dumps(row) + "\n")

    def restore_dark(self):
        if self.dark is None:
            return
        dark = self.dark
        self.dark = None
        result = dark.restore()
        self.history.append({"chapter": self.index, "dark_sky_restoration": result})
        self.runtime.activity.emit("film.dark_sky.restored", chapter=self.index, **result)

    def cancel(self, reason):
        if self.future.done():
            return
        self.phase = "cancelled"
        error = None
        try:
            self._lift_curtain()
            self.restore_dark()
        except BaseException as exc:
            error = exc
        finally:
            self.future.cancel()
        now = time.perf_counter()
        if self.timeline and "utc_end" not in self.timeline[-1]:
            self._close_chapter(now, f"cancelled: {reason}")
        atomic_json(
            self.directory / "result.json",
            {"status": "cancelled", "reason": reason, "restoration_error": str(error) if error else None, "state": self.state(), "history": self.history},
        )
        self.runtime.activity.emit("film.cancelled", reason=reason, film=self.id, **self.state())
        if error:
            raise error

    def _until_met(self, until, now):
        r = self.runtime
        kind = until["kind"]
        if kind == "elapsed_s":
            return now - self.dwell_started >= float(until["seconds"])
        if kind == "et_at_least":
            return r.snapshot["et"] >= float(until["et"])
        if kind == "encounter_packet":
            encounter = getattr(r, "encounter", None)
            packet = getattr(encounter, "packet", None) or {}
            if packet.get("status") not in (None, "running", "complete") or packet.get("phase") == "abort":
                raise RuntimeError(f"encounter cannot satisfy film wait: status={packet.get('status')} phase={packet.get('phase')} reason={packet.get('reason')}")
            value = packet
            for key in until["key"].split("."):
                value = value.get(key) if isinstance(value, dict) else None
            matched = value == until["equals"]
            if matched and until == ENCOUNTER_COMPLETE:
                self.timeline[-1]["encounter_completion"] = self._encounter_completion(now)
            return matched
        if kind == "mission_event":
            mission = getattr(r, "mission", None)
            if mission is None or not hasattr(mission, "event_reached"):
                raise RuntimeError("mission_event waits need the mission sequencer loaded in this runtime")
            return bool(mission.event_reached(until["event"]))
        raise ValueError(f"unknown until kind {kind}")

    def _lift_curtain(self):
        """A film that ends for any reason leaves the viewport uncovered."""
        lift = getattr(self.runtime, "lift_curtain", None)
        if callable(lift):
            lift()

    def _needs_curtain(self, action, params, chapter):
        """A curtain precedes an exposure switch to the dark-sky camera and every camera route or frame change made while that camera is on."""
        if not knob("OBS_FILM_CURTAIN", 1):
            return False
        # loading the mission, reseeding the environment and seeding an encounter hold the main thread for half a second or more (film_mission_v2 application cut, 20260925T025910Z_0ae4453c); a planned dip to black covers the held frames
        # a seek across months holds it too (0.72 s at the end of the Leg A cruise, graphics take 20260925T102133Z_6e7d6609)
        if action in TRANSITION_ACTIONS and knob("OBS_FILM_TRANSITION_CURTAIN", 1):
            return True
        # selecting the renderer reloads the RTX pipeline (0.53 s held at the start of film_mission_v3, take 20260925T095613Z_9284eb56), and entering the mounted camera replaces the viewport's optics and exposure at once (two unplanned cuts there)
        if (action == "renderer" or action in ("focus", "preset") and params.get("preset") == "inspector_camera") and knob("OBS_FILM_TRANSITION_CURTAIN", 1):
            return True
        dark = getattr(self.runtime, "exposure_mode", "daylight") == "dark_sky"
        if action == "exposure":
            return params.get("mode") == "dark_sky" and not dark
        return dark and action in ("focus", "preset", "frame")

    def _move(self, motion, now):
        r = self.runtime
        if motion.get("kind", "orbit") == "none" or self.last_motion is None:
            self.last_motion = now
            return
        dt = now - self.last_motion
        self.last_motion = now
        yaw = float(motion.get("yaw_deg_per_s", knob("OBS_FILM_DWELL_YAW_DEG_S", 2.0))) * dt
        pitch = float(motion.get("pitch_deg_per_s", 0.0)) * dt
        if yaw == 0.0 and pitch == 0.0:
            return
        eye, target, rotation = orbit_pose(r.eye, r.target, r.rotation, yaw, pitch)
        r.camera_owned = True
        r.encounter_overview_autofit = False
        r.eye, r.target, r.rotation = eye, target, rotation

    def update(self, now):
        r = self.runtime
        if self.future.done():
            return
        try:
            current = self.chapters[self.index]
            operations = getattr(r.activity, "operations", {})
            # a read-only inspection does not touch the world or the camera, so a monitor polling the session must not end the film; every mutating operator action still does
            manual = [
                row
                for key, row in operations.items()
                if key not in self.seen_operations and row.get("source") not in ("film", "recorder") and row.get("action") not in PASSIVE_ACTIONS
            ]
            self.seen_operations.update(operations)
            if manual:
                raise RuntimeError(f"operator action {manual[-1]['action']} during the film")
            if (
                self.require_playing
                and self.phase in ("dwelling", "waiting")
                and not r.playing
                and (current.get("until") != ENCOUNTER_COMPLETE or not self._until_met(current["until"], now))
            ):
                raise RuntimeError("transport stopped playing during the film; a film never pauses the world")
            if now - self.last_progress >= knob("OBS_FILM_PROGRESS_S", 2.0):
                self.last_progress = now
                r.activity.progress(self.future, **self.state())
                atomic_json(self.directory / "progress.json", self.state())
            # the camera never sits still between chapters: outside a camera blend and outside a dwell it keeps the chapter's dwell motion
            if self.phase != "dwelling" and not current.get("wait", {}).get("dark_sky"):
                if r.transition is None:
                    self._move(current.get("dwell", {}).get("motion", {"kind": "orbit"}), now)
                else:
                    self.last_motion = now
            if self.pending:
                operation = r.activity.operation(self.pending)
                if operation["event"] in ("action.failed", "action.cancelled"):
                    raise RuntimeError(f"film action did not complete: {operation['event']} {operation.get('message', '')}")
                if operation["event"] != "action.completed":
                    return
                self.history.append({"chapter": self.index, "operation": self.pending, "result": operation.get("result")})
                self.pending = None
                self.action_index += 1
            while self.action_index < len(current["actions"]):
                if r.transition is not None:
                    return
                action, params = current["actions"][self.action_index]
                if action == "encounter" and not params.get("running", True) and self.script.get("transport", {}).get("require_encounter_complete", False):
                    self._encounter_completion(now)
                if action in ("seek", "reseed", "mission", "encounter"):
                    if r.playing:
                        paused = r.dispatch("pause", source="film")
                        if paused["status"] != "success":
                            raise RuntimeError(f"film transition could not pause transport: {paused}")
                        self.history.append({"chapter": self.index, "action": "pause", "before": action, "result": paused.get("result")})
                        return
                    physics = getattr(r, "physics", None)
                    encounter = getattr(r, "encounter", None)
                    if getattr(physics, "future", None) is not None or bool(getattr(encounter, "busy", False)):
                        return
                if action in ("focus", "preset"):
                    # a film never rests the camera at a chapter edge: every blend rolls in and out unless the script says otherwise
                    params = {"ease": knob("OBS_FILM_EASE", "rolling"), **params}
                if self._needs_curtain(action, params, current) and not self.curtain_covering:
                    # the dark-sky camera's long exposure blows the frame out white when the exposure switches or a route starts at that exposure; a planned dip to black covers those frames while the camera keeps moving, and the action waits until the curtain is fully black
                    # an epoch or owner transition keeps loading after the main thread returns (0.58 s held right after the Roman approach curtain lifted, take 20260925T095613Z_9284eb56), so its curtain holds longer
                    # the mounted camera's view keeps settling for a few frames after its optics change (graphics take 20260925T103558Z_383e214d), so its entry holds as long as a transition
                    long_hold = action in TRANSITION_ACTIONS or action in ("focus", "preset") and params.get("preset") == "inspector_camera"
                    hold = {"hold_frames": int(knob("OBS_FILM_TRANSITION_CURTAIN_HOLD_FRAMES", 40))} if long_hold else {}
                    curtain = r.dispatch("curtain", source="film", **hold)
                    if curtain["status"] == "error":
                        raise RuntimeError(f"film curtain failed: {curtain.get('message')}")
                    self.history.append({"chapter": self.index, "action": "curtain", "before": action, "result": curtain.get("result")})
                    self.curtain_covering = True
                    return
                if self.curtain_covering:
                    plan = getattr(r, "curtain_plan", None)
                    if plan and plan["frame"] < plan["fade"]:
                        return
                    self.curtain_covering = False
                result = r.dispatch(action, source="film", **params)
                if result["status"] == "error":
                    raise RuntimeError(f"film action {action} failed: {result.get('message')}")
                if result["status"] == "accepted":
                    self.pending = result["operation"]
                    return
                self.history.append({"chapter": self.index, "action": action, "result": result.get("result")})
                self.action_index += 1
            wait = current.get("wait", {})
            if wait.get("dark_sky") and self.dark is None:
                import carb

                from .calibration_state import DarkSkyChapter

                self.dark = DarkSkyChapter(r, carb.settings.get_settings())
                self.dark.apply()
                self.history.append({"chapter": self.index, "dark_sky_start": self.dark.state()})
                r.activity.emit("film.dark_sky.started", chapter=self.index, **self.dark.state())
            if self.dark:
                self.dark.verify()
            if self.arrived is None:
                self.arrived = now
                self.phase = "waiting"
                if self.dark:
                    self.dark.arrived()
                r.activity.emit("film.chapter.arrived", chapter=self.index, chapter_id=current["id"], film=self.id)
            if self.dark and not self.dark.update():
                return
            if wait.get("terrain"):
                if r.terrain.failure:
                    raise RuntimeError(r.terrain.failure)
                plan = r.terrain.plan
                if not plan or plan["selection_started"] < self.arrived or not plan["desired"].issubset(r.terrain.visible):
                    return
            if self.dwell_started is None:
                self.dwell_started = now
                self.dwell_epoch = float(r.snapshot["et"])
                self.last_motion = now if self.last_motion is None else self.last_motion
                self.phase = "dwelling"
                r.activity.emit("film.chapter.dwelling", chapter=self.index, chapter_id=current["id"], wait_s=now - self.arrived, film=self.id)
            dwell = current.get("dwell", {})
            self._move(dwell.get("motion", {"kind": "orbit"}), now)
            seconds = float(dwell.get("seconds", 0.0))
            until = current.get("until")
            done = now - self.dwell_started >= seconds and (until is None or self._until_met(until, now))
            if not done:
                return
            self.restore_dark()
            self._close_chapter(now, "completed")
            self.index += 1
            self.action_index = 0
            self.arrived = None
            self.dwell_started = None
            self.dwell_epoch = None
            self.phase = "actions"
            if self.index == len(self.chapters):
                self.phase = "complete"
                self._lift_curtain()
                result = {"status": "completed", "state": self.state(), "history": self.history, "timeline": self.timeline}
                atomic_json(self.directory / "result.json", result)
                r.activity.emit("film.completed", film=self.id, chapters=len(self.chapters), elapsed_s=now - self.started)
                self.future.set_result(
                    {"path": str(self.directory / "result.json"), "timeline": str(self.directory / "timeline.jsonl"), "chapters": len(self.chapters)}
                )
                r.film = None
                return
            self._open_chapter(now)
            # the next chapter's first action leaves in the same frame so no idle frame separates chapters
            self.update(now)
        except Exception as exc:
            cleanup = None
            try:
                self._lift_curtain()
                self.restore_dark()
            except BaseException as error:
                cleanup = str(error)
            self.phase = "failed"
            if self.timeline and "utc_end" not in self.timeline[-1]:
                self._close_chapter(time.perf_counter(), f"failed: {exc}")
            atomic_json(
                self.directory / "result.json",
                {
                    "status": "failed",
                    "error": str(exc),
                    "restoration_error": cleanup,
                    "state": self.state(),
                    "history": self.history,
                    "timeline": self.timeline,
                },
            )
            self.future.set_exception(exc)
            r.film = None
