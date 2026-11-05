"""A mission archive whose station dwells carry the recorded first survey pass of each telescope, so the film flies one full proximity rotation at any playback rate without integrating it live."""

import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .common import atomic_json, knob, sha256, utc
from .mission_archive import SCHEMA, MissionArchive

INTERVAL_SCHEMA = "observatory-encounter-interval-v1"


def interval_row(path):
    """The end state of one recorded encounter interval, with the receipt digest it was read from."""
    raw = Path(path).read_bytes()
    record = json.loads(raw)
    if record.get("schema") != INTERVAL_SCHEMA:
        return None
    state = record["state"]
    return {
        "receipt": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "et": float(state["et"]),
        "branch": state["branch"],
        "phase": state["phase"],
        "status": state["status"],
        "survey_pass": int(state["evidence"].get("survey_pass") or 0),
        "com_state": [float(value) for value in state["com_state"]],
        "relative_com_state": [float(value) for value in state["relative_com_state"]],
        "body_to_inertial": state["body_to_inertial"],
        "mass_kg": float(state["resources"]["mass_kg"]),
        "camera_solar_elongation_deg": float(state["safety"]["camera_solar_elongation_deg"]),
        "lamps_on": list(state.get("operator", {}).get("lamps_on", [])),
    }


def first_pass(directory, branch, workers=None):
    """Every recorded interval of one encounter branch from its seed to the start of its second survey pass, the epoch its first full rotation closes."""
    paths = sorted(path for path in Path(directory).glob("*.json") if not path.name.endswith(".checkpoint.json"))
    with ProcessPoolExecutor(max_workers=workers or int(knob("OBS_SURVEY_PLAYBACK_WORKERS", 16))) as pool:
        rows = [row for row in pool.map(interval_row, paths, chunksize=32) if row is not None and row["branch"] == branch]
    rows.sort(key=lambda row: row["et"])
    if not rows or any(row["status"] != "running" for row in rows if row["survey_pass"] < 2):
        raise ValueError(f"encounter branch {branch} in {directory} has no running recorded intervals")
    closing = next((index for index, row in enumerate(rows) if row["survey_pass"] >= 2), None)
    if closing is None:
        raise ValueError(f"encounter branch {branch} in {directory} never completed its first survey pass")
    rows = rows[: closing + 1]
    spacing = np.diff([row["et"] for row in rows])
    if np.any(spacing <= 0) or np.max(spacing) > float(knob("OBS_SURVEY_PLAYBACK_MAX_GAP_S", 5.0)) + 1e-6:
        raise ValueError(f"recorded intervals of branch {branch} are not a gapless series (largest gap {np.max(spacing)} s)")
    return rows


def shadow_window(rows):
    """Where the camera turns onto the shadowed side (the Sun within 90 degrees of the boresight) and back, after the ring starts."""
    ring = next(row for row in rows if row["phase"] == "survey")
    after_ring = [row for row in rows if row["et"] >= ring["et"]]
    shadow = next(row for row in after_ring if row["camera_solar_elongation_deg"] < 90.0)
    sunlit = next(row for row in after_ring if row["et"] > shadow["et"] and row["camera_solar_elongation_deg"] >= 90.0)
    return ring["et"], shadow["et"], sunlit["et"]


def deep_shadow(photographs, start_et, end_et):
    """The longest run of recorded survey photographs inside the shadowed side in which the survey exposure sees almost no sunlit surface, so the floodlights' design exposure can run there without the frame blowing out."""
    lit = float(knob("OBS_SURVEY_DEEP_SHADOW_LIT_FRACTION", 0.015))
    highlight = float(knob("OBS_SURVEY_DEEP_SHADOW_P999", 60.0))
    best, run = [], []
    for row in sorted((row for row in photographs if start_et <= row["et"] <= end_et), key=lambda row: row["et"]):
        run = [*run, row] if row["lit_fraction"] <= lit and row["p999"] <= highlight else []
        best = run if len(run) > len(best) else best
    if len(best) < 2:
        raise ValueError("no two consecutive survey photographs on the shadowed side are dark enough for the floodlight exposure")
    return best[0]["et"], best[-1]["et"]


def survey_events(rows, target, clock, deep=None):
    """The survey's own event table: approach, ring, the shadowed side and its darkest stretch, the return to sunlight, and the closed rotation."""
    ring, shadow, sunlit = shadow_window(rows)
    events = [
        (rows[0]["et"], f"{target} survey approach start"),
        (ring, f"{target} survey ring start"),
        (shadow, f"{target} survey shadowed side"),
        *(((deep[0], f"{target} survey deep shadow"), (deep[1], f"{target} survey deep shadow end")) if deep else ()),
        (sunlit, f"{target} survey sunlit side"),
        (rows[-1]["et"], f"{target} survey full rotation"),
    ]
    return [{"et": float(et), "utc": clock(et), "event": name} for et, name in events]


def splice_surveys(base_manifest, surveys, output):
    """Write an archive equal to the base except that each named dwell is split around its recorded survey pass; the pass is served target-relative with its flown attitude."""
    base_path = Path(base_manifest).resolve()
    base = json.loads(base_path.read_text())
    if base.get("schema") != SCHEMA:
        raise ValueError("survey playback splices only a mission archive")
    engineering = json.loads(Path(base["vehicle"]["engineering"]["path"]).read_text())
    served = MissionArchive(base_path, engineering)
    data = np.load(base["states"]["path"])
    et, state, mass, segment, kinds = (np.asarray(data[key]) for key in ("et", "state_ssb_eclipj2000_m_m_s", "mass_kg", "segment", "state_kind"))
    by_dwell = {survey["dwell"]: survey for survey in surveys}
    margin = float(knob("OBS_SURVEY_PLAYBACK_JOIN_S", 1.0))
    columns = {"et": [], "state": [], "mass": [], "segment": [], "kind": [], "relative": [], "rotation": []}
    segments, events, boundaries, provenance = [], list(base.get("events", [])), list(base.get("boundaries", [])), []

    def emit(entry, rows_et, rows_state, rows_mass, rows_kind, relative=None, rotation=None):
        number = len(segments)
        count = len(rows_et)
        columns["et"].append(np.asarray(rows_et, dtype=float))
        columns["state"].append(np.asarray(rows_state, dtype=float).reshape(count, 6))
        columns["mass"].append(np.asarray(rows_mass, dtype=float))
        columns["segment"].append(np.full(count, number, dtype=np.int16))
        columns["kind"].extend(str(kind) for kind in rows_kind)
        columns["relative"].append(np.full((count, 6), np.nan) if relative is None else np.asarray(relative, dtype=float))
        columns["rotation"].append(np.full((count, 3, 3), np.nan) if rotation is None else np.asarray(rotation, dtype=float))
        segments.append({**entry, "index": number, "start_et": float(rows_et[0]), "end_et": float(rows_et[-1]), "samples": int(count)})

    for number, entry in enumerate(base["segments"]):
        rows = np.flatnonzero(segment == number)
        survey = by_dwell.get(entry["name"])
        if survey is None:
            emit(copy.deepcopy(entry), et[rows], state[rows], mass[rows], kinds[rows])
            continue
        recorded = survey["rows"]
        start, end = recorded[0]["et"], recorded[-1]["et"]
        if not (et[rows[0]] < start - margin and end + margin < et[rows[-1]]):
            raise ValueError(f"survey of {survey['target']} ({start}..{end}) does not lie inside {entry['name']}")
        before = rows[et[rows] < start - margin]
        after = rows[et[rows] > end + margin]
        # the station hold meets the recorded pass one join margin either side, so the jump between them is confined to that margin
        hold_in, hold_out = start - margin, end + margin
        emit(
            copy.deepcopy(entry),
            [*et[before], hold_in],
            [*state[before], served.state_at(hold_in)],
            [*mass[before], served.mass_at(hold_in)],
            [*kinds[before], "hold"],
        )
        emit(
            {
                "name": f"survey_{survey['target'].lower()}",
                "kind": f"recorded proximity survey of {survey['target']}: its first full rotation as the development encounter flew it (the retained B5 survey), served target-relative for display",
                "owner": "recorded_proximity_survey",
                "relative_to": survey["target"],
                "source": survey["source"],
                "events": {"target": survey["target"], **{row["event"]: row["utc"] for row in survey["events"]}},
            },
            [row["et"] for row in recorded],
            [row["com_state"] for row in recorded],
            [row["mass_kg"] for row in recorded],
            ["survey"] * len(recorded),
            relative=[row["relative_com_state"] for row in recorded],
            rotation=[row["body_to_inertial"] for row in recorded],
        )
        emit(
            {**copy.deepcopy(entry), "name": f"{entry['name']}_after_survey"},
            [hold_out, *et[after]],
            [served.state_at(hold_out), *state[after]],
            [served.mass_at(hold_out), *mass[after]],
            ["hold", *kinds[after]],
        )
        for label, hold_et, row in ((f"{entry['name']} to survey_{survey['target'].lower()}", hold_in, recorded[0]), (f"survey_{survey['target'].lower()} to {entry['name']}_after_survey", hold_out, recorded[-1])):
            gap = served.state_at(hold_et) - np.asarray(row["com_state"])
            boundaries.append({"boundary": label, "position_gap_m": float(np.linalg.norm(gap[:3])), "velocity_gap_m_s": float(np.linalg.norm(gap[3:])), "join_s": margin})
        events.extend(survey["events"])
        provenance.append({"target": survey["target"], "dwell": entry["name"], "source": survey["source"], "samples": len(recorded), "start_et": start, "end_et": end})
    missing = set(by_dwell) - {entry["name"] for entry in base["segments"]}
    if missing:
        raise ValueError(f"base archive has no dwell {sorted(missing)}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        "et": np.concatenate(columns["et"]),
        "state_ssb_eclipj2000_m_m_s": np.vstack(columns["state"]),
        "mass_kg": np.concatenate(columns["mass"]),
        "segment": np.concatenate(columns["segment"]),
        "state_kind": np.asarray(columns["kind"]),
        "relative_state_m_m_s": np.vstack(columns["relative"]),
        "body_to_inertial": np.concatenate(columns["rotation"]),
    }
    if np.any(np.diff(arrays["et"]) <= 0):
        raise ValueError("spliced archive epochs must increase strictly")
    temporary = output / "mission_states.partial.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output / "mission_states.npz")
    manifest = {
        **copy.deepcopy(base),
        "created_utc": utc(),
        "states": {"path": str(output / "mission_states.npz"), "sha256": sha256(output / "mission_states.npz"), "samples": int(len(arrays["et"]))},
        "segments": segments,
        "events": sorted(events, key=lambda row: row["et"]),
        "boundaries": boundaries,
        "attitude": f"{base['attitude']}; each survey segment keeps its flown attitude, slerped between its 5 s recorded samples",
        "interpolation": f"{base['interpolation']}; survey segments interpolate their target-relative state with the recorded relative velocities and are placed beside the live target",
        "qualification": f"{base['qualification']}; the survey segments replay recorded development encounters for display and are not a flown mission profile",
        "derived_from": {"path": str(base_path), "sha256": sha256(base_path), "identity": base["identity"]},
        "survey_playback": provenance,
    }
    manifest["identity"] = hashlib.sha256(json.dumps({key: manifest[key] for key in ("states", "segments", "vehicle")}, sort_keys=True).encode()).hexdigest()
    atomic_json(output / "mission_archive.json", manifest)
    return output / "mission_archive.json"
