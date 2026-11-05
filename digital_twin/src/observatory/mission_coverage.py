"""Audit dated target coverage before any mission transfer is solved."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import spiceypy as spice

from .common import atomic_json, knob, sha256, utc
from .inputs import fetch


def merge_intervals(intervals):
    result = []
    for start, end in sorted(intervals):
        if not np.isfinite([start, end]).all() or start > end:
            raise ValueError("coverage intervals must be finite and ordered")
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([float(start), float(end)])
    return result


def intersect_intervals(groups):
    if not groups:
        raise ValueError("common coverage requires at least one body")
    common = merge_intervals(groups[0])
    for intervals in groups[1:]:
        common = merge_intervals([(max(a, c), min(b, d)) for a, b in common for c, d in merge_intervals(intervals) if max(a, c) <= min(b, d)])
    return common


def missing_intervals(intervals, start, end):
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("requested mission interval must have finite increasing endpoints")
    result = []
    cursor = float(start)
    for lower, upper in merge_intervals(intervals):
        if upper <= cursor or lower >= end:
            continue
        if lower > cursor:
            result.append([cursor, min(lower, end)])
        cursor = max(cursor, upper)
    if cursor < end:
        result.append([cursor, float(end)])
    return result


def clock(et):
    return {
        "et_tdb_s": float(et),
        "jd_tdb": 2451545.0 + et / 86400.0,
        "utc": spice.et2utc(float(et), "ISOC", 3),
        "tdb": spice.timout(float(et), "YYYY-MM-DD HR:MN:SC.### ::TDB"),
    }


def utc_epoch(value):
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() not in (None, timedelta(0)):
        raise ValueError("mission calendar input must be UTC")
    return float(spice.str2et(instant.strftime("%Y-%m-%d %H:%M:%S.%f") + " UTC"))


def dated(intervals):
    return [{"start": clock(a), "end": clock(b), "duration_s": b - a} for a, b in intervals]


def header_segments(text, command):
    heading = text.split("Trajectory files", 1)
    if len(heading) != 2 or re.search(rf"(?m)^ Revised:.*\s{re.escape(str(command))}\s*$", text) is None:
        raise ValueError("Horizons object identity or trajectory file table is missing")
    pattern = re.compile(r"^\s*(\S+)\s+(\d{4}-[A-Za-z]{3}-\d{2} \d{2}:\d{2})\s+(\d{4}-[A-Za-z]{3}-\d{2} \d{2}:\d{2})\s*$", re.MULTILINE)
    segments = []
    for match in pattern.finditer(heading[1].split("*****", 1)[0]):
        name, start, end = match.groups()
        times = [float(spice.str2et(value + " TDB")) for value in (start, end)]
        merge_intervals([times])
        classification = "reconstructed" if "DEFINITIVE" in name else "predicted" if any(token in name for token in ("PRED", "SCHEDULE")) else "unclassified"
        segments.append({"file": name, "interval": times, "classification": classification, "source_line": match.group().strip()})
    if not segments:
        raise ValueError("Horizons trajectory table has no recognized dated segments")
    return segments


def vector_table(text, command):
    header = text.split("$$SOE", 1)[0]
    expected = (
        "Center body name: Sun (10)",
        "Output units    : KM-S",
        "Output type     : GEOMETRIC cartesian states",
        "Reference frame : Ecliptic of J2000.0",
        "JDTDB,",
    )
    if "$$SOE" not in text or "$$EOE" not in text or not all(value in header for value in expected):
        raise ValueError("Horizons vectors must be geometric heliocentric ECLIPJ2000 in KM-S and TDB")
    if re.search(rf"(?m)^Target body name:.*\({re.escape(str(command))}\)", header) is None:
        raise ValueError("Horizons vector target differs from the requested spacecraft")
    rows = csv.reader(io.StringIO(text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()))
    values = np.asarray([[float(row[0]), *[float(value) for value in row[2:8]]] for row in rows])
    if values.ndim != 2 or values.shape[1] != 7 or len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("Horizons vector samples are missing, nonfinite, duplicated or unordered")
    return values


def audit_retained(path, query):
    path = Path(path)
    audit_path = path.with_suffix(".audit.json")
    audit = json.loads(audit_path.read_text())
    source = audit["source"]
    source_path = Path(source["path"])
    if sha256(path) != audit["sha256"] or sha256(source_path) != source["sha256"]:
        raise ValueError(f"mission input checksum changed: {path}")
    if source.get("query") != query:
        raise ValueError(f"mission input query changed: {path}")
    values = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    raw = vector_table(source_path.read_text(), query["command"])
    if not np.array_equal(values, raw):
        raise ValueError(f"mission CSV no longer reproduces every raw source vector: {path}")
    if audit["rows"] != len(values) or audit["first_jd_tdb"] != values[0, 0] or audit["last_jd_tdb"] != values[-1, 0]:
        raise ValueError(f"mission input coverage sidecar changed: {path}")
    cadence = float(audit["step_s"])
    tolerance = knob("OBS_HORIZONS_TIME_AUDIT_S", 0.001)
    if not np.isfinite([cadence, tolerance]).all() or cadence <= 0 or tolerance < 0:
        raise ValueError("mission sampling cadence must be positive and audit tolerance nonnegative")
    times = (values[:, 0] - 2451545.0) * 86400.0
    gaps = np.diff(times)
    if np.any(np.abs(gaps - cadence) > tolerance):
        raise ValueError(f"mission samples contain a gap or unexpected cadence: {path}")
    return {
        "body": query["body"],
        "name": query["name"],
        "interval": [float(times[0]), float(times[-1])],
        "rows": len(values),
        "classification": query["kind"],
        "cadence_s": cadence,
        "position_norm_km": [float(np.linalg.norm(values[:, 1:4], axis=1).min()), float(np.linalg.norm(values[:, 1:4], axis=1).max())],
        "speed_norm_km_s": [float(np.linalg.norm(values[:, 4:7], axis=1).min()), float(np.linalg.norm(values[:, 4:7], axis=1).max())],
        "source": source,
        "csv": str(path),
        "csv_sha256": sha256(path),
        "audit": str(audit_path),
        "audit_sha256": sha256(audit_path),
    }


def discover_headers(queries, directory):
    records = []
    for body, command in {row["body"]: row["command"] for row in queries}.items():
        params = {"format": "text", "COMMAND": f"'{command}'", "OBJ_DATA": "'YES'", "MAKE_EPHEM": "'NO'"}
        source = fetch(
            "https://ssd.jpl.nasa.gov/api/horizons.api?" + urlencode(params),
            Path(directory) / (body + ".header.txt"),
            {"body": body, "command": command, "purpose": "current official trajectory coverage discovery; no ephemeris request"},
        )
        segments = header_segments(Path(source["path"]).read_text(), command)
        records.append(
            {"body": body, "command": command, "source": source, "segments": segments, "intervals": merge_intervals([row["interval"] for row in segments])}
        )
    return records


def fetch_boundary(header, directory, end):
    last_segment = next((row for row in reversed(header["segments"]) if row["interval"][0] < end <= row["interval"][1]), None)
    if last_segment is None:
        raise ValueError("common boundary is not inside a source trajectory segment")
    start = last_segment["interval"][0]
    params = {
        "format": "text",
        "COMMAND": str(header["command"]),
        "OBJ_DATA": "YES",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "VEC_TABLE": "2",
        "CENTER": "500@10",
        "TLIST": ",".join(f"{2451545.0 + value / 86400.0:.12f}" for value in (start, end)),
        "TLIST_TYPE": "JD",
        "TIME_TYPE": "TDB",
        "OUT_UNITS": "KM-S",
        "REF_PLANE": "ECLIPTIC",
        "REF_SYSTEM": "ICRF",
        "VEC_CORR": "NONE",
        "CSV_FORMAT": "YES",
    }
    params = {key: value if key == "format" else "'" + value + "'" for key, value in params.items()}
    source = fetch(
        "https://ssd.jpl.nasa.gov/api/horizons.api?" + urlencode(params),
        Path(directory) / (header["body"] + ".boundary.txt"),
        {"body": header["body"], "purpose": "exact official boundary state for a future engineering continuation; no extrapolation"},
    )
    text = Path(source["path"]).read_text()
    returned_segments = header_segments(text, header["command"])
    if not any(row["file"] == last_segment["file"] and row["interval"][0] <= end <= row["interval"][1] for row in returned_segments):
        raise ValueError("official trajectory segments changed after coverage discovery")
    values = vector_table(text, header["command"])
    times = (values[:, 0] - 2451545.0) * 86400.0
    tolerance = knob("OBS_HORIZONS_TIME_AUDIT_S", 0.001)
    if len(values) != 2 or np.max(np.abs(times - [start, end])) > tolerance:
        raise ValueError("Horizons boundary response does not match the discovered source epochs")
    output = Path(directory) / (header["body"] + ".boundary.csv")
    temporary = output.with_suffix(".tmp")
    np.savetxt(temporary, values, delimiter=",", header="jd_tdb,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s", comments="")
    temporary.replace(output)
    receipt = {
        "body": header["body"],
        "classification": last_segment["classification"],
        "source_segment": last_segment["file"],
        "source": source,
        "header_sha256": header["source"]["sha256"],
        "clock": clock(float(times[-1])),
        "state_heliocentric_eclipj2000_m_m_s": (values[-1, 1:] * 1000.0).tolist(),
        "frame": "ECLIPJ2000",
        "origin": "Sun",
        "time_scale": "TDB",
        "csv": str(output),
        "csv_sha256": sha256(output),
        "usage": "Initial six-state only. These two endpoints are not a validated interpolated trajectory or a post-boundary mission prediction.",
    }
    atomic_json(output.with_suffix(".json"), receipt)
    return receipt


def audit_mission_coverage(
    root,
    output,
    source_config,
    design_config,
    engineering_config,
    refresh_headers=False,
    boundary_states=False,
    start_utc=None,
    end_utc=None,
    additional_identity=None,
):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not output.is_relative_to(root / "outputs"):
        raise ValueError("coverage evidence must remain in private attempt outputs")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError("coverage result exists; use a fresh evidence directory")
    config = json.loads(Path(source_config).read_text())
    records = [audit_retained(root / "inputs/horizons" / (query["name"] + ".csv"), query) for query in config["reference_queries"]]
    for row in records:
        print(
            f"Mission source audited body={row['body']} rows={row['rows']} first={clock(row['interval'][0])['tdb']} last={clock(row['interval'][1])['tdb']} time_scale=TDB csv={row['csv']}",
            flush=True,
        )
    bodies = list(dict.fromkeys(row["body"] for row in records))
    retained = {body: merge_intervals([row["interval"] for row in records if row["body"] == body]) for body in bodies}
    common = intersect_intervals(list(retained.values()))
    headers = discover_headers(config["reference_queries"], output / "inputs") if refresh_headers else []
    available = intersect_intervals([row["intervals"] for row in headers]) if headers else []
    design = json.loads(Path(design_config).read_text())["controlled"]
    launch = utc_epoch(design["launch_utc"])
    arrival = [launch + float(days) * 86400.0 for days in design["historical_constraints"]["loi_days_after_launch"]]
    arrival_overlap = intersect_intervals([available if headers else common, [arrival]])
    selected = None
    if (start_utc is None) != (end_utc is None):
        raise ValueError("mission-start-utc and mission-end-utc must be supplied together")
    if start_utc is not None:
        start, end = [utc_epoch(value) for value in (start_utc, end_utc)]
        gaps = {body: dated(missing_intervals(intervals, start, end)) for body, intervals in retained.items()}
        selected = {"start": clock(start), "end": clock(end), "retained_target_coverage_complete": not any(gaps.values()), "gaps": gaps}
    engineering = json.loads(Path(engineering_config).read_text())
    if boundary_states and not available:
        raise ValueError("boundary acquisition requires discovered common official coverage")
    boundaries = [fetch_boundary(row, output / "inputs", available[-1][1]) for row in headers] if boundary_states else []
    issues = [
        "A common dated state interval is not an accepted post-arrival orbit or a feasible transfer.",
        "Earth launch/injection and return capture six-states, finite-burn transfer propulsion, resources and maneuver constraints still require a mission specification.",
    ]
    if not arrival_overlap:
        issues.append(
            "Available common target coverage does not overlap even the historical Roman insertion-window estimate; a validated controlled Roman continuation is required before selecting a post-arrival mission."
        )
    report = {
        "schema": "observatory-mission-coverage-v1",
        "utc": utc(),
        "status": "prerequisites_unresolved",
        "input_audit": "passed",
        "scope": "Target numerical coverage and source-boundary provenance only; no mission feasibility, dynamics or stationkeeping acceptance.",
        "records": records,
        "retained_by_body": {body: dated(intervals) for body, intervals in retained.items()},
        "retained_common": dated(common),
        "current_official_headers": headers,
        "current_official_common": dated(available) if headers else None,
        "historical_arrival_window": {
            "body": design["body"],
            "interval": dated([arrival])[0],
            "source": design["historical_constraints"]["source"],
            "qualification": "Historical design window, not a measured arrival or a validated current mission event.",
        },
        "arrival_window_common_overlap": dated(arrival_overlap),
        "selected_interval": selected,
        "boundary_states": boundaries,
        "engineering_propulsion_scope": engineering["propulsion"]["scope"],
        "unresolved": issues,
        "excluded_inputs": {
            "mission_design_index": str(root / "outputs/mission_design/latest.json"),
            "reason": "Independently dated illustrative design curves and unaccepted propagated candidates do not extend official target coverage.",
        },
        "identity": {str(Path(path).resolve()): sha256(path) for path in (source_config, design_config, engineering_config, __file__)},
    }
    report["identity"].update(additional_identity or {})
    atomic_json(output / "result.json", report)
    print(f"Mission coverage audit complete input_audit={report['input_audit']} mission_status={report['status']} result={output / 'result.json'}", flush=True)
    return report
