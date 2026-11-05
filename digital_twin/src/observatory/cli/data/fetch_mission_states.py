"""Retrieve audited numerical mission references without extending their coverage."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, kernel_directory, knob, sha256
from observatory.inputs import fetch

p = argparse.ArgumentParser()
p.add_argument("--attempt", required=True, type=Path)
p.add_argument("--audit-coverage", action="store_true", help="Audit retained states and common mission coverage without changing active ephemerides")
p.add_argument("--output-directory", type=Path, help="Fresh private evidence directory for the coverage audit")
p.add_argument("--refresh-headers", action="store_true", help="Retain current official spacecraft trajectory-coverage headers")
p.add_argument("--boundary-states", action="store_true", help="Acquire exact position and velocity for every target at the last common official epoch")
p.add_argument("--mission-start-utc")
p.add_argument("--mission-end-utc")
a = p.parse_args()
if a.audit_coverage:
    if a.output_directory is None:
        p.error("--audit-coverage requires --output-directory")
    if a.boundary_states and not a.refresh_headers:
        p.error("--boundary-states requires --refresh-headers")
    if (a.mission_start_utc is None) != (a.mission_end_utc is None):
        p.error("both mission interval endpoints are required")
    import spiceypy as spice

    from observatory.mission_coverage import audit_mission_coverage

    configuration = json.loads((a.attempt / "outputs/config.json").read_text())
    leap_kernels = [kernel_directory(a.attempt, configuration) / url.rsplit("/", 1)[-1] for url in configuration["kernel_urls"] if url.endswith(".tls")]
    if len(leap_kernels) != 1:
        raise ValueError("coverage audit requires exactly one configured leap-second kernel")
    spice.furnsh(str(leap_kernels[0]))
    identity = {str(path.resolve()): sha256(path) for path in (leap_kernels[0], Path(__file__), a.attempt / "outputs/config.json")}
    report = audit_mission_coverage(
        a.attempt,
        a.output_directory,
        study / "config/observatory/mission_sources.json",
        study / "config/observatory/design_trajectories.json",
        study / "config/observatory/veritas_engineering.json",
        a.refresh_headers,
        a.boundary_states,
        a.mission_start_utc,
        a.mission_end_utc,
        identity,
    )
    raise SystemExit(0)
if a.output_directory or a.refresh_headers or a.boundary_states or a.mission_start_utc or a.mission_end_utc:
    p.error("coverage options require --audit-coverage")
config = json.loads((study / "config/observatory/mission_sources.json").read_text())
root = a.attempt / "inputs/horizons"
root.mkdir(parents=True, exist_ok=True)
for query in config["reference_queries"]:
    params = {
        "format": "text",
        "COMMAND": str(query["command"]),
        "OBJ_DATA": "YES",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "VEC_TABLE": "2",
        "CENTER": "500@10",
        "START_TIME": query["start"],
        "STOP_TIME": query["stop"],
        "STEP_SIZE": query["step"],
        "OUT_UNITS": "KM-S",
        "REF_PLANE": "ECLIPTIC",
        "REF_SYSTEM": "ICRF",
        "VEC_CORR": "NONE",
        "CSV_FORMAT": "YES",
    }
    params = {key: (value if key == "format" else "'" + value + "'") for key, value in params.items()}
    url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urlencode(params)
    path = root / (query["name"] + "_" + hashlib.sha256(url.encode()).hexdigest()[:12] + ".txt")
    source = fetch(url, path, {"query": query, "time_scale": "TDB", "frame": "heliocentric ECLIPJ2000", "units": "km and km/s"})
    text = path.read_text()
    if "$$SOE" not in text or "$$EOE" not in text:
        raise ValueError(f"Horizons did not return a vector table: {path}")
    rows = list(csv.reader(io.StringIO(text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip())))
    data = np.asarray([[float(row[0]), *[float(v) for v in row[2:8]]] for row in rows])
    if data.shape[1] != 7 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"invalid Horizons vector table: {path}")
    step = float(query["step"].split()[0]) * (60 if query["step"].endswith("m") else 3600)
    gaps = np.diff(data[:, 0]) * 86400
    if not np.allclose(gaps, step, rtol=0, atol=knob("OBS_HORIZONS_TIME_AUDIT_S", 0.001)):
        raise ValueError(f"nonuniform or missing Horizons samples: {path}")
    output = root / (query["name"] + ".csv")
    temporary = output.with_suffix(".part")
    with temporary.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["jd_tdb", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"])
        writer.writerows(data)
    temporary.replace(output)
    atomic_json(
        output.with_suffix(".audit.json"),
        {
            "rows": len(data),
            "duplicates": 0,
            "nonfinite": 0,
            "first_jd_tdb": data[0, 0],
            "last_jd_tdb": data[-1, 0],
            "step_s": step,
            "source": source,
            "sha256": sha256(output),
            "kind": query["kind"],
            "cleaning": "parse all returned samples; retain the original source header and numerical values",
        },
    )
    print(f"Mission reference ready: body={query['body']} query={query['name']} rows={len(data)} source={path} output={output}", flush=True)
