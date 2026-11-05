"""Retain dated reference histories and kernel-covered planetary revolutions."""

import fcntl
import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .common import atomic_json, knob, sha256, utc
from .orbit_context import frame_coordinates


def validate_reference_paths(manifest, year, config=None):
    """Verify complete frame arrays before any cache is selected or loaded."""
    manifest = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else manifest
    if manifest.get("schema") != "observatory-reference-paths-v2":
        raise ValueError("reference paths require v2 frame-aware preparation")
    if int(manifest["year"]) != int(year):
        raise ValueError("reference path selected year differs")
    source = manifest["source"]
    source_key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    if source_key != manifest["key"]:
        raise ValueError("reference path source key differs")
    if config is not None and source["config"]["bodies"] != config["bodies"]:
        raise ValueError("reference path body configuration differs")
    path = Path(manifest["path"])
    if sha256(path) != manifest["sha256"]:
        raise ValueError("reference path checksum differs")
    with np.load(path, allow_pickle=False) as data:
        calendar = np.asarray(data["et"])
        if int(data["year"]) != int(year) or len(calendar) < 2 or not np.isfinite(calendar).all() or np.any(np.diff(calendar) <= 0):
            raise ValueError("reference path calendar is invalid")
        if calendar[0] != manifest["start_et"] or calendar[-1] != manifest["end_et"]:
            raise ValueError("reference path calendar endpoints differ")
        keys = []
        for body in source["config"]["bodies"]:
            name = body["name"]
            key = name + "_cycle" if "spice_id" in body else name
            keys.append(key)
            if name not in manifest["curves"]:
                raise ValueError(f"reference path has no declared curve: {name}")
            if "spice_id" in body:
                samples = np.asarray(data[name])
                if samples.shape != (len(calendar), 3) or not np.isfinite(samples).all():
                    raise ValueError(f"invalid calendar body positions: {name}")
        keys.append("Moon_solar")
        for key in keys:
            required = [key, key + "_et", *(key + "__" + frame for frame in ("heliocentric", "earth", "moon", "sun_earth_rotating"))]
            missing = [name for name in required if name not in data]
            if missing:
                raise ValueError(f"reference path missing epoch-matched arrays: {missing}")
            epochs = np.asarray(data[key + "_et"])
            if len(epochs) < 2 or not np.isfinite(epochs).all() or np.any(np.diff(epochs) <= 0):
                raise ValueError(f"invalid trajectory epochs: {key}")
            for name in [key, *(key + "__" + frame for frame in ("heliocentric", "earth", "moon", "sun_earth_rotating"))]:
                value = np.asarray(data[name])
                if value.dtype != np.float64 or value.shape != (len(epochs), 3) or not np.isfinite(value).all():
                    raise ValueError(f"invalid frame coordinates: {name}")
        if not np.array_equal(data["Moon_solar_et"], data["Earth_cycle_et"]):
            raise ValueError("lunar solar context differs from the dated Earth cycle")
    return manifest


def validate_selected_reference_paths(root, year, config=None):
    """Read one locked, checksum-matched startup trajectory selection."""
    out = Path(root) / "outputs"
    with (out / "reference_paths.selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        manifest = validate_reference_paths(out / "reference_paths.json", year, config)
        if sha256(out / "reference_paths.npz") != manifest["sha256"]:
            raise ValueError("startup trajectory archive differs from the selected manifest")
        return manifest


def select_reference_paths(root, manifest, year, config=None, output_directory=None):
    """Preserve the prior selection and commit a verified archive/manifest pair."""
    root = Path(root).resolve()
    manifest = validate_reference_paths(manifest, year, config)
    out = Path(output_directory).resolve() if output_directory is not None else root / "outputs"
    if not out.is_relative_to(root / "outputs"):
        raise ValueError("trajectory selection output must remain inside the attempt outputs")
    out.mkdir(parents=True, exist_ok=True)
    directory = root / "outputs/reference_paths/selections" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema": "observatory-reference-path-selection-v1",
        "status": "preparing",
        "created_utc": utc(),
        "manifest": manifest,
        "selection_validator_sha256": sha256(__file__),
        "previous": [],
        "output_directory": str(out),
    }
    with (out / "reference_paths.selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("reference_paths.npz", "reference_paths.json"):
            path = out / name
            backup = directory / ("previous_" + name)
            if path.exists():
                shutil.copyfile(path, backup)
                receipt["previous"].append({"path": str(path), "backup": str(backup), "sha256": sha256(backup)})
        atomic_json(directory / "result.json", receipt)
        archive = directory / "next_reference_paths.npz"
        metadata = directory / "next_reference_paths.json"
        shutil.copyfile(manifest["path"], archive)
        atomic_json(metadata, manifest)
        if sha256(archive) != manifest["sha256"]:
            raise ValueError("staged reference path copy differs")
        try:
            archive.replace(out / "reference_paths.npz")
            metadata.replace(out / "reference_paths.json")
            validate_reference_paths(out / "reference_paths.json", year, config)
            if sha256(out / "reference_paths.npz") != manifest["sha256"]:
                raise ValueError("committed reference path pair differs")
            receipt.update(status="committed", completed_utc=utc(), selected_archive_sha256=manifest["sha256"])
            atomic_json(directory / "result.json", receipt)
        except BaseException as exc:
            for name in ("reference_paths.npz", "reference_paths.json"):
                path = out / name
                backup = directory / ("previous_" + name)
                if backup.exists():
                    rollback = directory / ("rollback_" + name)
                    shutil.copyfile(backup, rollback)
                    rollback.replace(path)
                else:
                    path.unlink(missing_ok=True)
            receipt.update(status="rolled_back", error=f"{type(exc).__name__}: {exc}")
            atomic_json(directory / "result.json", receipt)
            raise
    print(f"Reference paths selected year={year} schema={manifest['schema']} source={manifest['path']} receipt={directory / 'result.json'}", flush=True)
    return {"manifest": manifest, "receipt": str(directory / "result.json")}


def _states(target, times, origin="0"):
    import spiceypy as spice

    from .ephemeris import SPICE_LOCK

    with SPICE_LOCK:
        return np.asarray([spice.spkezr(str(target), float(t), "ECLIPJ2000", "NONE", str(origin))[0] for t in times], dtype=np.float64) * 1e3


def _coverage(reference, target):
    import spiceypy as spice

    from .ephemeris import SPICE_LOCK

    needed = {int(target), 10, 399, 301}
    intervals = {body: [] for body in needed}
    with SPICE_LOCK:
        for path in reference.kernel_paths:
            if path.suffix.lower() != ".bsp":
                continue
            objects = set(spice.spkobj(str(path)))
            for body in needed & objects:
                window = spice.spkcov(str(path), body)
                intervals[body].extend(spice.wnfetd(window, i) for i in range(spice.wncard(window)))
    common = [(-np.inf, np.inf)]
    for body, windows in intervals.items():
        if not windows:
            raise ValueError(f"no pinned SPK position coverage for body {body}")
        merged = []
        for start, end in sorted(windows):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        common = [(max(a, c), min(b, d)) for a, b in common for c, d in merged if max(a, c) < min(b, d)]
    return common


def cycle_interval(state_at, anchor, coverage, mu, phase_samples, span_factor):
    state = np.asarray(state_at(anchor), dtype=np.float64)
    r = state[:3]
    v = state[3:]
    radius = np.linalg.norm(r)
    inverse_axis = 2 / radius - np.dot(v, v) / mu
    if inverse_axis <= 0:
        raise ValueError("reference trajectory has no bound osculating-period estimate")
    period = 2 * np.pi / np.sqrt(mu * inverse_axis**3)
    axis = r / radius
    normal = np.cross(r, v)
    normal /= np.linalg.norm(normal)
    transverse = np.cross(normal, axis)
    available = [(float(a), float(b)) for a, b in coverage if a <= anchor <= b]
    if not available:
        raise ValueError("cycle anchor is outside pinned ephemeris coverage")
    low, high = max(available, key=lambda value: value[1] - value[0])
    start = max(low, min(anchor - period / 2, high - period * span_factor))
    end = min(high, start + period * span_factor)
    times = np.unique(np.r_[np.linspace(start, end, phase_samples), anchor])
    times = times[(times >= start) & (times <= end)]
    positions = np.asarray([state_at(float(t))[:3] for t in times])
    angles = np.unwrap(np.arctan2(positions @ transverse, positions @ axis))
    if np.any(np.diff(angles) <= 0):
        raise ValueError("cycle search requires a monotonic positive reference-plane revolution")
    target = max(angles[0] + 2 * np.pi, float(angles[np.flatnonzero(times == anchor)[0]]))
    complete = bool(angles[-1] >= target)
    if complete:

        def crossing(wanted):
            index = int(np.searchsorted(angles, wanted))
            if not index:
                return float(times[0])

            def phase(et):
                point = np.asarray(state_at(float(et)))[:3]
                raw = np.arctan2(np.dot(point, transverse), np.dot(point, axis))
                return raw + 2 * np.pi * np.round((wanted - raw) / (2 * np.pi)) - wanted

            return float(brentq(phase, float(times[index - 1]), float(times[index]), xtol=knob("OBS_ORBIT_CYCLE_ROOT_TOL_S", 1e-5)))

        start = crossing(target - 2 * np.pi)
        end = crossing(target)
    return {
        "start_et": float(start),
        "end_et": float(end),
        "anchor_et": float(anchor),
        "osculating_period_estimate_s": float(period),
        "complete_revolution": complete,
        "coverage_interval_et": [low, high],
        "definition": "one positive azimuth revolution in the anchor osculating plane; sampled actual ephemeris, endpoints never forced to coincide",
        "qualification": "complete phase cycle" if complete else "partial: pinned kernel coverage ends before a complete phase cycle",
    }


def _save_curve(data, key, times, states):
    sun = _states(10, times)
    earth = _states(399, times)
    moon = _states(301, times)
    data[key + "_et"] = np.asarray(times, dtype=np.float64)
    data[key] = np.asarray(states, dtype=np.float64)[:, :3]
    for frame in ("heliocentric", "earth", "moon", "sun_earth_rotating"):
        data[key + "__" + frame] = frame_coordinates(data[key], sun, earth, moon, frame)


def reference_paths(root, reference, year):
    import spiceypy as spice

    root = Path(root)
    year = int(year)
    step = knob("OBS_REFERENCE_PATH_SAMPLE_S", 21600.0)
    cycle_step = knob("OBS_ORBIT_CYCLE_SAMPLE_S", 21600.0)
    phase_samples = knob("OBS_ORBIT_CYCLE_PHASE_SAMPLES", 257)
    span_factor = knob("OBS_ORBIT_CYCLE_SEARCH_PERIODS", 1.5)
    if min(step, cycle_step) <= 0 or phase_samples < 3 or span_factor <= 1:
        raise ValueError("invalid reference path sampling or cycle search parameters")
    source = {
        "year": year,
        "sample_step_s": step,
        "cycle_sample_step_s": cycle_step,
        "phase_samples": phase_samples,
        "cycle_search_periods": span_factor,
        "cycle_root_tolerance_s": knob("OBS_ORBIT_CYCLE_ROOT_TOL_S", 1e-5),
        "config": reference.config,
        "implementation_sha256": sha256(Path(__file__)),
        "context_sha256": sha256(Path(__file__).with_name("orbit_context.py")),
        "reference_sha256": sha256(Path(__file__).with_name("ephemeris.py")),
        "spiceypy": spice.__version__,
        "kernels": {str(path): sha256(path) for path in reference.kernel_paths},
        "crafts": {
            name: {field: hashlib.sha256(np.ascontiguousarray(data[field]).tobytes()).hexdigest() for field in ("et", "position", "velocity")}
            for name, data in reference.crafts.items()
        },
    }
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    directory = root / "outputs/reference_paths" / str(year) / key
    path = directory / "paths.npz"
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and path.exists():
        manifest = json.loads(manifest_path.read_text())
        if sha256(path) != manifest["sha256"]:
            raise ValueError("reference trajectory cache checksum changed")
        validate_reference_paths(manifest, year, reference.config)
        print(f"Reference paths cache hit year={year} path={path} age_s={time.time() - path.stat().st_mtime}", flush=True)
        return manifest
    start = reference.epoch(f"{year}-01-01T00:00:00")
    end = reference.epoch(f"{year + 1}-01-01T00:00:00")
    times = np.unique(np.r_[np.arange(start, end, step), end])
    data = {"et": times, "year": np.array(year)}
    curves = {}
    print(f"Reference paths preparation calendar_year={year} calendar_samples={len(times)} full_cycles=True", flush=True)
    for body in reference.config["bodies"]:
        name = body["name"]
        if "spice_id" in body:
            data[name] = _states(body["spice_id"], times)[:, :3]
        else:
            craft = reference.crafts[name]
            craft_times = np.asarray(craft["et"])
            sun = _states(10, craft_times)
            states = np.column_stack((craft["position"], craft["velocity"])) + sun
            _save_curve(data, name, craft_times, states)
            curves[name] = {
                "kind": "dated spacecraft reference; reconstructed and predicted source segments, not active dynamics",
                "start_et": float(craft_times[0]),
                "end_et": float(craft_times[-1]),
                "samples": len(craft_times),
                "complete_revolution": None,
                "source_refinements": craft.get("refinements", []),
            }
            print(f"Reference path retained name={name} samples={len(craft_times)} start_et={craft_times[0]} end_et={craft_times[-1]}", flush=True)
    for body in reference.config["bodies"]:
        if "spice_id" not in body or body["name"] == "Sun":
            continue
        name = body["name"]
        target = body["spice_id"]
        central = 399 if name == "Moon" else 10
        mu = reference.body_mu[reference.indices["Earth" if name == "Moon" else "Sun"]] + reference.body_mu[reference.indices[name]]

        def state_at(et):
            return _states(target, [et], central)[0]

        cycle = cycle_interval(state_at, start, _coverage(reference, target), mu, phase_samples, span_factor)
        epochs = np.unique(np.r_[np.arange(cycle["start_et"], cycle["end_et"], cycle_step), cycle["end_et"], start])
        epochs = epochs[(epochs >= cycle["start_et"]) & (epochs <= cycle["end_et"])]
        _save_curve(data, name + "_cycle", epochs, _states(target, epochs))
        curves[name] = {**cycle, "kind": "pinned numerical ephemeris cycle", "central_body": "Earth" if name == "Moon" else "Sun", "samples": len(epochs)}
        print(
            f"Reference cycle ready name={name} complete={cycle['complete_revolution']} samples={len(epochs)} start_et={epochs[0]} end_et={epochs[-1]}",
            flush=True,
        )
    lunar_solar_times = data["Earth_cycle_et"]
    _save_curve(data, "Moon_solar", lunar_solar_times, _states(reference.bodies[reference.indices["Moon"]]["spice_id"], lunar_solar_times))
    _save_curve(data, "Sun_cycle", times, _states(10, times))
    curves["Sun"] = {
        "kind": "central marker in heliocentric frame; dated motion in other frames",
        "start_et": start,
        "end_et": end,
        "samples": len(times),
        "complete_revolution": None,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **data)
    path.with_suffix(".tmp").replace(path)
    manifest = {
        "schema": "observatory-reference-paths-v2",
        "path": str(path),
        "sha256": sha256(path),
        "year": year,
        "key": key,
        "source": source,
        "frame": "SSB ECLIPJ2000",
        "sample_step_s": step,
        "start_et": start,
        "end_et": end,
        "samples": len(times),
        "craft_coverage": reference.coverage(),
        "curves": curves,
        "status": "dated reference annotations; full kernel-covered planetary revolutions independent of calendar interval; no fabricated closure or unsupported future",
    }
    atomic_json(manifest_path, manifest)
    return manifest
