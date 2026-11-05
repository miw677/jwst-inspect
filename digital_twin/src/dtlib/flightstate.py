"""Flight-state service: Horizons ephemeris loading and fetching, frame and attitude math, and epoch-correct flight-stage authoring.

Horizons vector tables carry sun-centered or earth-centered J2000 ecliptic states in AU and AU per day with TDB timestamps.
Every direction this module produces stays in that ecliptic frame; the flight stage's local axes are parallel to it, so the
star dome carries the equatorial-to-ecliptic obliquity rotation and catalog right ascension and declination convert explicitly.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import time
from pathlib import Path

import numpy as np  # frame and attitude math
import pandas as pd  # ephemeris tables
import requests  # Horizons API fetch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics  # flight-stage authoring

HORIZONS_COLUMNS = ("targetname", "datetime_jd", "datetime_str", "x", "y", "z", "vx", "vy", "vz", "lighttime", "range", "range_rate")
STATE_COLUMNS = ("x", "y", "z", "vx", "vy", "vz")
MANIFEST_FIELDS = ("dataset", "path", "bytes", "sha256", "source", "retrieved_at_utc", "rows")
SECONDS_PER_DAY = 86400.0


def unit(v: np.ndarray) -> np.ndarray:
    """Return the unit vector, refusing non-finite or zero input."""
    v = np.asarray(v, dtype=np.float64)
    length = float(np.linalg.norm(v))
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError(f"expected a finite nonzero vector, got norm {length}")
    return v / length


def load_horizons_csv(path: Path) -> pd.DataFrame:
    """Load one Horizons vector CSV, validating its schema and parsing its TDB timestamps."""
    frame = pd.read_csv(path)
    missing = [column for column in HORIZONS_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} lacks Horizons vector columns {missing}")
    # Horizons vector timestamps are TDB; strip the era prefix and keep the scale in the column name.
    frame["datetime_tdb"] = pd.to_datetime(frame["datetime_str"].str.replace("A.D. ", "", regex=False), format="%Y-%b-%d %H:%M:%S.%f")
    return frame


def merge_states(sun_frame: pd.DataFrame, earth_frame: pd.DataFrame, au_m: float) -> pd.DataFrame:
    """Merge sun-centered and earth-centered spacecraft states on one TDB grid, in metres and metres per second, deriving the earth-from-sun state."""
    if len(sun_frame) != len(earth_frame):
        raise ValueError(f"grid mismatch: {len(sun_frame)} sun-centered rows against {len(earth_frame)} earth-centered rows")
    if not np.array_equal(sun_frame["datetime_jd"].to_numpy(), earth_frame["datetime_jd"].to_numpy()):
        raise ValueError("sun-centered and earth-centered tables do not share one TDB grid")
    au_per_day = au_m / SECONDS_PER_DAY
    merged = pd.DataFrame({"jd_tdb": sun_frame["datetime_jd"].to_numpy(), "datetime_tdb": sun_frame["datetime_tdb"].to_numpy()})
    for prefix, source in (("sc_sun", sun_frame), ("sc_earth", earth_frame)):
        for axis in ("x", "y", "z"):
            merged[f"{prefix}_{axis}_m"] = source[axis].to_numpy() * au_m
            merged[f"{prefix}_v{axis}_m_s"] = source[f"v{axis}"].to_numpy() * au_per_day
    for axis in ("x", "y", "z"):
        merged[f"earth_sun_{axis}_m"] = merged[f"sc_sun_{axis}_m"] - merged[f"sc_earth_{axis}_m"]
        merged[f"earth_sun_v{axis}_m_s"] = merged[f"sc_sun_v{axis}_m_s"] - merged[f"sc_earth_v{axis}_m_s"]
    return merged


def positions(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    """Return the Nx3 position array for one merged-state prefix."""
    return frame[[f"{prefix}_{axis}_m" for axis in ("x", "y", "z")]].to_numpy()


def velocities(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    """Return the Nx3 velocity array for one merged-state prefix."""
    return frame[[f"{prefix}_v{axis}_m_s" for axis in ("x", "y", "z")]].to_numpy()


def parse_horizons_vectors(text: str) -> pd.DataFrame:
    """Parse a Horizons text response with CSV_FORMAT enabled into the on-disk vector-table schema."""
    if "$$SOE" not in text or "$$EOE" not in text:
        snippet = " ".join(text.splitlines()[:12])
        raise RuntimeError(f"Horizons response carries no vector block: {snippet[:400]}")
    target = "unknown"
    for line in text.splitlines():
        if line.startswith("Target body name:"):
            target = line.split(":", 1)[1].split("{")[0].strip()
            break
    block = text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    rows = []
    for line in block:
        parts = [part.strip() for part in line.strip().rstrip(",").split(",")]
        if len(parts) != 11:
            raise RuntimeError(f"unexpected Horizons vector row with {len(parts)} fields: {line[:200]}")
        rows.append([target, float(parts[0]), parts[1].replace("A.D. ", "")] + [float(part) for part in parts[2:]])
    frame = pd.DataFrame(rows, columns=list(HORIZONS_COLUMNS))
    frame["datetime_str"] = "A.D. " + frame["datetime_str"]
    return frame


def fetch_horizons_vectors(
    *,
    api_url: str,
    command: str,
    center: str,
    start_tdb: str,
    stop_tdb: str,
    step: str,
    dataset: str,
    out_csv: Path,
    raw_dir: Path,
    manifest_csv: Path,
    timeout_s: float,
) -> pd.DataFrame:
    """Fetch one Horizons vector table in AU and AU per day on the J2000 ecliptic, caching the raw response and parsed CSV under a manifest."""
    if out_csv.exists() and manifest_csv.exists():
        rows = [row for row in csv.DictReader(manifest_csv.open(encoding="utf-8")) if row["path"] == str(out_csv)]
        if rows:
            age_h = (time.time() - out_csv.stat().st_mtime) / 3600
            print(f"[EPHEMERIS cache hit] dataset={dataset} path={out_csv} retrieved_at={rows[-1]['retrieved_at_utc']} age_h={age_h:.2f} rows={rows[-1]['rows']}", flush=True)
            return load_horizons_csv(out_csv)
    params = {
        "format": "text",
        "COMMAND": f"'{command}'",
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "VEC_TABLE": "'3'",
        "CENTER": f"'{center}'",
        "START_TIME": f"'{start_tdb}'",
        "STOP_TIME": f"'{stop_tdb}'",
        "STEP_SIZE": f"'{step}'",
        "OUT_UNITS": "'AU-D'",
        "REF_PLANE": "'ECLIPTIC'",
        "VEC_CORR": "'NONE'",
        "CSV_FORMAT": "'YES'",
    }
    retrieved_at = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[EPHEMERIS fetch] dataset={dataset} url={api_url} command={command} center={center} window={start_tdb}..{stop_tdb} step={step} retrieved_at={retrieved_at}", flush=True)
    response = requests.get(api_url, params=params, timeout=timeout_s)
    response.raise_for_status()
    frame = parse_horizons_vectors(response.text)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{dataset}.txt"
    raw_path.write_text(response.text, encoding="utf-8")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame[list(HORIZONS_COLUMNS)].to_csv(out_csv, index=False)
    write_header = not manifest_csv.exists()
    with manifest_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDS))
        if write_header:
            writer.writeheader()
        for path in (raw_path, out_csv):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            writer.writerow({"dataset": dataset, "path": str(path), "bytes": path.stat().st_size, "sha256": digest, "source": f"{api_url} (COMMAND={command} CENTER={center})", "retrieved_at_utc": retrieved_at, "rows": len(frame)})
    print(f"[EPHEMERIS fetched] dataset={dataset} rows={len(frame)} csv={out_csv} raw={raw_path} manifest={manifest_csv}", flush=True)
    return load_horizons_csv(out_csv)


def fetch_horizons_object(*, api_url: str, command: str, dataset: str, raw_dir: Path, manifest_csv: Path, timeout_s: float) -> dict:
    """Fetch one Horizons object record, caching the raw response under the manifest, and return its revision, trajectory-source lines and trajectory files."""
    import re

    raw_path = raw_dir / f"{dataset}.txt"
    cached = raw_path.exists() and manifest_csv.exists() and any(row["path"] == str(raw_path) for row in csv.DictReader(manifest_csv.open(encoding="utf-8")))
    if cached:
        print(f"[EPHEMERIS cache hit] dataset={dataset} path={raw_path} age_h={(time.time() - raw_path.stat().st_mtime) / 3600:.2f}", flush=True)
        text = raw_path.read_text(encoding="utf-8")
    else:
        retrieved_at = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[EPHEMERIS fetch] dataset={dataset} url={api_url} command={command} object record retrieved_at={retrieved_at}", flush=True)
        response = requests.get(api_url, params={"format": "text", "COMMAND": f"'{command}'", "OBJ_DATA": "'YES'", "MAKE_EPHEM": "'NO'"}, timeout=timeout_s)
        response.raise_for_status()
        text = response.text
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(text, encoding="utf-8")
        write_header = not manifest_csv.exists()
        with manifest_csv.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDS))
            if write_header:
                writer.writeheader()
            writer.writerow({"dataset": dataset, "path": str(raw_path), "bytes": raw_path.stat().st_size, "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(), "source": f"{api_url} (COMMAND={command} OBJ_DATA=YES)", "retrieved_at_utc": retrieved_at, "rows": 1})
    revised = re.search(r"Revised:\s*([A-Za-z]{3} \d{1,2}, \d{4})", text)
    tracking = re.search(r"Last tracking data was ([A-Za-z]+ \d{1,2})", text)
    files = re.findall(r"^\s*(RST_\S+(?: \(merge\))?)\s+(\d{4}-[A-Za-z]{3}-\d{2} \d{2}:\d{2})\s+(\d{4}-[A-Za-z]{3}-\d{2} \d{2}:\d{2})", text, flags=re.M)
    record = {"revised": revised.group(1) if revised else None, "last_tracking": tracking.group(1) if tracking else None, "trajectory_files": [{"file": f, "start_tdb": s, "end_tdb": e} for f, s, e in files], "raw": str(raw_path)}
    print(f"[EPHEMERIS object] dataset={dataset} revised={record['revised']} last_tracking={record['last_tracking']} files={len(files)}", flush=True)
    return record


def equatorial_to_ecliptic_matrix(obliquity_deg: float) -> np.ndarray:
    """Return the matrix taking J2000 equatorial components to J2000 ecliptic components."""
    c, s = np.cos(np.radians(obliquity_deg)), np.sin(np.radians(obliquity_deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def radec_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Return the J2000 equatorial unit vector of a right ascension and declination in degrees."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def elongation_deg(sun_dir: np.ndarray, target_dir: np.ndarray) -> float:
    """Return the solar elongation between the sunward unit vector and the target unit vector."""
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(sun_dir), unit(target_dir)), -1.0, 1.0))))


def camera_tenths(millimetres: float, meters_per_unit: float) -> float:
    """Return a millimetre lens quantity in tenths of a stage unit, the UsdGeom.Camera focal-length and aperture convention."""
    if meters_per_unit <= 0.0:
        raise ValueError("metersPerUnit must be positive to convert camera millimetres")
    return float(millimetres) / (100.0 * float(meters_per_unit))


def hull_extent_along(body_range: Gf.Range3d, axis: np.ndarray) -> float:
    """Return the farthest reach of an axis-aligned body-frame bound along a unit direction, so a mount can clear the hull."""
    lo, hi = np.asarray(body_range.GetMin(), dtype=np.float64), np.asarray(body_range.GetMax(), dtype=np.float64)
    corners = np.array([[lo[0] if i & 1 else hi[0], lo[1] if i & 2 else hi[1], lo[2] if i & 4 else hi[2]] for i in range(8)])
    return float(np.max(corners @ unit(axis)))


def target_frame(sun_dir: np.ndarray, target_dir: np.ndarray, roll_rad: float = 0.0) -> np.ndarray:
    """Return R_IB mapping the adapter body frame (+Z boresight, +X sunward transverse) into the inertial frame, with a roll about the boresight."""
    s, z = unit(sun_dir), unit(target_dir)
    projection = s - np.dot(s, z) * z
    if float(np.linalg.norm(projection)) < 1e-10:
        raise ValueError("sun and target are parallel, so the sunward transverse axis and roll are undefined")
    x = unit(projection)
    y = np.cross(z, x)
    c, sn = np.cos(roll_rad), np.sin(roll_rad)
    return np.column_stack((c * x + sn * y, -sn * x + c * y, z))


def quat_wxyz_from_matrix(rotation: np.ndarray) -> np.ndarray:
    """Return the scalar-first unit quaternion of a proper rotation matrix, by the largest-pivot construction."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def matrix_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    """Return the rotation matrix of a scalar-first quaternion."""
    w, x, y, z = unit(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def attitude_series(sun_dirs: np.ndarray, target_dir: np.ndarray, roll_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample scalar-first quaternions and solar elongations for a fixed target across a sunward-direction series."""
    sun_dirs = np.asarray(sun_dirs, dtype=np.float64)
    quats = np.empty((len(sun_dirs), 4))
    elongations = np.empty(len(sun_dirs))
    for index, sun_dir in enumerate(sun_dirs):
        quats[index] = quat_wxyz_from_matrix(target_frame(sun_dir, target_dir, roll_rad))
        elongations[index] = elongation_deg(sun_dir, target_dir)
    return quats, elongations


def rotating_frame_axes(earth_sun_pos: np.ndarray, earth_sun_vel: np.ndarray) -> np.ndarray:
    """Return the Nx3x3 rotating sun-earth frame matrices whose columns are the radial, along-track, and orbit-normal axes."""
    r = np.asarray(earth_sun_pos, dtype=np.float64)
    v = np.asarray(earth_sun_vel, dtype=np.float64)
    e_x = r / np.linalg.norm(r, axis=1)[:, None]
    h = np.cross(r, v)
    e_z = h / np.linalg.norm(h, axis=1)[:, None]
    e_y = np.cross(e_z, e_x)
    return np.stack((e_x, e_y, e_z), axis=2)


def l2_marker_track(sc_sun_pos: np.ndarray, earth_sun_pos: np.ndarray, earth_sun_vel: np.ndarray, mu_ratio: float) -> np.ndarray:
    """Return spacecraft positions relative to the instantaneous small-mass L2 marker, expressed in the rotating sun-earth frame."""
    sc = np.asarray(sc_sun_pos, dtype=np.float64)
    earth = np.asarray(earth_sun_pos, dtype=np.float64)
    axes = rotating_frame_axes(earth, earth_sun_vel)
    earth_distance = np.linalg.norm(earth, axis=1)
    d_l2 = earth_distance * (mu_ratio / 3.0) ** (1.0 / 3.0)
    l2 = earth * (1.0 + d_l2 / earth_distance)[:, None]
    offsets = sc - l2
    return np.einsum("nij,ni->nj", axes, offsets)


def open_clean_stage(path: Path, *, up_axis: str, meters_per_unit: float) -> Usd.Stage:
    """Create or reopen a layer at path, cleared, with the contract axis and scale."""
    stage = Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
    stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    return stage


def author_flight_stage(
    path: Path,
    *,
    name: str,
    scene_package: Path,
    scene_default_prim: str,
    environment_layer: Path,
    jd_tdb: np.ndarray,
    datetime_tdb: list[str],
    epoch_index: int,
    sun_dirs: np.ndarray,
    sun_distances_m: np.ndarray,
    state_quats_wxyz: np.ndarray,
    earth_dirs: np.ndarray | None,
    earth_distances_m: np.ndarray | None,
    moon_dirs: np.ndarray | None,
    moon_distances_m: np.ndarray | None,
    sun_base_intensity_lux: float,
    solar_constant_w_m2: float,
    au_m: float,
    sun_radius_m: float,
    earth_radius_m: float,
    moon_radius_m: float,
    proxy_distance_m: float,
    obliquity_deg: float,
    stardome_ra_offset_deg: float,
    timecodes_per_second: float,
    up_axis: str = "Z",
    meters_per_unit: float = 1.0,
    deactivate_under_asset: tuple[str, ...] = ("Environment", "PhysicsScene"),
    calibration: dict | None = None,
    cameras: list[dict] | None = None,
) -> dict:
    """Author one epoch-correct flight stage: zero-gravity physics scene, referenced geometry with its own environment deactivated, ephemeris-oriented sun, inertial star dome, angularly exact body proxies, and a time-sampled constrained attitude."""
    samples = len(jd_tdb)
    if not (len(sun_dirs) == len(sun_distances_m) == len(state_quats_wxyz) == samples):
        raise ValueError(f"sample arrays disagree: jd={samples} sun_dirs={len(sun_dirs)} distances={len(sun_distances_m)} quats={len(state_quats_wxyz)}")
    if not 0 <= epoch_index < samples:
        raise ValueError(f"epoch index {epoch_index} outside {samples} samples")

    stage = open_clean_stage(path, up_axis=up_axis, meters_per_unit=meters_per_unit)
    stage.GetRootLayer().subLayerPaths = [str(environment_layer)]
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(samples - 1)
    stage.SetTimeCodesPerSecond(timecodes_per_second)
    stage.SetFramesPerSecond(timecodes_per_second)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    world.GetPrim().CreateAttribute("astro:frame", Sdf.ValueTypeNames.String).Set("sun-centered J2000 ecliptic, local axes parallel, origin following the spacecraft")
    world.GetPrim().CreateAttribute("astro:timeScale", Sdf.ValueTypeNames.String).Set("TDB; time code i maps to astro:jdTdb[i]")
    world.GetPrim().CreateAttribute("astro:epochTdb", Sdf.ValueTypeNames.String).Set(datetime_tdb[epoch_index])
    world.GetPrim().CreateAttribute("astro:jdTdbFirst", Sdf.ValueTypeNames.Double).Set(float(jd_tdb[0]))
    world.GetPrim().CreateAttribute("astro:jdTdbLast", Sdf.ValueTypeNames.Double).Set(float(jd_tdb[-1]))
    world.GetPrim().CreateAttribute("astro:sampleCount", Sdf.ValueTypeNames.Int).Set(int(samples))

    # The local scene is a free-falling frame: uniform gravity is zero by construction, not because gravity vanished at L2.
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(0.0)
    physics.GetPrim().CreateAttribute("physics:rationale", Sdf.ValueTypeNames.String).Set("free-fall local frame; solar gravity near L2 is about 5.8e-3 m/s^2 and is shared by every co-moving body, so the residual local acceleration is the modelled quantity")

    # The sun composes from the calibrated environment layer; this stage orients it per epoch and scales it by the inverse-square distance.
    sun = UsdLux.DistantLight(stage.OverridePrim("/World/Environment/Sun"))
    sun_xform = UsdGeom.Xformable(sun.GetPrim())
    sun_xform.ClearXformOpOrder()
    sun_orient = sun_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    angle_attr = sun.CreateAngleAttr()
    intensity_attr = sun.CreateIntensityAttr()
    irradiance_attr = sun.GetPrim().CreateAttribute("astro:irradianceWm2", Sdf.ValueTypeNames.Double)
    distance_attr = sun.GetPrim().CreateAttribute("astro:sunDistanceM", Sdf.ValueTypeNames.Double)
    sun.GetPrim().CreateAttribute("astro:orientationSource", Sdf.ValueTypeNames.String).Set("observer-to-sun unit vector from the Horizons state; light local +Z points at the sun so rays travel along -Z")
    sun.GetPrim().CreateAttribute("astro:intensityDerivation", Sdf.ValueTypeNames.String).Set(f"published layer illuminance {sun_base_intensity_lux} lux at 1 au scaled by the inverse square of the epoch distance")
    for index in range(samples):
        s = unit(sun_dirs[index])
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*s))
        distance = float(sun_distances_m[index])
        angle = float(np.degrees(2.0 * np.arcsin(sun_radius_m / distance)))
        scale = (au_m / distance) ** 2
        time_code = Usd.TimeCode(index)
        sun_orient.Set(Gf.Quatd(rotation.GetQuat()), time_code)
        angle_attr.Set(angle, time_code)
        intensity_attr.Set(float(sun_base_intensity_lux * scale), time_code)
        irradiance_attr.Set(float(solar_constant_w_m2 * scale), time_code)
        distance_attr.Set(distance, time_code)
        if index == epoch_index:
            sun_orient.Set(Gf.Quatd(rotation.GetQuat()))
            angle_attr.Set(angle)
            intensity_attr.Set(float(sun_base_intensity_lux * scale))
            irradiance_attr.Set(float(solar_constant_w_m2 * scale))
            distance_attr.Set(distance)

    # The star dome is inertially fixed: one orientation, no time samples, carrying the equatorial-to-ecliptic tilt.
    dome_prim = stage.OverridePrim("/World/Environment/StarDome")
    dome_xform = UsdGeom.Xformable(dome_prim)
    dome_xform.ClearXformOpOrder()
    ra_offset = np.radians(stardome_ra_offset_deg)
    spin = np.array([[np.cos(ra_offset), -np.sin(ra_offset), 0.0], [np.sin(ra_offset), np.cos(ra_offset), 0.0], [0.0, 0.0, 1.0]])
    dome_matrix = equatorial_to_ecliptic_matrix(obliquity_deg) @ spin
    dome_quat = quat_wxyz_from_matrix(dome_matrix)
    dome_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(dome_quat[0]), Gf.Vec3d(*[float(part) for part in dome_quat[1:]])))
    dome_prim.CreateAttribute("astro:orientation", Sdf.ValueTypeNames.String).Set("equatorial J2000 star map tilted into the ecliptic scene frame; inertially fixed, never parented to the spacecraft or camera")
    dome_prim.CreateAttribute("astro:obliquityDeg", Sdf.ValueTypeNames.Double).Set(float(obliquity_deg))
    dome_prim.CreateAttribute("astro:raOffsetDeg", Sdf.ValueTypeNames.Double).Set(float(stardome_ra_offset_deg))
    dome_prim.CreateAttribute("astro:alignmentState", Sdf.ValueTypeNames.String).Set("obliquity tilt authored; azimuthal alignment about the celestial pole awaits a star-identification calibration")

    # Angularly exact distant proxies: radius over display distance equals body radius over true distance at every sample.
    for body, dirs, distances, radius in (("EarthProxy", earth_dirs, earth_distances_m, earth_radius_m), ("MoonProxy", moon_dirs, moon_distances_m, moon_radius_m)):
        if dirs is None or distances is None:
            continue
        sphere = UsdGeom.Sphere.Define(stage, f"/World/Environment/{body}")
        translate = sphere.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        radius_attr = sphere.CreateRadiusAttr()
        extent_attr = sphere.CreateExtentAttr()
        true_distance_attr = sphere.GetPrim().CreateAttribute("astro:trueDistanceM", Sdf.ValueTypeNames.Double)
        angular_attr = sphere.GetPrim().CreateAttribute("astro:angularDiameterDeg", Sdf.ValueTypeNames.Double)
        sphere.GetPrim().CreateAttribute("astro:body", Sdf.ValueTypeNames.String).Set(body.replace("Proxy", "").lower())
        sphere.GetPrim().CreateAttribute("astro:proxyRule", Sdf.ValueTypeNames.String).Set(f"authored at {proxy_distance_m} m with radius scaled so the subtended angle matches the true geometry; phase follows from the shared sun light")
        for index in range(samples):
            direction = unit(dirs[index])
            distance = float(distances[index])
            display_radius = proxy_distance_m * radius / distance
            extent = [Gf.Vec3f(-display_radius, -display_radius, -display_radius), Gf.Vec3f(display_radius, display_radius, display_radius)]
            time_code = Usd.TimeCode(index)
            translate.Set(Gf.Vec3d(*[float(part) for part in direction * proxy_distance_m]), time_code)
            radius_attr.Set(display_radius, time_code)
            extent_attr.Set(extent, time_code)
            true_distance_attr.Set(distance, time_code)
            angular_attr.Set(float(np.degrees(2.0 * np.arcsin(radius / distance))), time_code)
            if index == epoch_index:
                translate.Set(Gf.Vec3d(*[float(part) for part in direction * proxy_distance_m]))
                radius_attr.Set(display_radius)
                extent_attr.Set(extent)
                true_distance_attr.Set(distance)
                angular_attr.Set(float(np.degrees(2.0 * np.arcsin(radius / distance))))

    # Spacecraft state: the floating origin follows the spacecraft, so translate stays zero and attitude carries the motion.
    UsdGeom.Xform.Define(stage, "/World/Spacecraft")
    root = f"/World/Spacecraft/{name}"
    UsdGeom.Xform.Define(stage, root)
    state = UsdGeom.Xform.Define(stage, f"{root}/State")
    state_translate = state.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    state_translate.Set(Gf.Vec3d(0, 0, 0))
    state_orient = state.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    state.GetPrim().CreateAttribute("astro:stateConvention", Sdf.ValueTypeNames.String).Set("origin follows the spacecraft centre; orient maps adapter body axes (+Z boresight, +X sunward transverse) into the ecliptic-parallel scene frame")
    for index in range(samples):
        q = state_quats_wxyz[index]
        value = Gf.Quatd(float(q[0]), Gf.Vec3d(*[float(part) for part in q[1:]]))
        state_orient.Set(value, Usd.TimeCode(index))
        if index == epoch_index:
            state_orient.Set(value)
    frames = UsdGeom.Xform.Define(stage, f"{root}/State/Frames")
    frames.GetPrim().CreateAttribute("frames:convention", Sdf.ValueTypeNames.String).Set("adapter frame documentation prims; mission V-frame calibration replaces these once verified mesh directions exist")
    for frame_name, note in (("Boresight", "+Z of the adapter body frame; the constructed attitude points it at the configured target"), ("SunwardReference", "+X of the adapter body frame; the constructed attitude keeps it in the sun-target plane on the sunward side")):
        marker = UsdGeom.Xform.Define(stage, f"{root}/State/Frames/{frame_name}")
        marker.GetPrim().CreateAttribute("frames:definition", Sdf.ValueTypeNames.String).Set(note)

    alignment = UsdGeom.Xform.Define(stage, f"{root}/State/GeometryAlignment")
    asset = stage.DefinePrim(f"{root}/State/GeometryAlignment/Asset", "Xform")
    asset.GetReferences().AddReference(str(scene_package), Sdf.Path(scene_default_prim))
    deactivated = []
    for child in deactivate_under_asset:
        composed = stage.GetPrimAtPath(f"{root}/State/GeometryAlignment/Asset/{child}")
        if composed and composed.IsActive():
            composed.SetActive(False)
            deactivated.append(child)

    # The untransformed bound stays in the asset's own frame; it always feeds the reported size, and it is the
    # provisional alignment centre only until a mission-frame calibration supplies measured mass properties.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeUntransformedBound(asset).ComputeAlignedRange()
    if bounds.IsEmpty():
        raise RuntimeError(f"referenced asset {scene_package} composes an empty bound; the geometry did not resolve")
    center = 0.5 * (np.array(bounds.GetMin()) + np.array(bounds.GetMax()))
    size = np.array(bounds.GetMax()) - np.array(bounds.GetMin())
    if calibration is not None:
        # Calibrated path: rotate asset axes into the body frame and centre on the measured centre of mass, so
        # composed points follow p_state = R_BA (p_asset - com); the orient op applies after the translate op.
        quat = np.asarray(calibration["alignment_quat_wxyz"], dtype=np.float64)
        com = np.asarray(calibration["com_m"], dtype=np.float64)
        alignment_orient = alignment.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        alignment_orient.Set(Gf.Quatd(float(quat[0]), Gf.Vec3d(*[float(part) for part in quat[1:]])))
        alignment_translate = alignment.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        alignment_translate.Set(Gf.Vec3d(*[float(-part) for part in com]))
        alignment.GetPrim().CreateAttribute("alignment:method", Sdf.ValueTypeNames.String).Set("mission_frames_v1")
        alignment.GetPrim().CreateAttribute("alignment:centerM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(part) for part in com]))
        alignment.GetPrim().CreateAttribute("alignment:boresightAsset", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(part) for part in calibration["boresight_asset"]]))
        alignment.GetPrim().CreateAttribute("alignment:sunwardAsset", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(part) for part in calibration["sunward_asset"]]))
        alignment.GetPrim().CreateAttribute("alignment:calibrationRun", Sdf.ValueTypeNames.String).Set(str(calibration.get("produced_by", {})))
        alignment.GetPrim().CreateAttribute("alignment:massKg", Sdf.ValueTypeNames.Double).Set(float(calibration["mass_kg"]))
        alignment_method = "mission_frames_v1"
        alignment_center = [float(part) for part in com]
    else:
        alignment_translate = alignment.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        alignment_translate.Set(Gf.Vec3d(*[float(-part) for part in center]))
        alignment.GetPrim().CreateAttribute("alignment:method", Sdf.ValueTypeNames.String).Set("bounding_box_center_recomputed")
        alignment.GetPrim().CreateAttribute("alignment:centerM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(part) for part in center]))
        alignment.GetPrim().CreateAttribute("alignment:rotationRba", Sdf.ValueTypeNames.String).Set("identity, unverified; mission body axes need calibrated mesh directions and a measured centre of mass")
        alignment_method = "bounding_box_center_recomputed"
        alignment_center = [float(part) for part in center]

    # Mounted cameras ride under the state, so they inherit the constrained attitude; each carries its mounting
    # transform in body coordinates and its optical parameters as authored attributes for downstream writers.
    # Focal length and apertures are authored in tenths of a stage unit, the UsdGeom.Camera convention, so a
    # millimetre lens does not become a metre-scale gizmo on the hull; the millimetre values ride as attributes.
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    # a fresh cache: the alignment ops were authored after the first cache resolved the asset's transforms
    body_bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeRelativeBound(asset, state.GetPrim()).ComputeAlignedRange()
    authored_cameras = []
    for spec in cameras or ():
        camera = UsdGeom.Camera.Define(stage, f"{root}/State/Cameras/{spec['name']}")
        clearance = None
        if "along_axis" in spec:
            axis = unit(np.asarray(spec["along_axis"], dtype=np.float64))
            clearance = float(spec.get("clearance_m", 0.0))
            position = axis * (hull_extent_along(body_bound, axis) + clearance)
        else:
            position = np.asarray(spec["position_m"], dtype=np.float64)
        look_at = np.asarray(spec.get("look_at_m", (0.0, 0.0, 0.0)), dtype=np.float64)
        forward = unit(look_at - position)
        # A USD camera looks along its local -Z axis; ops list [translate, orient] composes p' = R p + t.
        camera_xf = UsdGeom.Xformable(camera.GetPrim())
        camera_translate = camera_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        camera_translate.Set(Gf.Vec3d(*[float(part) for part in position]))
        camera_orient = camera_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        camera_orient.Set(Gf.Quatd(Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), Gf.Vec3d(*[float(part) for part in forward])).GetQuat()))
        focal_mm = float(spec.get("focal_mm", 24.0))
        horizontal_mm = float(spec.get("horizontal_aperture_mm", 20.955))
        vertical_mm = float(spec.get("vertical_aperture_mm", 15.2908))
        camera.CreateFocalLengthAttr().Set(camera_tenths(focal_mm, meters_per_unit))
        camera.CreateHorizontalApertureAttr().Set(camera_tenths(horizontal_mm, meters_per_unit))
        camera.CreateVerticalApertureAttr().Set(camera_tenths(vertical_mm, meters_per_unit))
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(float(spec.get("clip_near_m", 0.1)), float(spec.get("clip_far_m", 2.0e7))))
        camera.GetPrim().CreateAttribute("camera:mounting", Sdf.ValueTypeNames.String).Set("state_fixed")
        camera.GetPrim().CreateAttribute("camera:mountPositionM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(part) for part in position]))
        camera.GetPrim().CreateAttribute("camera:lookAtM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(part) for part in look_at]))
        camera.GetPrim().CreateAttribute("camera:focalLengthMm", Sdf.ValueTypeNames.Double).Set(focal_mm)
        camera.GetPrim().CreateAttribute("camera:horizontalApertureMm", Sdf.ValueTypeNames.Double).Set(horizontal_mm)
        camera.GetPrim().CreateAttribute("camera:verticalApertureMm", Sdf.ValueTypeNames.Double).Set(vertical_mm)
        camera.GetPrim().CreateAttribute("camera:intrinsicUnits", Sdf.ValueTypeNames.String).Set(f"tenths of a stage unit at metersPerUnit={meters_per_unit}; millimetre values in camera:*Mm")
        if clearance is not None:
            camera.GetPrim().CreateAttribute("camera:hullClearanceM", Sdf.ValueTypeNames.Double).Set(clearance)
        authored_cameras.append(str(camera.GetPath()))

    stage.GetRootLayer().Save()
    return {
        "path": str(path),
        "samples": samples,
        "epoch_index": epoch_index,
        "epoch_tdb": datetime_tdb[epoch_index],
        "deactivated_under_asset": deactivated,
        "alignment_method": alignment_method,
        "alignment_center_m": alignment_center,
        "cameras": authored_cameras,
        "camera_intrinsic_units": f"tenths of a stage unit at metersPerUnit={meters_per_unit}",
        "body_bound_m": [[float(part) for part in body_bound.GetMin()], [float(part) for part in body_bound.GetMax()]],
        "bbox_center_m": [float(part) for part in center],
        "bbox_size_m": [float(part) for part in size],
        "dome_quat_wxyz": [float(part) for part in dome_quat],
        "sun_intensity_epoch_lux": float(sun_base_intensity_lux * (au_m / float(sun_distances_m[epoch_index])) ** 2),
        "sun_angle_epoch_deg": float(np.degrees(2.0 * np.arcsin(sun_radius_m / float(sun_distances_m[epoch_index])))),
    }


def _orient_op(prim: Usd.Prim) -> UsdGeom.XformOp | None:
    """Return the first orient op authored on a prim, or nothing."""
    if not prim:
        return None
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            return op
    return None


def _quat_wxyz(value: Gf.Quatd | Gf.Quatf) -> np.ndarray:
    """Return the scalar-first array of a Gf quaternion."""
    return np.array([float(value.GetReal()), *[float(part) for part in value.GetImaginary()]])


def audit_flight_stage(path: Path, name: str) -> dict:
    """Open a composed flight stage and measure what a consumer would see: active lights and physics scenes, the state attitude, and the dome orientation."""
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"flight stage did not open: {path}")
    active_distant, active_dome, active_physics = [], [], []
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DistantLight):
            active_distant.append(str(prim.GetPath()))
        elif prim.IsA(UsdLux.DomeLight):
            active_dome.append(str(prim.GetPath()))
        elif prim.IsA(UsdPhysics.Scene):
            active_physics.append(str(prim.GetPath()))
    state_op = _orient_op(stage.GetPrimAtPath(f"/World/Spacecraft/{name}/State"))
    state_quat = _quat_wxyz(state_op.Get()) if state_op is not None and state_op.Get() is not None else np.array([])
    dome_op = _orient_op(stage.GetPrimAtPath("/World/Environment/StarDome"))
    dome_quat = _quat_wxyz(dome_op.Get()) if dome_op is not None and dome_op.Get() is not None else np.array([])
    sun_op = _orient_op(stage.GetPrimAtPath("/World/Environment/Sun"))
    sun_quat = _quat_wxyz(sun_op.Get()) if sun_op is not None and sun_op.Get() is not None else np.array([])
    z = np.array([0.0, 0.0, 1.0])
    return {
        "active_distant_lights": active_distant,
        "active_dome_lights": active_dome,
        "active_physics_scenes": active_physics,
        "state_quat_wxyz": [float(part) for part in state_quat],
        "boresight_world": [float(part) for part in matrix_from_quat_wxyz(state_quat) @ z] if state_quat.size == 4 else [],
        "sun_direction_world": [float(part) for part in matrix_from_quat_wxyz(sun_quat) @ z] if sun_quat.size == 4 else [],
        "dome_quat_wxyz": [float(part) for part in dome_quat],
        "dome_orient_time_samples": int(dome_op.GetAttr().GetNumTimeSamples()) if dome_op is not None else -1,
        "state_orient_time_samples": int(state_op.GetAttr().GetNumTimeSamples()) if state_op is not None else -1,
        "start_time_code": float(stage.GetStartTimeCode()),
        "end_time_code": float(stage.GetEndTimeCode()),
    }
