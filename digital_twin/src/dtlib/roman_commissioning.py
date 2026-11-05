"""Roman commissioning model: measured scale and alignment of the NASA GLB, the SASS panel grid, the nominal attitude the technical repository's roll tables imply, and the geometry, technical-metadata and flight-state layers of the reference scene."""

from __future__ import annotations

import json
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np  # geometry and attitude algebra
import scipy.sparse as sp  # vertex adjacency for connected components
import scipy.sparse.csgraph as csgraph  # cell islands of the solar-cell mesh
import yaml  # configuration and technical-repository files
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt  # OpenUSD authoring

from dtlib import gltf_inventory

AU_M = 149597870700.0


def unit(v: np.ndarray) -> np.ndarray:
    """Normalise one vector or a stack of row vectors."""
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("cannot normalise a zero vector")
    return v / n


def select_instances(instances: list[dict[str, Any]], rule: dict[str, Any]) -> list[dict[str, Any]]:
    """Instances an inventory selection rule names: all, any of a material list, or a node-name prefix."""
    if rule.get("all"):
        chosen = list(instances)
    else:
        mats = set(rule.get("materials_any", []))
        prefixes = tuple(rule.get("node_name_prefix", []))
        chosen = [r for r in instances if (mats and mats & set(r["materials"])) or (prefixes and r["node_name"].startswith(prefixes))]
    if not chosen:
        raise ValueError(f"selection rule {rule} matches no instance")
    return chosen


def instance_geometry(gltf: dict[str, Any], binary: bytes, nodes: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """World-frame vertices and triangle indices of the named mesh nodes, triangles only, in glTF units."""
    worlds = gltf_inventory.world_matrices(gltf)
    points, faces, offset = [], [], 0
    for node_index in nodes:
        world = worlds[node_index][0]
        mesh = gltf["meshes"][gltf["nodes"][node_index]["mesh"]]
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            local = gltf_inventory.accessor_array(gltf, binary, prim["attributes"]["POSITION"]).astype(np.float64)
            idx = gltf_inventory.accessor_array(gltf, binary, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim else np.arange(len(local)).reshape(-1, 3)
            points.append((np.c_[local, np.ones(len(local))] @ world.T)[:, :3])
            faces.append(idx + offset)
            offset += len(local)
    return np.vstack(points), np.vstack(faces)


def principal_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, principal axes (rows, largest spread first) and extents along those axes."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    proj = (points - centre) @ vt.T
    return centre, vt, proj.max(axis=0) - proj.min(axis=0)


def in_plane_diameter(points: np.ndarray) -> dict[str, Any]:
    """Diameter of a disk-like part: the two largest principal extents, their mean, and the thin-axis normal."""
    centre, axes, extents = principal_frame(points)
    return {"diameter_units": float(np.mean(extents[:2])), "extents_units": extents.tolist(), "normal": axes[2].tolist(), "centre": centre.tolist()}


def cell_islands(points: np.ndarray, faces: np.ndarray, weld_decimals: int) -> np.ndarray:
    """Connected-component label per triangle after welding coincident vertices."""
    _, inverse = np.unique(np.round(points, weld_decimals), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    welded = inverse[faces]
    edges = np.r_[welded[:, [0, 1]], welded[:, [1, 2]]]
    n = int(inverse.max()) + 1
    graph = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = csgraph.connected_components(graph, directed=False)
    return labels[welded[:, 0]]


def segments(values: np.ndarray, cell_size: float, gap_margin: float) -> dict[str, Any]:
    """Split sorted cell-centre coordinates where a step exceeds the cell pitch by more than gap_margin cell sizes; the pitch is the median step longer than half a cell."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    steps = np.diff(v)
    moves = steps[steps > 0.5 * cell_size]
    if moves.size == 0:
        return {"segments": [(float(v[0]), float(v[-1]))], "pitch": None, "threshold": None, "boundary_gaps": []}
    pitch = float(np.median(moves))
    threshold = pitch + gap_margin * cell_size
    breaks = np.where(steps > threshold)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(v) - 1]
    return {"segments": [(float(v[s]), float(v[e])) for s, e in zip(starts, ends, strict=True)], "pitch": pitch, "threshold": threshold, "boundary_gaps": steps[breaks].tolist()}


def panel_grid(points: np.ndarray, faces: np.ndarray, *, axes_uv: np.ndarray, weld_decimals: int, gap_margin: float) -> dict[str, Any]:
    """Panel rows and columns of a solar-cell mesh: cell islands projected onto the array's in-plane axes and split where the cell pitch jumps between panels."""
    labels = cell_islands(points, faces, weld_decimals)
    centre = points.mean(axis=0)
    axes = np.asarray(axes_uv, dtype=np.float64)
    tri_centres = points[faces].mean(axis=1)
    islands = np.unique(labels)
    cell_centres = np.array([tri_centres[labels == k].mean(axis=0) for k in islands])
    uv = (cell_centres - centre) @ axes.T
    vert_uv = (points - centre) @ axes.T
    sizes = []
    for k in islands:
        verts = np.unique(faces[labels == k].ravel())
        span = vert_uv[verts].max(axis=0) - vert_uv[verts].min(axis=0)
        sizes.append(float(np.max(span)))
    cell_size = float(np.median(sizes))
    split_u = segments(uv[:, 0], cell_size, gap_margin)
    split_v = segments(uv[:, 1], cell_size, gap_margin)
    seg_u, seg_v = split_u["segments"], split_v["segments"]
    panels = []
    for iu, (u0, u1) in enumerate(seg_u):
        for iv, (v0, v1) in enumerate(seg_v):
            members = islands[(uv[:, 0] >= u0) & (uv[:, 0] <= u1) & (uv[:, 1] >= v0) & (uv[:, 1] <= v1)]
            if members.size == 0:
                continue
            verts = np.unique(faces[np.isin(labels, members)].ravel())
            span = vert_uv[verts].max(axis=0) - vert_uv[verts].min(axis=0)
            panels.append({"u": iu, "v": iv, "cells": int(members.size), "extent_u_units": float(span[0]), "extent_v_units": float(span[1])})
    return {"cell_islands": int(islands.size), "cell_size_units": cell_size, "columns_u": len(seg_u), "rows_v": len(seg_v), "split_u": {k: v for k, v in split_u.items() if k != "segments"}, "split_v": {k: v for k, v in split_v.items() if k != "segments"}, "panels": panels, "plane_axes": axes.tolist(), "centre": centre.tolist()}


def implied_scales(measures: dict[str, dict[str, Any]], references: dict[str, Any]) -> list[dict[str, Any]]:
    """Metres per source unit each measured reference implies against its published value."""
    rows = []
    for name, m in measures.items():
        ref = references[m["reference"]]
        values = ref["value"] if isinstance(ref["value"], list) else [ref["value"]]
        units = m["measured_units"] if isinstance(m["measured_units"], list) else [m["measured_units"]]
        for i, (published, measured) in enumerate(zip(sorted(values), sorted(units), strict=True)):
            rows.append({"measure": name if len(values) == 1 else f"{name}[{i}]", "reference": m["reference"], "published_m": float(published), "measured_units": float(measured), "implied_m_per_unit": float(published) / float(measured), "fit": bool(m.get("fit", True))})
    return rows


def choose_scale(rows: list[dict[str, Any]], *, rule: str, anchor: str | None, tolerance: float) -> dict[str, Any]:
    """Adopt one uniform scale by the declared rule and report every reference's residual at it, and at the anchor's scale."""
    fit = [r for r in rows if r["fit"]]
    if not fit:
        raise ValueError("no reference is marked for the scale fit")
    median = float(np.median([r["implied_m_per_unit"] for r in fit]))
    anchor_rows = [r for r in rows if anchor and r["measure"].startswith(anchor)]
    anchor_scale = float(anchor_rows[0]["implied_m_per_unit"]) if anchor_rows else None
    if rule == "median":
        adopted = median
    elif rule == "anchor":
        if anchor_scale is None:
            raise ValueError(f"scale rule anchor names {anchor!r}, which no measure provides")
        adopted = anchor_scale
    else:
        raise ValueError(f"unknown scale rule {rule!r}")

    def residuals(scale: float) -> list[dict[str, Any]]:
        return [{**r, "model_m": r["measured_units"] * scale, "residual_frac": r["measured_units"] * scale / r["published_m"] - 1.0, "within_tolerance": abs(r["measured_units"] * scale / r["published_m"] - 1.0) <= tolerance} for r in rows]

    at_adopted = residuals(adopted)
    at_anchor = residuals(anchor_scale) if anchor_scale else []
    return {"rule": rule, "adopted_m_per_unit": adopted, "median_m_per_unit": median, "anchor": anchor, "anchor_m_per_unit": anchor_scale, "tolerance_frac": tolerance, "residuals": at_adopted, "residuals_at_anchor": at_anchor, "fit_within": sum(r["within_tolerance"] for r in at_adopted if r["fit"]), "fit_count": len(fit), "anchor_fit_within": sum(r["within_tolerance"] for r in at_anchor if r["fit"]) if at_anchor else None}


def alignment_rotation(boresight: np.ndarray, sun_normal: np.ndarray, target_boresight: np.ndarray, target_sun: np.ndarray, snap_deg: float) -> dict[str, Any]:
    """Rotation taking the measured boresight and sun-shield normal onto the scene frame's axes, snapped to an exact signed permutation when within snap_deg."""
    b = unit(boresight)
    s = unit(np.asarray(sun_normal) - np.dot(sun_normal, b) * b)
    source = np.column_stack([b, s, np.cross(b, s)])
    tb, ts = unit(target_boresight), unit(target_sun)
    target = np.column_stack([tb, ts, np.cross(tb, ts)])
    rotation = target @ source.T
    snapped = np.round(rotation)
    snap_err = float(np.degrees(np.arccos(np.clip((np.trace(snapped.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)))) if abs(np.linalg.det(snapped) - 1.0) < 1e-9 and np.allclose(snapped @ snapped.T, np.eye(3)) else None
    use_snap = snap_err is not None and snap_err <= snap_deg
    return {"measured": rotation.tolist(), "snapped": snapped.tolist() if use_snap else None, "snap_error_deg": snap_err, "adopted": (snapped if use_snap else rotation).tolist(), "orthogonality_deg": float(np.degrees(np.arccos(np.clip(abs(np.dot(unit(boresight), unit(sun_normal))), 0, 1))))}


def roll_table_band(directory: Path) -> dict[str, Any]:
    """Field-of-regard pitch band and the Sun-in-body rule read from every observatory roll table in the technical repository."""
    from astropy.table import Table

    files = sorted(directory.glob("nominal_roll_angles_dec_*_observatory.ecsv"))
    if not files:
        raise FileNotFoundError(f"no roll tables under {directory}")
    x_ok, y_all, residual = [], [], []
    for path in files:
        table = Table.read(str(path), format="ascii.ecsv")
        for side in ("pos", "neg"):
            ok = np.asarray(table[f"pitch_OK_{side}"], dtype=bool)
            x = np.asarray(table[f"x2sun_{side}"], dtype=float)
            z = np.asarray(table[f"z2sun_{side}"], dtype=float)
            x_ok.extend(x[ok].tolist())
            y_all.extend(np.asarray(table[f"y2sun_{side}"], dtype=float).tolist())
            residual.extend((np.abs(x - 90.0) - z).tolist())
    return {"files": [p.name for p in files], "x2sun_ok_min_deg": float(min(x_ok)), "x2sun_ok_max_deg": float(max(x_ok)), "pitch_band_deg": float(min(90.0 - min(x_ok), max(x_ok) - 90.0)), "y2sun_unique_deg": sorted(set(round(v, 3) for v in y_all)), "z2sun_rule_max_residual_deg": float(np.max(np.abs(residual)))}


def obs_to_scene(frame: dict[str, Any]) -> np.ndarray:
    """Matrix taking Roman observatory axes (X boresight, Z sun-shield normal) into the scene frame named by the target configuration."""
    x = unit(frame["boresight_axis"])
    z = unit(frame["sun_axis"])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def nominal_attitude(sun_dirs: np.ndarray, reference: np.ndarray, pitch_deg: float) -> np.ndarray:
    """Per-sample R_IB (observatory body to inertial): Sun in the body X-Z plane at the pitch from +Z toward +X, boresight leaning toward the declared reference direction."""
    p = np.radians(pitch_deg)
    out = np.empty((len(sun_dirs), 3, 3))
    for i, s in enumerate(unit(sun_dirs)):
        # x0 completes the sun-pointing frame toward the reference; pitch rotates the body about Y so the Sun sits at +p from Z toward X
        x0 = unit(reference - np.dot(reference, s) * s)
        y = np.cross(s, x0)
        z_body = np.cos(p) * s - np.sin(p) * x0
        x_body = np.sin(p) * s + np.cos(p) * x0
        out[i] = np.column_stack([x_body, y, z_body])
    return out


def tdb_to_utc(jd_tdb: np.ndarray) -> list[datetime]:
    """Horizons TDB Julian dates to UTC datetimes through astropy's time scales."""
    from astropy.time import Time

    times = Time(np.asarray(jd_tdb, dtype=np.float64), format="jd", scale="tdb")
    return [t.to_datetime(timezone=UTC) for t in times.utc]


def _usd_safe(value: Any) -> Any:
    """customData carries no null; an absent value is written as the string none."""
    if value is None:
        return "none"
    if isinstance(value, dict):
        return {str(k): _usd_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if not value or any(isinstance(v, (list, tuple, dict)) for v in value):
            return json.dumps(value)
        items = [_usd_safe(v) for v in value]
        if len({type(v) for v in items}) > 1:
            return [float(v) for v in items] if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in items) else [str(v) for v in items]
        return items
    return value


def _set_custom(prim: Usd.Prim, key: str, value: Any) -> None:
    prim.SetCustomDataByKey(key, _usd_safe(json.loads(json.dumps(value, default=str))))


def facing_matrix(direction: np.ndarray) -> Gf.Matrix4d:
    """Rotation whose local +Z points along direction, so a distant light (which shines along its -Z) travels opposite it."""
    z = unit(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = unit(np.cross(helper, z))
    y = np.cross(z, x)
    return Gf.Matrix4d(*x, 0.0, *y, 0.0, *z, 0.0, 0.0, 0.0, 0.0, 1.0)


def new_layer_stage(path: Path) -> Usd.Stage:
    """A fresh stage at the scene convention: Z up, metres, /World default prim."""
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    return stage


def author_geometry_layer(path: Path, *, source_rel: str, matrix: np.ndarray, record: dict[str, Any]) -> Path:
    """The geometry layer: the converter's stage referenced untouched under /World/RomanObservatory with one measured scale, rotation and centring transform."""
    stage = new_layer_stage(path)
    holder = UsdGeom.Xform.Define(stage, "/World/RomanObservatory")
    holder.GetPrim().GetReferences().AddReference(source_rel)
    holder.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(*np.asarray(matrix, dtype=float).T.ravel()))
    Usd.ModelAPI(holder.GetPrim()).SetKind("assembly")
    _set_custom(holder.GetPrim(), "dt:alignment", record)
    stage.GetRootLayer().Save()
    return path


def author_metadata_layer(path: Path, *, mission_state: dict[str, Any], retrieved: dict[str, str], technical: dict[str, Any], measured: dict[str, Any]) -> Path:
    """The technical-metadata layer: repository values, the verified 2026 attributes with their citations, the corrections, and the measured checks, on /World."""
    stage = new_layer_stage(path)
    world = stage.GetPrimAtPath("/World")
    attributes = {}
    for name, row in mission_state["attributes"].items():
        attributes[name] = {k: v for k, v in row.items() if k != "sources"}
        attributes[name]["sources"] = [{**s, "retrieved_at_utc": retrieved.get(s["url"], "")} for s in row["sources"]]
    _set_custom(world, "dt:mission_state", attributes)
    _set_custom(world, "dt:technical_information", technical)
    _set_custom(world, "dt:corrections", {f"c{i:02d}": c for i, c in enumerate(mission_state.get("corrections", []))})
    _set_custom(world, "dt:measured_checks", measured)
    for name, row in mission_state["attributes"].items():
        value = row["value"]
        attr_name = f"dt:mission:{name}"
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            world.CreateAttribute(attr_name, Sdf.ValueTypeNames.Double, custom=True).Set(float(value))
        elif isinstance(value, list):
            world.CreateAttribute(attr_name, Sdf.ValueTypeNames.DoubleArray, custom=True).Set(Vt.DoubleArray([float(v) for v in value]))
        else:
            world.CreateAttribute(attr_name, Sdf.ValueTypeNames.String, custom=True).Set(str(value))
    stage.GetRootLayer().Save()
    return path


def author_flight_state_layer(path: Path, *, launch_utc: datetime, samples: dict[str, Any], default_index: int, sun: dict[str, Any], stars: dict[str, Any] | None, milestones: list[dict[str, Any]], record: dict[str, Any], environment: bool = True) -> Path:
    """The flight-state layer: time-sampled heliocentric and geocentric position, nominal attitude, Sun and Earth directions and solar distance on /World/FlightState, and, unless a consumer brings its own lights, the Sun light fixed at the default epoch with its series beside it."""
    stage = new_layer_stage(path)
    codes = np.asarray(samples["seconds_since_launch"], dtype=float)
    stage.SetTimeCodesPerSecond(1.0)
    stage.SetStartTimeCode(float(codes[0]))
    stage.SetEndTimeCode(float(codes[-1]))
    fs = UsdGeom.Xform.Define(stage, "/World/FlightState")
    translate = fs.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    orient = fs.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    prim = fs.GetPrim()
    attrs = {
        "dt:position_geocentric_m": prim.CreateAttribute("dt:position_geocentric_m", Sdf.ValueTypeNames.Double3, custom=True),
        "dt:sun_direction_scene": prim.CreateAttribute("dt:sun_direction_scene", Sdf.ValueTypeNames.Double3, custom=True),
        "dt:earth_direction_scene": prim.CreateAttribute("dt:earth_direction_scene", Sdf.ValueTypeNames.Double3, custom=True),
        "dt:solar_distance_au": prim.CreateAttribute("dt:solar_distance_au", Sdf.ValueTypeNames.Double, custom=True),
        "dt:sun_illuminance_lux": prim.CreateAttribute("dt:sun_illuminance_lux", Sdf.ValueTypeNames.Double, custom=True),
        "dt:sample_source": prim.CreateAttribute("dt:sample_source", Sdf.ValueTypeNames.Token, custom=True),
    }
    for i, t in enumerate(codes):
        translate.Set(Gf.Vec3d(*samples["position_heliocentric_m"][i]), t)
        orient.Set(Gf.Quatd(*samples["attitude_quat_wxyz"][i]), t)
        attrs["dt:position_geocentric_m"].Set(Gf.Vec3d(*samples["position_geocentric_m"][i]), t)
        attrs["dt:sun_direction_scene"].Set(Gf.Vec3d(*samples["sun_direction_scene"][i]), t)
        attrs["dt:earth_direction_scene"].Set(Gf.Vec3d(*samples["earth_direction_scene"][i]), t)
        attrs["dt:solar_distance_au"].Set(float(samples["solar_distance_au"][i]), t)
        attrs["dt:sun_illuminance_lux"].Set(float(samples["sun_illuminance_lux"][i]), t)
        attrs["dt:sample_source"].Set(samples["sample_source"][i], t)
    prim.CreateAttribute("dt:attitude:source", Sdf.ValueTypeNames.String, custom=True).Set("nominal_roll_table")
    prim.CreateAttribute("dt:launch_utc", Sdf.ValueTypeNames.String, custom=True).Set(launch_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
    _set_custom(prim, "dt:flight_state", record)
    _set_custom(prim, "dt:milestones", {m["name"]: m for m in milestones})
    if not environment:
        stage.GetRootLayer().Save()
        return path
    env = UsdGeom.Xform.Define(stage, "/World/Environment")
    light = UsdLux.DistantLight.Define(stage, "/World/Environment/Sun")
    light.CreateAngleAttr(float(sun["angle_deg"]))
    light.CreateIntensityAttr(float(samples["sun_illuminance_lux"][default_index]))
    light.CreateExposureAttr(0.0)
    light.CreateColorAttr(Gf.Vec3f(*sun["rgb_linear_luma1"]))
    light.CreateEnableColorTemperatureAttr(False)
    light.CreateNormalizeAttr(True)
    UsdGeom.Xformable(light).AddTransformOp().Set(facing_matrix(np.asarray(samples["sun_direction_scene"][default_index])))
    lp = light.GetPrim()
    lp.CreateAttribute("sun:epochUtc", Sdf.ValueTypeNames.String, custom=True).Set(samples["utc"][default_index])
    lp.CreateAttribute("sun:epochSecondsSinceLaunch", Sdf.ValueTypeNames.Double, custom=True).Set(float(codes[default_index]))
    lp.CreateAttribute("sun:illuminanceLuxAt1Au", Sdf.ValueTypeNames.Double, custom=True).Set(float(sun["illuminance_lux_1au"]))
    lp.CreateAttribute("sun:derivedFrom", Sdf.ValueTypeNames.String, custom=True).Set(sun["derived_from"])
    lp.CreateAttribute("sun:series", Sdf.ValueTypeNames.String, custom=True).Set("/World/FlightState dt:sun_illuminance_lux and dt:sun_direction_scene carry every epoch; this light is fixed at sun:epochUtc so a render needs no timeline")
    if stars:
        dome = UsdLux.DomeLight.Define(stage, "/World/Environment/StarDome")
        dome.CreateTextureFileAttr(Sdf.AssetPath(stars["texture"]))
        dome.CreateTextureFormatAttr("latlong")
        dome.CreateIntensityAttr(float(stars["intensity"]))
        dome.CreateExposureAttr(0.0)
        dome.CreateDiffuseAttr(0.0)
        dome.CreateSpecularAttr(0.0)
        dp = dome.GetPrim()
        dp.CreateAttribute("environment:domeRole", Sdf.ValueTypeNames.String, custom=True).Set("background_only")
        dp.CreateAttribute("environment:domeRationale", Sdf.ValueTypeNames.String, custom=True).Set(stars["rationale"])
    _set_custom(env.GetPrim(), "dt:environment", {"sun": {k: v for k, v in sun.items() if k != "rgb_linear_luma1"}, "default_epoch_utc": samples["utc"][default_index]})
    stage.GetRootLayer().Save()
    return path


def author_root(path: Path, *, sublayers: list[str], record: dict[str, Any]) -> Path:
    """The package root: the three layers composed strongest first, Z up, metres, /World default prim."""
    stage = new_layer_stage(path)
    stage.GetRootLayer().subLayerPaths = sublayers
    _set_custom(stage.GetPrimAtPath("/World"), "dt:package", record)
    stage.GetRootLayer().Save()
    return path


def technical_repository(tarball: Path) -> dict[str, Any]:
    """The mission overview and WFI overview from the repository snapshot, with every file's path and size."""
    out: dict[str, Any] = {"files": {}}
    with tarfile.open(tarball, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel = member.name.split("/", 1)[1] if "/" in member.name else member.name
            out["files"][rel] = member.size
            if rel.endswith(("MissionandObservatory.yaml", "WFI_overview.yaml", "VERSION.md")):
                text = tar.extractfile(member).read().decode("utf-8")
                key = Path(rel).stem
                out[key] = yaml.safe_load(text.replace("\t", " ")) if rel.endswith(".yaml") else text.strip()
    return out
