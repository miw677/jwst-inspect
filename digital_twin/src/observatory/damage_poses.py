"""Inspector poses for damage sites: the fault pack's truth checked against its label table, and for each site and declared sphere the point where the pack's own survey line of sight crosses it, tilted off the specular direction when needed and rotated about the surface normal until a ray cast on the device with NVIDIA Warp reaches the site unoccluded."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import warp as wp

from observatory import section_views


def load_truth(scene_dir: Path, labels_csv: Path, *, position_tol_m: float, size_rtol: float) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Every drawn truth record of a fault-pack scene, keyed by anomaly key, refused unless each matches its label row's position and size."""
    scene_dir = Path(scene_dir)
    records = {r["anomaly_key"]: r for r in json.loads((scene_dir / "truth" / "simulator_truth.json").read_text(encoding="utf-8"))["simulator_truth"]["damage_labels"]}
    labels = pd.read_csv(labels_csv)
    labels = labels[(labels["scene"] == scene_dir.name) & (labels["drawn"].astype(str) == "True")].set_index("anomaly_key")
    rows = []
    for key, record in records.items():
        if key not in labels.index:
            raise ValueError(f"truth record {key} of {scene_dir.name} has no drawn row in {labels_csv}")
        row = labels.loc[key]
        offset = float(np.linalg.norm(np.asarray(record["centroid_world_m"], dtype=float) - row[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)))
        size_ratio = float(record["characteristic_size_m"]) / float(row["characteristic_size_m"])
        ok = offset <= position_tol_m and abs(size_ratio - 1.0) <= size_rtol and row["family_class"] == record["family_class"] and row["anomaly_prim"] == record["anomaly_prim"]
        rows.append({"anomaly_key": key, "family_class": record["family_class"], "characteristic_size_m": float(record["characteristic_size_m"]), "position_offset_m": offset, "size_ratio": size_ratio, "anomaly_prim": record["anomaly_prim"], "label_prim": row["anomaly_prim"], "matches": bool(ok)})
    check = pd.DataFrame(rows)
    if not check["matches"].all():
        raise ValueError(f"truth and label table disagree: {check[~check['matches']].to_dict(orient='records')}")
    extra = sorted(set(labels.index) - set(records))
    if extra:
        raise ValueError(f"drawn label rows without a truth record: {extra}")
    return records, check


def shell_point(site: np.ndarray, direction: np.ndarray, centre: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    """Where the ray from a site inside a sphere along a unit direction leaves the sphere, and its length."""
    offset = np.asarray(site, dtype=float) - np.asarray(centre, dtype=float)
    u = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    b, c = float(u @ offset), float(offset @ offset) - radius * radius
    if c >= 0:
        raise ValueError(f"site lies {math.sqrt(offset @ offset):.3f} m from the centre, not inside the {radius:.3f} m sphere")
    t = -b + math.sqrt(b * b - c)
    return np.asarray(site, dtype=float) + t * u, t


def rotate(vector: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """A vector rotated about a unit axis by a right-handed angle (Rodrigues)."""
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    v = np.asarray(vector, dtype=float)
    return v * math.cos(angle_rad) + np.cross(k, v) * math.sin(angle_rad) + k * (k @ v) * (1.0 - math.cos(angle_rad))


def off_specular(direction: np.ndarray, normal: np.ndarray, tangent: np.ndarray, min_angle_rad: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The line of sight tilted away from the outward normal (the side it lies on) to at least the least angle; returns the direction, the outward normal, the original angle and the applied tilt."""
    u = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    n = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    out = n if u @ n >= 0 else -n
    angle = math.acos(float(np.clip(u @ out, -1.0, 1.0)))
    if angle >= min_angle_rad:
        return u, out, angle, 0.0
    lateral = u - (u @ out) * out
    if np.linalg.norm(lateral) < 1e-9:
        lateral = np.asarray(tangent, dtype=float) - (np.asarray(tangent, dtype=float) @ out) * out
    lateral /= np.linalg.norm(lateral)
    tilted = math.cos(min_angle_rad) * out + math.sin(min_angle_rad) * lateral
    return tilted / np.linalg.norm(tilted), out, angle, min_angle_rad - angle


def warp_mesh(stage: Any, root: str, skip: tuple[str, ...], ignore_classes: tuple[str, ...], device: str) -> tuple[wp.Mesh, np.ndarray, np.ndarray, list[str]]:
    """Every visible labelled surface triangle under a root as a Warp mesh on the device, with each triangle's class index."""
    tris, owners, classes = section_views.labelled_triangles(stage, root, skip, ignore_classes)
    mesh = wp.Mesh(points=wp.array(tris.reshape(-1, 3), dtype=wp.vec3, device=device), indices=wp.array(np.arange(len(tris) * 3, dtype=np.int32), dtype=wp.int32, device=device))
    return mesh, tris, owners, classes


def first_hits(mesh: wp.Mesh, eyes: np.ndarray, points: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """First face hit and its distance on each segment from an eye towards a point (face -1 when the segment meets nothing)."""
    n = len(eyes)
    face = wp.zeros(n, dtype=wp.int32, device=device)
    distance = wp.zeros(n, dtype=wp.float32, device=device)
    wp.launch(section_views._first_hit, dim=n, inputs=[mesh.id, wp.array(np.asarray(eyes, dtype=np.float32), dtype=wp.vec3, device=device), wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=device), face, distance], device=device)
    return face.numpy(), distance.numpy()


def candidate_directions(record: dict[str, Any], view_position: np.ndarray, *, min_off_specular_rad: float, azimuth_step_rad: float) -> tuple[np.ndarray, np.ndarray, float, float, list[float]]:
    """The pack's line of sight from a site, tilted off specular if needed, then rotated about the outward normal in alternating steps; with the outward normal, the original angle, the tilt and the azimuths."""
    site = np.asarray(record["centroid_world_m"], dtype=float)
    pack = np.asarray(view_position, dtype=float) - site
    base, out, angle, tilt = off_specular(pack, record["surface_normal_world"], record["surface_tangent_world"], min_off_specular_rad)
    steps = int(math.floor(math.pi / azimuth_step_rad))
    azimuths = [0.0] + [s * k * azimuth_step_rad for k in range(1, steps + 1) for s in (1.0, -1.0)]
    return np.array([rotate(base, out, a) for a in azimuths]), out, angle, tilt, azimuths


def range_point(site: np.ndarray, direction: np.ndarray, range_m: float) -> np.ndarray:
    """The eye at a fixed range from a site along a direction."""
    if range_m <= 0:
        raise ValueError(f"range {range_m} m is not positive")
    u = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    return np.asarray(site, dtype=float) + range_m * u


def pick_candidate(clear: np.ndarray, outside: np.ndarray) -> int | None:
    """The first candidate whose segment to the site is clear and whose eye lies outside the keep-out shell, or None."""
    ok = np.asarray(clear, dtype=bool) & np.asarray(outside, dtype=bool)
    return int(np.argmax(ok)) if ok.any() else None


def range_pose(mesh: wp.Mesh, owners: np.ndarray, classes: list[str], record: dict[str, Any], view_position: np.ndarray, range_m: float, keep_out_centre: np.ndarray, keep_out_radius: float,
               *, min_off_specular_rad: float, azimuth_step_rad: float, tolerance_m: float, device: str) -> dict[str, Any]:
    """The inspector pose of one site at a fixed range: the first candidate direction whose eye lies outside the keep-out shell with a clear segment to the site; infeasible, with how many candidates each check refused, when none qualifies."""
    site = np.asarray(record["centroid_world_m"], dtype=float)
    directions, out, angle, tilt, azimuths = candidate_directions(record, view_position, min_off_specular_rad=min_off_specular_rad, azimuth_step_rad=azimuth_step_rad)
    eyes = np.array([range_point(site, d, range_m) for d in directions])
    face, distance = first_hits(mesh, eyes, np.repeat(site[None], len(eyes), axis=0), device)
    if (face < 0).any():
        raise RuntimeError(f"{record['anomaly_key']}: {int((face < 0).sum())} segments to the site meet no surface; the site's host is missing from the line-of-sight mesh")
    clear = distance >= range_m - tolerance_m
    keep_out = np.linalg.norm(eyes - np.asarray(keep_out_centre, dtype=float), axis=1)
    outside = keep_out > keep_out_radius
    pick = pick_candidate(clear, outside)
    i = 0 if pick is None else pick
    return {"anomaly_key": record["anomaly_key"], "family_class": record["family_class"], "feasible": pick is not None, "position": eyes[i].tolist(), "look_at": site.tolist(), "direction": directions[i].tolist(),
            "range_to_site_m": float(range_m), "pack_angle_to_normal_deg": math.degrees(angle), "tilt_applied_deg": math.degrees(tilt), "azimuth_deg": math.degrees(azimuths[i]),
            "candidates": len(eyes), "clear_candidates": int(clear.sum()), "outside_keep_out_candidates": int(outside.sum()), "first_hit_class": classes[int(owners[face[i]])], "first_hit_m": float(distance[i]),
            "keep_out_distance_m": float(keep_out[i]), "angle_to_normal_deg": math.degrees(math.acos(float(np.clip(directions[i] @ out, -1.0, 1.0))))}


def minimum_feasible_range(mesh: wp.Mesh, owners: np.ndarray, classes: list[str], record: dict[str, Any], view_position: np.ndarray, ranges_m: list[float], keep_out_centre: np.ndarray, keep_out_radius: float,
                           **rule: Any) -> dict[str, Any]:
    """The shortest range on an ascending ladder at which a site has a feasible fixed-range pose, with that pose; the last rung's refusal when no rung is feasible."""
    ladder = sorted(float(r) for r in ranges_m)
    if not ladder:
        raise ValueError("the range ladder is empty")
    for range_m in ladder:
        pose = range_pose(mesh, owners, classes, record, view_position, range_m, keep_out_centre, keep_out_radius, **rule)
        if pose["feasible"]:
            return pose
    return pose


def site_pose(mesh: wp.Mesh, owners: np.ndarray, classes: list[str], record: dict[str, Any], view_position: np.ndarray, centre: np.ndarray, radius: float, keep_out_centre: np.ndarray, keep_out_radius: float,
              *, min_off_specular_rad: float, azimuth_step_rad: float, tolerance_m: float, device: str) -> dict[str, Any]:
    """The inspector pose of one site on one sphere: the pack's line of sight from the site, tilted off specular if needed, rotated about the outward normal in alternating steps until its segment to the site is clear; occluded with its first hit when none is."""
    site = np.asarray(record["centroid_world_m"], dtype=float)
    directions, out, angle, tilt, azimuths = candidate_directions(record, view_position, min_off_specular_rad=min_off_specular_rad, azimuth_step_rad=azimuth_step_rad)
    eyes, lengths = zip(*(shell_point(site, d, centre, radius) for d in directions), strict=True)
    eyes, lengths = np.asarray(eyes), np.asarray(lengths)
    face, distance = first_hits(mesh, eyes, np.repeat(site[None], len(eyes), axis=0), device)
    if (face < 0).any():
        raise RuntimeError(f"{record['anomaly_key']}: {int((face < 0).sum())} segments to the site meet no surface; the site's host is missing from the line-of-sight mesh")
    clear = distance >= lengths - tolerance_m
    pick = int(np.argmax(clear)) if clear.any() else 0
    eye = eyes[pick]
    keep_out = float(np.linalg.norm(eye - np.asarray(keep_out_centre, dtype=float)))
    if keep_out <= keep_out_radius:
        raise RuntimeError(f"{record['anomaly_key']}: pose {keep_out:.3f} m from the keep-out centre lies inside the {keep_out_radius:.3f} m keep-out shell")
    return {"anomaly_key": record["anomaly_key"], "family_class": record["family_class"], "position": eye.tolist(), "look_at": site.tolist(), "direction": directions[pick].tolist(), "range_to_site_m": float(lengths[pick]),
            "pack_angle_to_normal_deg": math.degrees(angle), "tilt_applied_deg": math.degrees(tilt), "azimuth_deg": math.degrees(azimuths[pick]), "candidates_tried": int(pick + 1 if clear.any() else len(eyes)),
            "clear": bool(clear.any()), "first_hit_class": classes[int(owners[face[pick]])], "first_hit_m": float(distance[pick]), "keep_out_distance_m": keep_out,
            "angle_to_normal_deg": math.degrees(math.acos(float(np.clip(directions[pick] @ out, -1.0, 1.0))))}
