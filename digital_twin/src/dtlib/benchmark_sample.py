"""Export a capture set into the Benchmark team's synthetic dataset layout and validate it against their published schema.

The capture programs write one sidecar, one labels json and one .npy per annotator per view. This module turns a
capture set into Group 2's per-frame files (rgb png, depth npy, id pngs with label jsons), `frames.json` and
`episode_metadata.json`, and re-reads the result field by field against `synthetic_schema_v0.json` so the week 6
notebook displays one validation row per (frame, field) rather than asserting the sample is fine.

Camera convention: the sidecar's `camera_to_world` is the USD row-vector matrix (rows are the camera axes in
world, the last row is the position). A USD camera looks down its -Z axis with +Y up, so the column-vector
rotation is the transpose of the upper 3x3 and `R @ [0, 0, -1]` must equal the unit vector from the position to
the look-at point; the quaternion is written scalar-first (w, x, y, z) from that rotation.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation

from dtlib.render_category import validate_mission_physics_sidecar
from programs.imagestats import ID_PNG_GRAY16, ID_PNG_RGBA8_LE, decode_ids_png, encode_ids_png, flatten_alpha

SAMPLE_SCHEMA_ID = "jwst_inspect_benchmark_sample_v1"
FRAME_NAME = "frame_{index:06d}"
RECORD_FIELDS = ("camera_intrinsics", "camera_extrinsics", "inspector_state", "lighting_params", "material_params", "anomaly")
INTRINSIC_KEYS = ("fx", "fy", "cx", "cy", "width", "height")
PRESET_KEYS = ("variant", "sun_intensity", "sun_azimuth_deg", "sun_elevation_deg", "dome_intensity")
MATERIAL_KEYS = ("gold_roughness", "specular_scale")
EPISODE_KEYS = ("episode_id", "seed", "scene_usd", "scene_sha256")
ZONE_KEYS = ("keepout_m", "standoff_m", "corridor_m", "target_centre")
USD_CAMERA_FORWARD = np.array([0.0, 0.0, -1.0])


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> Path:
    """Write JSON through a temporary file so a reader never sees a partial record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _write_png(path: Path, array: np.ndarray) -> Path:
    temporary = path.with_suffix(path.suffix + ".tmp.png")
    Image.fromarray(np.ascontiguousarray(array)).save(temporary, format="PNG")
    temporary.replace(path)
    return path


def _write_npy(path: Path, array: np.ndarray) -> Path:
    temporary = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(temporary, array)
    temporary.replace(path)
    return path


def _require_keys(mapping: dict[str, Any], keys: tuple[str, ...], what: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise KeyError(f"{what} is missing {missing}; present keys are {sorted(mapping)}")


def trajectory_views(
    n: int,
    *,
    standoff_m: float,
    keepout_m: float,
    corridor_m: float,
    target_centre: tuple[float, float, float] | list[float],
    start_radius_m: float,
    elevation_deg: float,
    azimuth_start_deg: float,
    azimuth_sweep_deg: float,
    frame_dt_s: float,
    approach_fraction: float = 0.5,
) -> list[dict[str, Any]]:
    """Views v2 along a scripted approach from the corridor down to the standoff shell followed by an orbit at standoff, all looking at the target centre."""
    if n < 2:
        raise ValueError(f"a trajectory needs at least 2 frames, got n={n}")
    if not (0.0 < keepout_m < standoff_m <= start_radius_m <= corridor_m):
        raise ValueError(f"zone order violated: need 0 < keepout={keepout_m} < standoff={standoff_m} <= start_radius={start_radius_m} <= corridor={corridor_m}")
    if not (0.0 < approach_fraction <= 1.0):
        raise ValueError(f"approach_fraction must be in (0, 1], got {approach_fraction}")
    if frame_dt_s <= 0.0:
        raise ValueError(f"frame_dt_s must be positive, got {frame_dt_s}")
    centre = np.asarray(target_centre, dtype=np.float64).reshape(3)
    elevation = math.radians(elevation_deg)
    views: list[dict[str, Any]] = []
    positions: list[np.ndarray] = []
    for index in range(n):
        progress = index / (n - 1)
        radius = start_radius_m + (standoff_m - start_radius_m) * min(1.0, progress / approach_fraction)
        azimuth = math.radians(azimuth_start_deg + azimuth_sweep_deg * progress)
        direction = np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
        position = centre + radius * direction
        positions.append(position)
        views.append({"name": FRAME_NAME.format(index=index), "position": [float(c) for c in position], "look_at": [float(c) for c in centre]})
    steps_m = np.linalg.norm(np.diff(np.stack(positions), axis=0), axis=1)
    print(
        f"[TRAJECTORY done] frames={n} start_radius_m={start_radius_m:.3f} standoff_m={standoff_m:.3f} keepout_m={keepout_m:.3f} "
        f"sweep_deg={azimuth_sweep_deg:.1f} elevation_deg={elevation_deg:.1f} max_step_m={float(steps_m.max()):.3f} implied_max_speed_mps={float(steps_m.max()) / frame_dt_s:.3f}",
        flush=True,
    )
    return views


def camera_rotation(camera_to_world: list[list[float]] | np.ndarray, *, tolerance: float = 1e-4) -> np.ndarray:
    """Column-vector rotation (camera axes to world) from a USD row-vector camera_to_world matrix, checked orthonormal."""
    matrix = np.asarray(camera_to_world, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"camera_to_world must be 4x4, got shape {matrix.shape}")
    rotation = matrix[:3, :3].T
    drift = float(np.abs(rotation @ rotation.T - np.eye(3)).max())
    if drift > tolerance:
        raise ValueError(f"camera_to_world rotation is not orthonormal: max |R R^T - I| = {drift:.3e} > {tolerance}")
    return rotation


def camera_quaternion_wxyz(
    camera_to_world: list[list[float]] | np.ndarray,
    position: list[float] | np.ndarray,
    look_at: list[float] | np.ndarray,
    *,
    tolerance: float = 1e-4,
) -> list[float]:
    """Scalar-first quaternion of the camera pose, after checking the camera's -Z axis points from position to look_at."""
    rotation = camera_rotation(camera_to_world, tolerance=tolerance)
    matrix = np.asarray(camera_to_world, dtype=np.float64)
    eye = np.asarray(position, dtype=np.float64).reshape(3)
    translation_drift = float(np.abs(matrix[3, :3] - eye).max())
    if translation_drift > tolerance:
        raise ValueError(f"camera_to_world translation {matrix[3, :3].tolist()} disagrees with position {eye.tolist()} by {translation_drift:.3e}")
    target = np.asarray(look_at, dtype=np.float64).reshape(3)
    expected = target - eye
    distance = float(np.linalg.norm(expected))
    if distance <= 0.0:
        raise ValueError(f"look_at {target.tolist()} coincides with position {eye.tolist()}")
    forward = rotation @ USD_CAMERA_FORWARD
    error = float(np.linalg.norm(forward - expected / distance))
    if error > tolerance:
        raise ValueError(f"camera forward {forward.tolist()} does not point at look_at (unit vector {(expected / distance).tolist()}): error={error:.3e} > {tolerance}")
    return [float(c) for c in Rotation.from_matrix(rotation).as_quat(scalar_first=True)]


def frame_intrinsics(sidecar: dict[str, Any]) -> dict[str, Any]:
    """The intrinsics block the capture wrote, passed through unchanged."""
    block = sidecar.get("camera_intrinsics")
    if not isinstance(block, dict):
        raise KeyError(f"sidecar for view {sidecar.get('view')!r} has no camera_intrinsics block")
    _require_keys(block, INTRINSIC_KEYS, f"camera_intrinsics of view {sidecar.get('view')!r}")
    return {key: block[key] for key in INTRINSIC_KEYS} | {key: value for key, value in block.items() if key not in INTRINSIC_KEYS}


def _finite_difference(values: np.ndarray, dt_s: float) -> np.ndarray:
    """Central differences inside, one-sided at the ends; a single sample has zero rate."""
    if values.shape[0] < 2:
        return np.zeros_like(values)
    return np.gradient(values, dt_s, axis=0)


def _angular_velocities(rotations: list[np.ndarray], dt_s: float) -> np.ndarray:
    """Body rates from relative rotation vectors: central over two steps inside, one-sided at the ends."""
    count = len(rotations)
    rates = np.zeros((count, 3))
    if count < 2:
        return rates
    for index in range(count):
        earlier = max(0, index - 1)
        later = min(count - 1, index + 1)
        relative = Rotation.from_matrix(rotations[later]) * Rotation.from_matrix(rotations[earlier]).inv()
        rates[index] = relative.as_rotvec() / (dt_s * (later - earlier))
    return rates


def _load_capture(render_dir: Path, view: str) -> tuple[dict[str, Any], dict[str, Any]]:
    sidecar_path = render_dir / f"{view}.sidecar.json"
    labels_path = render_dir / f"{view}.labels.json"
    for path in (sidecar_path, labels_path):
        if not path.is_file():
            raise FileNotFoundError(f"capture file missing for view {view}: {path}")
    return json.loads(sidecar_path.read_text(encoding="utf-8")), json.loads(labels_path.read_text(encoding="utf-8"))


def _annotator_labels(labels: dict[str, Any], name: str, view: str) -> dict[str, Any]:
    """The idToLabels mapping of one segmentation annotator, from a capture labels json in either the nested `annotators` or the flat layout."""
    block = labels.get("annotators", {}).get(name) if isinstance(labels.get("annotators"), dict) else None
    if block is None:
        block = labels.get(name)
    if not isinstance(block, dict) or not isinstance(block.get("idToLabels"), dict):
        raise KeyError(f"labels json of view {view} carries no idToLabels for {name}; top-level keys are {sorted(labels)}")
    return {str(key): value for key, value in block["idToLabels"].items()}


def _load_buffer(render_dir: Path, sidecar: dict[str, Any], name: str, dtype: type, ndim: int) -> np.ndarray:
    entry = sidecar.get("buffers", {}).get(name)
    if entry is None:
        raise KeyError(f"view {sidecar.get('view')!r} has no {name} buffer; buffers present: {sorted(sidecar.get('buffers', {}))}")
    array = np.load(render_dir / entry["path"])
    if array.dtype != dtype or array.ndim != ndim:
        raise ValueError(f"view {sidecar.get('view')!r} buffer {name} is {array.dtype} ndim={array.ndim}, expected {np.dtype(dtype)} ndim={ndim}")
    return array


def _id_table(ids: np.ndarray, id_to_labels: dict[str, Any], view: str, buffer: str) -> tuple[list[int], dict[str, int]]:
    present, counts = np.unique(ids, return_counts=True)
    present_list = [int(i) for i in present.tolist()]
    missing = [i for i in present_list if str(i) not in id_to_labels]
    if missing:
        raise ValueError(f"view {view} {buffer}: ids {missing} are present in the buffer but absent from its labels json ({sorted(id_to_labels)})")
    return present_list, {str(i): int(c) for i, c in zip(present_list, counts.tolist(), strict=True)}


def export_sample(
    render_dir: Path,
    capture_report: dict[str, Any],
    out_dir: Path,
    *,
    schema: dict[str, Any],
    episode: dict[str, Any],
    preset: dict[str, Any],
    material: dict[str, Any],
    task_label: str,
    frame_dt_s: float,
    zones: dict[str, Any],
    image_tag: str,
    code_sha: str,
    class_ids: dict[str, int],
    lighting_presets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one Group 2 sample (per-frame files, frames.json, episode_metadata.json) from a capture set and return the episode metadata."""
    _require_keys(episode, EPISODE_KEYS, "episode")
    _require_keys(preset, PRESET_KEYS, "preset")
    _require_keys(material, MATERIAL_KEYS, "material")
    _require_keys(zones, ZONE_KEYS, "zones")
    task_enum = list(schema["frame"]["task_label"]["enum"])
    if task_label not in task_enum:
        raise ValueError(f"task_label {task_label!r} is not in the schema enum {task_enum}")
    if frame_dt_s <= 0.0:
        raise ValueError(f"frame_dt_s must be positive, got {frame_dt_s}")
    captures = list(capture_report.get("captures", []))
    if not captures:
        raise ValueError(f"capture report carries no captures (keys: {sorted(capture_report)})")
    files = schema["frame"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SAMPLE start] frames={len(captures)} render_dir={render_dir} out_dir={out_dir} task={task_label} frame_dt_s={frame_dt_s} preset={preset['variant']}", flush=True)

    centre = np.asarray(zones["target_centre"], dtype=np.float64).reshape(3)
    keepout_m = float(zones["keepout_m"])
    corridor_m = float(zones["corridor_m"])
    positions: list[np.ndarray] = []
    rotations: list[np.ndarray] = []
    per_frame: list[dict[str, Any]] = []
    sidecars: list[dict[str, Any]] = []
    shapes: set[tuple[int, int]] = set()

    for index, capture in enumerate(captures):
        view = str(capture["view"])
        sidecar, labels = _load_capture(render_dir, view)
        validate_mission_physics_sidecar(sidecar, lighting_presets)
        sidecars.append(sidecar)
        rgb = _load_buffer(render_dir, sidecar, "rgb", np.uint8, 3)
        depth = _load_buffer(render_dir, sidecar, "distance_to_camera", np.float32, 2)
        semantic = _load_buffer(render_dir, sidecar, "semantic_segmentation", np.uint32, 2)
        instance = _load_buffer(render_dir, sidecar, "instance_segmentation", np.uint32, 2)
        height, width = depth.shape
        if rgb.shape[:2] != (height, width) or semantic.shape != (height, width) or instance.shape != (height, width):
            raise ValueError(f"view {view} buffers disagree in size: rgb={rgb.shape} depth={depth.shape} semantic={semantic.shape} instance={instance.shape}")
        shapes.add((height, width))

        rgb_path = _write_png(out_dir / files["rgb"]["file"].format(frame=index), flatten_alpha(rgb))
        depth_path = _write_npy(out_dir / files["depth"]["file"].format(frame=index), depth.astype(np.float32, copy=False))

        semantic_labels = _annotator_labels(labels, "semantic_segmentation", view)
        semantic_ids, semantic_pixels = _id_table(semantic, semantic_labels, view, "semantic_segmentation")
        semantic_packed, semantic_encoding = encode_ids_png(semantic)
        semantic_png = _write_png(out_dir / files["semantic_segmentation"]["file"].format(frame=index), semantic_packed)
        semantic_map = {}
        for ident in semantic_ids:
            entry = semantic_labels[str(ident)]
            label = str(entry["class"]) if isinstance(entry, dict) else str(entry)
            semantic_map[str(ident)] = {"class": label, "class_id": class_ids.get(label)}
        _write_json(
            out_dir / files["semantic_segmentation"]["labels"].format(frame=index),
            {"view": view, "dtype": "uint32", "png_encoding": semantic_encoding, "idToLabels": semantic_map, "ids_present": semantic_ids, "pixels_per_id": semantic_pixels, "classes": files["semantic_segmentation"]["classes"]},
        )

        instance_labels = _annotator_labels(labels, "instance_segmentation", view)
        instance_ids, instance_pixels = _id_table(instance, instance_labels, view, "instance_segmentation")
        instance_packed, instance_encoding = encode_ids_png(instance)
        instance_png = _write_png(out_dir / files["instance_segmentation"]["file"].format(frame=index), instance_packed)
        _write_json(
            out_dir / files["instance_segmentation"]["mapping"].format(frame=index),
            {"view": view, "dtype": "uint32", "png_encoding": instance_encoding, "idToLabels": {str(i): instance_labels[str(i)] for i in instance_ids}, "ids_present": instance_ids, "pixels_per_id": instance_pixels},
        )

        position = np.asarray(sidecar["position"], dtype=np.float64).reshape(3)
        look_at = np.asarray(sidecar["look_at"], dtype=np.float64).reshape(3)
        quaternion = camera_quaternion_wxyz(sidecar["camera_to_world"], position, look_at)
        positions.append(position)
        rotations.append(camera_rotation(sidecar["camera_to_world"]))
        finite_depth = depth[np.isfinite(depth)]
        standoff = float(finite_depth.min()) if finite_depth.size else None
        radial = float(np.linalg.norm(position - centre))
        per_frame.append(
            {
                "frame": index,
                "view": view,
                "files": {
                    "rgb": rgb_path.name,
                    "depth": depth_path.name,
                    "semantic_segmentation": semantic_png.name,
                    "semantic_segmentation_labels": files["semantic_segmentation"]["labels"].format(frame=index),
                    "instance_segmentation": instance_png.name,
                    "instance_segmentation_mapping": files["instance_segmentation"]["mapping"].format(frame=index),
                },
                "camera_intrinsics": frame_intrinsics(sidecar),
                "camera_extrinsics": {"position_xyz_m": [float(c) for c in position], "quat_wxyz": quaternion, "look_at_xyz_m": [float(c) for c in look_at]},
                "inspector_state": {
                    "position_xyz_m": [float(c) for c in position],
                    "quat_wxyz": quaternion,
                    "lin_vel_mps": None,
                    "ang_vel_radps": None,
                    "standoff_m": standoff,
                    "radial_distance_m": radial,
                    "in_keep_out": bool(radial < keepout_m),
                    "in_corridor": bool(keepout_m <= radial <= corridor_m),
                },
                "lighting_params": {key: preset[key] for key in PRESET_KEYS} | {"exposure": sidecar.get("exposure")},
                "material_params": {key: material[key] for key in MATERIAL_KEYS},
                "anomaly": {"has_anomaly": False, "anomaly_class": None, "anomaly_component": None, "anomaly_bbox_xyxy": None},
                "task_label": task_label,
                "source": {
                    "render_dir": str(render_dir),
                    "sidecar": f"{view}.sidecar.json",
                    "semantic_segmentation_npy": sidecar["buffers"]["semantic_segmentation"]["path"],
                    "instance_segmentation_npy": sidecar["buffers"]["instance_segmentation"]["path"],
                    "total_spp": sidecar.get("total_spp"),
                    "renderer": sidecar.get("renderer"),
                },
            }
        )
        print(
            f"[SAMPLE step] frame={index + 1}/{len(captures)} view={view} size={width}x{height} semantic_ids={len(semantic_ids)} instance_ids={len(instance_ids)} "
            f"standoff_m={standoff if standoff is None else round(standoff, 3)} radial_m={radial:.3f} encoding={semantic_encoding}",
            flush=True,
        )

    if len(shapes) != 1:
        raise ValueError(f"frames disagree in resolution: {sorted(shapes)}")
    linear = _finite_difference(np.stack(positions), frame_dt_s)
    angular = _angular_velocities(rotations, frame_dt_s)
    for record, velocity, rate in zip(per_frame, linear, angular, strict=True):
        record["inspector_state"]["lin_vel_mps"] = [float(c) for c in velocity]
        record["inspector_state"]["ang_vel_radps"] = [float(c) for c in rate]

    height, width = next(iter(shapes))
    renderers = sorted({str(s.get("renderer")) for s in sidecars})
    spps = sorted({int(s.get("total_spp", 0)) for s in sidecars})
    metadata = {
        "schema_version": str(schema.get("schema_version")),
        "sample_schema": SAMPLE_SCHEMA_ID,
        "episode_id": episode["episode_id"],
        "seed": episode["seed"],
        "scene_usd": str(episode["scene_usd"]),
        "scene_sha256": str(episode["scene_sha256"]),
        "num_frames": len(per_frame),
        "renderer": renderers[0] if len(renderers) == 1 else renderers,
        "spp": spps[0] if len(spps) == 1 else spps,
        "resolution": [int(width), int(height)],
        "task": task_label,
        "created_utc": _utc_now(),
        "image_tag": image_tag,
        "code_git_sha": code_sha,
        "frame_dt_s": frame_dt_s,
        "rendered_stage": sorted({str(s.get("stage")) for s in sidecars}),
        "zones": {key: zones[key] for key in ZONE_KEYS},
        "lighting_variant": preset["variant"],
        "camera_convention": "usd camera looks down -Z with +Y up; quat_wxyz rotates camera axes into the world frame (/World, Z-up, metres)",
    }
    _write_json(out_dir / "frames.json", {"sample_schema": SAMPLE_SCHEMA_ID, "episode_id": episode["episode_id"], "frames": per_frame})
    _write_json(out_dir / "episode_metadata.json", metadata)
    print(f"[SAMPLE done] status=MEASURED frames={len(per_frame)} resolution={width}x{height} renderer={metadata['renderer']} spp={metadata['spp']} out_dir={out_dir}", flush=True)
    return metadata


def _read_id_png(path: Path, encoding: str) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    if encoding == ID_PNG_GRAY16 and array.dtype != np.uint16:
        raise ValueError(f"{path.name} declares {encoding} but decodes as {array.dtype} shape {array.shape}")
    if encoding == ID_PNG_RGBA8_LE and (array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 4):
        raise ValueError(f"{path.name} declares {encoding} but decodes as {array.dtype} shape {array.shape}")
    return decode_ids_png(array, encoding)


def _row(frame: int, field: str, *, present: bool, dtype_ok: bool | None = None, shape_ok: bool | None = None, keys_ok: bool | None = None, detail: str = "") -> dict[str, Any]:
    checks = [check for check in (present, dtype_ok, shape_ok, keys_ok) if check is not None]
    return {"frame": frame, "field": field, "present": present, "dtype_ok": dtype_ok, "shape_ok": shape_ok, "keys_ok": keys_ok, "pass": all(checks), "detail": detail}


def _check_id_field(out_dir: Path, frame: int, field: str, spec: dict[str, Any], record: dict[str, Any], expected_shape: tuple[int, int] | None, source_key: str, json_key: str) -> dict[str, Any]:
    png_path = out_dir / spec["file"].format(frame=frame)
    json_path = out_dir / spec[json_key].format(frame=frame)
    present = png_path.is_file() and json_path.is_file()
    if not present:
        return _row(frame, field, present=False, detail=f"missing {[p.name for p in (png_path, json_path) if not p.is_file()]}")
    label_json = json.loads(json_path.read_text(encoding="utf-8"))
    encoding = str(label_json.get("png_encoding", ""))
    try:
        ids = _read_id_png(png_path, encoding)
    except ValueError as exc:
        return _row(frame, field, present=True, dtype_ok=False, shape_ok=False, keys_ok=False, detail=str(exc))
    dtype_ok = ids.dtype == np.dtype(spec["dtype"])
    shape_ok = ids.ndim == 2 and (expected_shape is None or ids.shape == expected_shape)
    present_ids = [int(i) for i in np.unique(ids).tolist()]
    labels = label_json.get("idToLabels")
    keys_ok = isinstance(labels, dict) and all(str(i) in labels for i in present_ids)
    detail_parts = [f"ids={len(present_ids)}", f"encoding={encoding}"]
    recorded = label_json.get("ids_present")
    if recorded is not None:
        ids_match = [int(i) for i in recorded] == present_ids
        keys_ok = keys_ok and ids_match
        detail_parts.append(f"ids_match_recorded={ids_match}")
    pixels = label_json.get("pixels_per_id")
    if isinstance(pixels, dict):
        counted = dict(zip([str(i) for i in present_ids], [int(c) for c in np.unique(ids, return_counts=True)[1].tolist()], strict=True))
        pixels_match = {str(k): int(v) for k, v in pixels.items()} == counted
        keys_ok = keys_ok and pixels_match
        detail_parts.append(f"pixels_match_recorded={pixels_match}")
    source = record.get("source", {})
    source_npy = Path(str(source.get("render_dir", ""))) / str(source.get(source_key, "")) if source.get(source_key) else None
    if source_npy is not None and source_npy.is_file():
        identical = bool(np.array_equal(np.load(source_npy), ids))
        keys_ok = keys_ok and identical
        detail_parts.append(f"source_npy_identical={identical}")
    else:
        detail_parts.append("source_npy=absent")
    return _row(frame, field, present=True, dtype_ok=bool(dtype_ok), shape_ok=bool(shape_ok), keys_ok=bool(keys_ok), detail=" ".join(detail_parts))


def validate_sample(out_dir: Path, schema: dict[str, Any]) -> pd.DataFrame:
    """Re-read a written sample against the schema: one row per (frame, field) plus one for episode_metadata, with pass and detail."""
    out_dir = Path(out_dir)
    files = schema["frame"]
    frames_path = out_dir / "frames.json"
    metadata_path = out_dir / "episode_metadata.json"
    print(f"[VALIDATE start] out_dir={out_dir} schema_version={schema.get('schema_version')} fields={len(files)}", flush=True)
    rows: list[dict[str, Any]] = []
    if not frames_path.is_file():
        rows.append(_row(-1, "frames.json", present=False, detail=f"missing {frames_path}"))
        frames: list[dict[str, Any]] = []
    else:
        frames = list(json.loads(frames_path.read_text(encoding="utf-8")).get("frames", []))
        rows.append(_row(-1, "frames.json", present=True, shape_ok=len(frames) > 0, detail=f"frames={len(frames)}"))
    task_enum = list(files["task_label"]["enum"])

    for record in frames:
        frame = int(record["frame"])
        intrinsics = record.get("camera_intrinsics") if isinstance(record.get("camera_intrinsics"), dict) else None
        expected_shape = (int(intrinsics["height"]), int(intrinsics["width"])) if intrinsics and "height" in intrinsics and "width" in intrinsics else None

        rgb_path = out_dir / files["rgb"]["file"].format(frame=frame)
        if rgb_path.is_file():
            with Image.open(rgb_path) as image:
                rgb = np.asarray(image)
            shape_ok = rgb.ndim == 3 and rgb.shape[2] == 3 and (expected_shape is None or rgb.shape[:2] == expected_shape)
            rows.append(_row(frame, "rgb", present=True, dtype_ok=rgb.dtype == np.dtype(files["rgb"]["dtype"]), shape_ok=bool(shape_ok), detail=f"shape={list(rgb.shape)} dtype={rgb.dtype}"))
        else:
            rows.append(_row(frame, "rgb", present=False, detail=f"missing {rgb_path.name}"))

        depth_path = out_dir / files["depth"]["file"].format(frame=frame)
        if depth_path.is_file():
            depth = np.load(depth_path)
            finite = depth[np.isfinite(depth)]
            rows.append(
                _row(
                    frame,
                    "depth",
                    present=True,
                    dtype_ok=depth.dtype == np.dtype(files["depth"]["dtype"]),
                    shape_ok=depth.ndim == 2 and (expected_shape is None or depth.shape == expected_shape),
                    detail=f"shape={list(depth.shape)} dtype={depth.dtype} finite_fraction={finite.size / depth.size if depth.size else 0.0:.4f} min_m={float(finite.min()) if finite.size else None}",
                )
            )
        else:
            rows.append(_row(frame, "depth", present=False, detail=f"missing {depth_path.name}"))

        rows.append(_check_id_field(out_dir, frame, "semantic_segmentation", files["semantic_segmentation"], record, expected_shape, "semantic_segmentation_npy", "labels"))
        rows.append(_check_id_field(out_dir, frame, "instance_segmentation", files["instance_segmentation"], record, expected_shape, "instance_segmentation_npy", "mapping"))

        for field in RECORD_FIELDS:
            block = record.get(field)
            if not isinstance(block, dict):
                rows.append(_row(frame, field, present=False, detail="block absent or not a mapping"))
                continue
            wanted = list(files[field]["keys"])
            missing = [key for key in wanted if key not in block]
            shape_ok: bool | None = None
            detail = f"missing_keys={missing}" if missing else f"keys={len(wanted)}"
            if field == "camera_intrinsics" and not missing:
                shape_ok = expected_shape is not None and all(isinstance(block[k], int | float) for k in ("fx", "fy", "cx", "cy"))
            if field in ("camera_extrinsics", "inspector_state") and not missing:
                quaternion = np.asarray(block["quat_wxyz"], dtype=np.float64)
                shape_ok = len(block["position_xyz_m"]) == 3 and quaternion.shape == (4,) and abs(float(np.linalg.norm(quaternion)) - 1.0) < 1e-6
                detail += f" quat_norm={float(np.linalg.norm(quaternion)):.6f}"
            if field == "anomaly" and not missing and bool(block.get("has_anomaly")):
                mask_path = out_dir / files["anomaly"]["mask_file"].format(frame=frame)
                shape_ok = mask_path.is_file()
                detail += f" mask_present={mask_path.is_file()}"
            rows.append(_row(frame, field, present=True, shape_ok=shape_ok, keys_ok=not missing, detail=detail))

        task = record.get("task_label")
        rows.append(_row(frame, "task_label", present=task is not None, keys_ok=task in task_enum, detail=f"task={task!r} enum={task_enum}"))
        failing_so_far = sum(1 for row in rows if not row["pass"])
        print(f"[VALIDATE step] frame={frame + 1}/{len(frames)} rows={len(rows)} failing_so_far={failing_so_far} size={expected_shape}", flush=True)

    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        wanted = list(schema["episode_metadata"]["keys"])
        missing = [key for key in wanted if key not in metadata]
        count_ok = int(metadata.get("num_frames", -1)) == len(frames)
        task_ok = metadata.get("task") in task_enum
        rows.append(_row(-1, "episode_metadata", present=True, shape_ok=count_ok, keys_ok=not missing and task_ok, detail=f"missing_keys={missing} num_frames={metadata.get('num_frames')} frames_on_disk={len(frames)} task={metadata.get('task')!r}"))
    else:
        rows.append(_row(-1, "episode_metadata", present=False, detail=f"missing {metadata_path.name}"))

    table = pd.DataFrame(rows, columns=["frame", "field", "present", "dtype_ok", "shape_ok", "keys_ok", "pass", "detail"])
    failing = table[~table["pass"]]
    print(f"[VALIDATE done] status={'MEASURED' if failing.empty else 'FAILED'} rows={len(table)} frames={len(frames)} failing={len(failing)} fields_failing={sorted(failing['field'].unique().tolist())}", flush=True)
    return table
