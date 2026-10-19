"""Publish compact, image-linked Group 2 delivery tables from already saved captures.

The capture worker owns the single-writer lifecycle. This module neither renders nor copies images and
does not change their full frame.json/metadata.json provenance. USD transforms multiply row vectors;
the delivered XYZW quaternion instead rotates target-frame column vectors into the camera frame.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from autonomous.environment.flight_math import rotate_vectors_xyzw
from autonomous.evaluation.artifact_io import atomic_json


DELIVERY_SCHEMA = "group3-capture-delivery-v1"
CALIBRATION_SCHEMA = "group3-capture-calibration-v1"
IDENTITY_COLUMNS = (
    "capture_id", "source_flight_id", "capture_run_id", "frame_id", "episode_id", "control_step",
    "sim_time_s", "capture_kind",
)
FRAME_COLUMNS = ("image_id", *IDENTITY_COLUMNS, "renderer", "image_path")
LABEL_COLUMNS = (
    "capture_id", "cam_x_m", "cam_y_m", "cam_z_m", "cam_qx", "cam_qy", "cam_qz", "cam_qw",
    "cam_vx_mps", "cam_vy_mps", "cam_vz_mps", "cam_wx_radps", "cam_wy_radps", "cam_wz_radps",
)
GT_COLUMNS = ("semantic_gt", "semantic_labels", "component_gt", "component_labels")
PAIR_COLUMNS = (*IDENTITY_COLUMNS, "realtime_rgb", "pathtraced_rgb", *GT_COLUMNS, "gt_status")
POSE_CONTRACT = {
    "position": "camera optical origin relative to mission_origin_m, in target axes",
    "quaternion": "target-to-camera active rotation of column vectors; XYZW; unit quaternion",
    "linear_velocity": "camera optical origin in target axes; v_body + omega_target cross offset_target",
    "angular_velocity": "rigid camera angular velocity in target axes, not body or camera axes",
    "target_frame": "world-aligned axes translated by the recorded scene.mission_origin_m",
    "camera_axes": "USD camera: -Z forward, +Y up",
    "units": {"position": "m", "linear_velocity": "m/s", "angular_velocity": "rad/s"},
    "transform_convention": "USD row vectors; translation in row 3",
}


def ensure_capture_identity(record):
    """Copy a record and retain its ID, or derive one from its explicit automatic capture identity.

    The run ID is mandatory when generating an ID: episode/step alone collide across flights and resets.
    Existing manual IDs remain unchanged. A missing source flight identity is never inferred from a run ID.
    """
    result = deepcopy(record)
    existing = result.get("capture_id")
    if existing is not None:
        result["capture_id"] = _identity_text(existing, "capture_id")
        return result
    run_id = _identity_text(result.get("capture_run_id"), "capture_run_id")
    identity = [run_id, *(_integer(result.get(key), key) for key in ("frame_id", "episode_id", "control_step"))]
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    result["capture_id"] = "capture_" + digest
    return result


def append_delivery_tables(root, record, *, option, capture_kind="auto"):
    """Validate and atomically upsert Option A pose tables or Option B RGB/GT pairs.

    A root has one option. Replaying an identical capture is idempotent; conflicting identities, calibrations
    or labels fail before any table is changed. Each file is atomically replaced, with manifest published last;
    interrupted multi-file publication can be completed by replaying the same capture. All deliverable file
    references are relative to root. Recorded asset paths inside scene provenance are not delivery references.
    """
    option = _option_name(option)
    capture_kind = "auto" if capture_kind == "automatic" else capture_kind
    if capture_kind not in ("auto", "manual"):
        raise ValueError("capture_kind must be auto or manual")
    recorded_kind = record.get("capture_kind", capture_kind)
    recorded_kind = "auto" if recorded_kind == "automatic" else recorded_kind
    if recorded_kind != capture_kind:
        raise ValueError("capture_kind disagrees with the capture record")
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Delivery root must be the existing directory containing the saved capture")
    record = ensure_capture_identity(record)
    identity = _identity_row(record, capture_kind)
    paths = {key: _relative_file(root, record.get(key)) for key in ("realtime_rgb", "pathtraced_rgb")}
    if paths["realtime_rgb"] == paths["pathtraced_rgb"]:
        raise ValueError("RT and PT must reference separate saved image files")
    if option == "A":
        labels, calibration = _camera_labels_and_calibration(record)
    else:
        labels, calibration = [], _camera_calibration(record, required=False)
    calibration_id = "calibration_" + hashlib.sha256(_canonical_json(calibration).encode()).hexdigest()
    provenance = _capture_provenance(root, record, identity, calibration_id)
    destinations = {name: _output_path(root, name) for name in (
        "manifest.json", "calibration.json", "frames.csv", "labels.csv", "pairs.csv",
    )}
    manifest = _read_json(destinations["manifest.json"], {
        "schema": DELIVERY_SCHEMA, "option": option,
        "tables": {"frames": "frames.csv", "labels": "labels.csv"} if option == "A" else {"pairs": "pairs.csv"},
        "calibration": "calibration.json", "pose_contract": POSE_CONTRACT,
        "identity_contract": {
            "source_flight_id": "original flight identity, null when not recorded",
            "capture_run_id": "capture-session identity; never a substitute for source_flight_id",
            "capture_id": "one saved RT/PT capture; existing manual ID or hash of run/frame/episode/step",
            "image_id": "capture_id plus renderer; RT and PT share one capture label",
        },
        "captures": {},
    })
    if manifest.get("schema") != DELIVERY_SCHEMA or manifest.get("option") != option:
        raise ValueError("Existing delivery manifest has a different schema or option")
    calibrations = _read_json(destinations["calibration.json"], {
        "schema": CALIBRATION_SCHEMA, "pose_contract": POSE_CONTRACT, "calibrations": {},
    })
    if calibrations.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError("Existing camera calibration has an unknown schema")
    _merge_entry(manifest["captures"], identity["capture_id"], provenance, "capture provenance")
    _merge_entry(calibrations["calibrations"], calibration_id, calibration, "camera calibration")
    if option == "A":
        frames = [dict(image_id=identity["capture_id"] + ":" + renderer, **identity,
                       renderer=renderer, image_path=paths[key])
                  for renderer, key in (("realtime", "realtime_rgb"), ("pathtraced", "pathtraced_rgb"))]
        label = dict(zip(LABEL_COLUMNS, [identity["capture_id"], *labels], strict=True))
        tables = [(destinations["frames.csv"], FRAME_COLUMNS, "image_id", frames),
                  (destinations["labels.csv"], LABEL_COLUMNS, "capture_id", [label])]
    else:
        gt_paths, gt_status = _gt_paths(root, record)
        tables = [(destinations["pairs.csv"], PAIR_COLUMNS, "capture_id",
                   [dict(**identity, **paths, **gt_paths, gt_status=gt_status)])]
    # Read and validate every previous table before any write, including cross-table ID conflicts.
    merged_tables = [(path, columns, _merge_rows(path, columns, key, rows)) for path, columns, key, rows in tables]
    for path, columns, rows in merged_tables:
        _atomic_csv(path, columns, rows)
    atomic_json(destinations["calibration.json"], calibrations, nonfinite="error", sort_keys=True)
    atomic_json(destinations["manifest.json"], manifest, nonfinite="error", sort_keys=True)
    return {"capture_id": identity["capture_id"], "option": option, "tables": deepcopy(manifest["tables"]),
            "manifest": "manifest.json", "calibration": "calibration.json"}


def _identity_row(record, capture_kind):
    """Preserve recorded run/flight relationships and reject invalid frame/time identities."""
    identity = {"capture_id": record["capture_id"]}
    for key in ("source_flight_id", "capture_run_id"):
        identity[key] = _identity_text(record[key], key) if record.get(key) not in (None, "") else ""
    for key in ("frame_id", "episode_id", "control_step"):
        identity[key] = _integer(record.get(key), key)
    time = _array(record.get("sim_time_s"), (), "sim_time_s").item()
    if time < 0:
        raise ValueError("sim_time_s must be nonnegative")
    identity.update(sim_time_s=time, capture_kind=capture_kind)
    return identity


def _camera_labels_and_calibration(record):
    """Validate rigid camera/body consistency, then convert actual camera pose and origin velocity."""
    for key, expected in (("coordinate_frame", "target"), ("quaternion_order", "xyzw"), ("units", "m-rad-s")):
        if record.get(key, expected) != expected:
            raise ValueError(f"Capture {key} must be {expected}")
    if record.get("state_source", "truth") != "truth":
        raise ValueError("Camera labels require recorded truth state")
    scene, state = record.get("scene", {}), record.get("true_state", {})
    origin = _array(scene.get("mission_origin_m"), (3,), "scene.mission_origin_m")
    position = _array(state.get("position_m"), (3,), "true_state.position_m")
    quaternion = _array(state.get("quaternion_xyzw"), (4,), "true_state.quaternion_xyzw")
    norm = float(np.linalg.norm(quaternion))
    if not np.isclose(norm, 1.0, atol=1e-4, rtol=0):
        raise ValueError("true_state.quaternion_xyzw must be normalized")
    quaternion = quaternion / norm
    rotation = rotate_vectors_xyzw(np.repeat(quaternion[None, :], 3, axis=0), np.eye(3)).T
    velocity = _array(state.get("linear_velocity_mps"), (3,), "true_state.linear_velocity_mps")
    angular_velocity = _array(state.get("angular_velocity_radps"), (3,), "true_state.angular_velocity_radps")
    camera_world = _rigid_transform(record.get("camera_world_transform_gt"), "camera_world_transform_gt")
    camera_in_body = _rigid_transform(record.get("camera_in_body_transform"), "camera_in_body_transform")
    body_world = np.eye(4)
    body_world[:3, :3], body_world[3, :3] = rotation.T, position + origin
    if not np.allclose(camera_world, camera_in_body @ body_world, atol=1e-4, rtol=0):
        raise ValueError("Actual camera transform disagrees with truth body pose and fixed camera extrinsics")
    camera_position = camera_world[3, :3] - origin
    # USD camera-to-world row rotation is also the target-to-camera column rotation.
    camera_quaternion = _rotation_quaternion(camera_world[:3, :3])
    offset_target = rotation @ camera_in_body[3, :3]
    with np.errstate(over="ignore", invalid="ignore"):
        camera_velocity = velocity + np.cross(angular_velocity, offset_target)
    labels = np.concatenate((camera_position, camera_quaternion, camera_velocity, angular_velocity))
    if not np.isfinite(labels).all():
        raise ValueError("Computed camera labels must be finite")
    labels = labels.tolist()
    return labels, _camera_calibration(record, required=True)


def _camera_calibration(record, *, required):
    """Keep available static calibration; historical Option B segmentation pairs need no pose truth."""
    resolution = record.get("resolution")
    if resolution is not None or required:
        if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
            raise ValueError("Camera resolution must contain width and height")
        resolution = [_integer(item, "resolution", minimum=1) for item in resolution]
    intrinsics = record.get("intrinsics_pixels")
    if intrinsics is not None or required:
        intrinsics = _array(intrinsics, (3, 3), "intrinsics_pixels")
        if (intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
                or not np.allclose(intrinsics[2], [0, 0, 1], atol=1e-8, rtol=0)):
            raise ValueError("Camera intrinsics must have positive focal lengths and homogeneous last row")
        intrinsics = intrinsics.tolist()
    extrinsics = record.get("camera_in_body_transform")
    if extrinsics is not None or required:
        extrinsics = _rigid_transform(extrinsics, "camera_in_body_transform").tolist()
    fields = (resolution, intrinsics, extrinsics)
    status = "complete" if all(value is not None for value in fields) else (
        "partial" if any(value is not None for value in fields) or record.get("camera_calibration") else "not_available")
    calibration = {
        "status": status, "resolution": resolution, "intrinsics_pixels": intrinsics,
        "camera_in_body_transform": extrinsics, "camera_calibration": record.get("camera_calibration", {}),
        "camera_prim": record.get("camera_prim"), "source_camera_prim": record.get("source_camera_prim"),
    }
    return json.loads(_canonical_json(calibration))


def _capture_provenance(root, record, identity, calibration_id):
    """Link the original metadata without repacking its truth/telemetry into compact training tables."""
    metadata = record.get("metadata_path")
    if metadata is None:
        folder = Path(record["realtime_rgb"]).parent
        candidates = [folder / name for name in ("metadata.json", "frame.json")]
        existing = [path for path in candidates if path.exists()]
        metadata = existing[0] if len(existing) == 1 else None
    if metadata is not None and not Path(metadata).is_absolute():
        metadata = root / metadata
    provenance = {
        "source_flight_id": identity["source_flight_id"] or None,
        "source_flight_identity_status": "recorded" if identity["source_flight_id"] else "unknown",
        "capture_run_id": identity["capture_run_id"] or None,
        "frame_id": identity["frame_id"], "episode_id": identity["episode_id"],
        "control_step": identity["control_step"], "capture_kind": identity["capture_kind"],
        "calibration_id": calibration_id, "scene": _scene_identity(record.get("scene", {})),
        "metadata_path": _relative_file(root, metadata) if metadata is not None else None,
    }
    for key in ("factory_sha256", "group2_schema_reference", "group2_schema_sha256", "captured_at",
                "taxonomy_version", "semantic_gt_renderer"):
        if key in record:
            provenance[key] = record[key]
    provenance["renderers"] = {key: record.get(key, {}).get("renderer") for key in ("realtime", "pathtraced")}
    return json.loads(_canonical_json(provenance))


def _scene_identity(scene):
    """The capture's scene without its source contract, which the manifest names by digest only.

    The contract (about 200 KB of per-mesh survey spans, identical for every capture of a run) stays in each
    capture's frame.json, reached through ``metadata_path``; ``sha256`` is the digest of its canonical JSON
    (sorted keys, no spaces), so a reader can check the linked record against it. Keeping the whole contract
    in every entry grew the manifest by 200 KB per saved pair, and since each append rewrites the manifest,
    dense captures slowed down pair by pair (190 MB and 21 s per pair after 518 pairs on 2026-10-16).
    """
    if not isinstance(scene, dict):
        return scene
    scene = dict(scene)
    contract = scene.get("source_contract")
    if isinstance(contract, (dict, list)):
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        scene["source_contract"] = {"sha256": digest, "recorded_in": "metadata_path"}
    return scene


def _gt_paths(root, record):
    """Publish verified GT only when all four real files exist; absent GT stays explicitly unavailable."""
    present = [key for key in GT_COLUMNS if record.get(key) not in (None, "")]
    verified = record.get("semantic_gt_verified", False)
    if not isinstance(verified, bool):
        raise ValueError("semantic_gt_verified must be a boolean")
    if present and len(present) != len(GT_COLUMNS):
        raise ValueError("Option B requires both GT masks and both label tables, or no GT")
    if verified and not present:
        raise ValueError("Verified GT has no saved GT files")
    if present and not verified:
        raise ValueError("Saved GT must be verified before Option B delivery")
    if not present:
        return {key: "" for key in GT_COLUMNS}, "not_available"
    paths = {key: _relative_file(root, record[key]) for key in GT_COLUMNS}
    all_files = [*paths.values(), *(_relative_file(root, record[key]) for key in ("realtime_rgb", "pathtraced_rgb"))]
    if len(set(all_files)) != len(all_files):
        raise ValueError("GT masks, label tables and RGB images must reference separate files")
    return paths, "verified"


def _rigid_transform(value, name):
    """Reject scaled, reflected, nonfinite or column-convention matrices before computing labels."""
    matrix = _array(value, (4, 4), name)
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
        raise ValueError(f"{name} must be a rigid USD row-vector transform")
    return matrix


def _rotation_quaternion(matrix):
    """Convert a proper column-vector rotation to deterministic unit XYZW without a Torch dependency."""
    a, b, c = matrix
    symmetric = np.array([
        [a[0] - b[1] - c[2], a[1] + b[0], a[2] + c[0], c[1] - b[2]],
        [a[1] + b[0], b[1] - a[0] - c[2], b[2] + c[1], a[2] - c[0]],
        [a[2] + c[0], b[2] + c[1], c[2] - a[0] - b[1], b[0] - a[1]],
        [c[1] - b[2], a[2] - c[0], b[0] - a[1], a[0] + b[1] + c[2]],
    ])
    quaternion = np.linalg.eigh(symmetric)[1][:, -1]
    sign_index = 3 if abs(quaternion[3]) > 1e-12 else int(np.argmax(np.abs(quaternion[:3])))
    if quaternion[sign_index] < 0:
        quaternion = -quaternion
    return quaternion / np.linalg.norm(quaternion)


def _option_name(value):
    normalized = str(value).lower().replace("_", "")
    if normalized not in ("a", "b", "optiona", "optionb"):
        raise ValueError("Delivery option must be A/optionA or B/optionB")
    return normalized[-1].upper()


def _identity_text(value, name):
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} must be a nonempty recorded string without control characters")
    return value


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return int(value)


def _array(value, shape, name):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numbers with shape {shape}") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numbers with shape {shape}")
    return array


def _relative_file(root, value):
    if value is None or not Path(value).is_absolute():
        raise ValueError("Saved capture file paths must be absolute")
    path = Path(value).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Capture file escapes the delivery root")
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("Delivery requires an existing, nonempty capture file")
    return path.relative_to(root).as_posix()


def _output_path(root, filename):
    path = root / filename
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError("Delivery output path escapes its root or is a symbolic link")
    return path


def _canonical_json(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Unsupported capture metadata type: {type(item).__name__}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=convert)


def _read_json(path, default):
    if not path.exists():
        return deepcopy(default)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Delivery metadata must be a JSON object")
    _canonical_json(value)
    return value


def _merge_entry(entries, key, value, name):
    if key in entries and entries[key] != value:
        raise ValueError(f"Conflicting {name} for {key}")
    entries[key] = value


def _merge_rows(path, columns, key, incoming):
    """Check exact schemas and unique keys before constructing a stable-order, idempotent table."""
    rows = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != list(columns):
                raise ValueError(f"Unknown delivery CSV schema: {path.name}")
            for values in reader:
                if len(values) != len(columns):
                    raise ValueError(f"Malformed delivery CSV row: {path.name}")
                row = dict(zip(columns, values, strict=True))
                if not row[key] or row[key] in rows:
                    raise ValueError(f"Duplicate or empty delivery key: {path.name}")
                rows[row[key]] = row
    for row in incoming:
        row = {column: str(row[column]) for column in columns}
        _merge_entry(rows, row[key], row, "delivery row")
    return list(rows.values())


def _atomic_csv(path, columns, rows):
    """Replace one complete table using a unique temporary file in the same directory."""
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
