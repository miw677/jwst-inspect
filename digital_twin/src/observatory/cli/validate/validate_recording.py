"""Validate retained scientific buffers, calibration and annotation isolation."""

import argparse
import csv
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np

from observatory.layout import package_root

study = package_root()
from observatory.capture_contract import validate_payload_camera
from observatory.common import atomic_json, knob, sha256


def accepted_encounter_receipt(state, packet):
    world = state["snapshot"]
    encounter = state["state"]["encounter"]
    if packet["et"] != world["et"] or packet["environment_branch"] != world["branch"] or packet != encounter["packet"]:
        raise ValueError("captured inspector and retained composite physical state disagree")
    directory = Path(encounter["directory"]).resolve()
    matches = []
    for path in directory.glob("*.checkpoint.json"):
        checkpoint = json.loads(path.read_text())
        core = checkpoint["core"]
        if core["step_id"] != packet["step_id"] or core["et"] != packet["et"]:
            continue
        receipt_path = Path(checkpoint["receipt"]).resolve()
        if receipt_path.parent != directory or sha256(receipt_path) != checkpoint["receipt_sha256"]:
            raise ValueError("encounter geometry receipt identity differs")
        receipt = json.loads(receipt_path.read_text())
        if hashlib.sha256(json.dumps(core, sort_keys=True, allow_nan=False).encode()).hexdigest() != receipt["checkpoint_core_sha256"]:
            raise ValueError("encounter geometry checkpoint core changed")
        if receipt["state"] != packet or core["environment"] != receipt["environment"]:
            raise ValueError("camera physical packet differs from accepted encounter receipt")
        matches.append((receipt["environment"]["target"], receipt_path, checkpoint["receipt_sha256"]))
    if len(matches) != 1:
        raise ValueError(f"expected one source geometry receipt at captured epoch; found {len(matches)}")
    target, path, digest = matches[0]
    index = state["body_names"].index(encounter["target"])
    if target["name"] != encounter["target"]:
        raise ValueError("mounted target differs from encounter geometry")
    np.testing.assert_array_equal(target["state"], world["states"][index])
    np.testing.assert_array_equal(target["body_to_inertial"], world["orientations"][target["name"]])
    return target, {"path": str(path), "sha256": digest}


def mounted_target(state):
    camera = state["camera"]
    packet = camera["inspector_packet"]
    world = state["snapshot"]
    expected = {"et": world["et"], "world_branch": world["branch"], "inspector_branch": packet["branch"], "inspector_step_id": packet["step_id"]}
    if camera["composite_epoch"] != expected:
        raise ValueError("mounted camera and retained composite epoch disagree")
    source = camera["engineering"]
    if sha256(source["path"]) != source["sha256"]:
        raise ValueError("mounted camera engineering source changed")
    engineering = json.loads(Path(source["path"]).read_text())["camera"]
    if engineering != camera["reference_instrument"]:
        raise ValueError("mounted camera reference instrument differs from its hashed source")
    return accepted_encounter_receipt(state, packet)


def inspector_target(state):
    encounter = state["state"]["encounter"]
    packet = encounter["packet"]
    _, receipt = accepted_encounter_receipt(state, packet)
    asset = encounter["asset"]
    source = asset["engineering"]
    if sha256(asset["path"]) != asset["sha256"] or sha256(source["path"]) != source["sha256"]:
        raise ValueError("inspector geometry source changed")
    engineering = json.loads(Path(source["path"]).read_text())
    np.testing.assert_array_equal(engineering["body_bounds_m"], packet["body_bounds_m"])
    return {
        "name": packet["name"],
        "state": packet["body_state"],
        "body_to_inertial": packet["body_to_inertial"],
        "bounds_body_m": engineering["body_bounds_m"],
    }, {**receipt, "geometry_source": source}


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for item in manifest["files"]:
        path = Path(item["path"])
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"scientific artifact changed: {path}")

    def resolve(value):
        if isinstance(value, dict):
            if "array_file" in value:
                result = np.load(directory / value["array_file"], allow_pickle=False)
                if list(result.shape) != value["shape"] or str(result.dtype) != value["dtype"]:
                    raise ValueError("array metadata mismatch")
                return result
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        return value

    data = resolve(json.loads((directory / "replicator.json").read_text()))
    state = json.loads((directory / "state.json").read_text())
    camera = state["camera"]
    width, height = camera["resolution"]
    validate_payload_camera(data, camera)
    values = {key: next(iter(value.values())) for key, value in data["annotators"].items()}
    for name in ("rgb", "distance_to_camera", "semantic_segmentation", "instance_segmentation"):
        if values[name]["data"].shape[:2] != (height, width):
            raise ValueError(f"buffer resolution mismatch: {name}")
    rgb = values["rgb"]["data"]
    depth = values["distance_to_camera"]["data"]
    semantic = values["semantic_segmentation"]
    instance = values["instance_segmentation"]
    params = values["CameraParams"]
    assert rgb.dtype == np.uint8 and semantic["data"].dtype == np.uint32 and instance["data"].dtype == np.uint32
    assert depth.dtype == np.float32 and not np.isnan(depth).any() and np.all(depth > 0)
    np.testing.assert_array_equal(params["renderProductResolution"], camera["resolution"])
    np.testing.assert_allclose(
        params["cameraViewTransform"].reshape(4, 4), np.linalg.inv(camera["matrix_stage_units"]), rtol=0, atol=knob("OBS_RECORDING_CAMERA_MATRIX_TOL", 1e-6)
    )
    np.testing.assert_allclose(params["metersPerSceneUnit"], camera["meters_per_unit"], rtol=0, atol=0)
    mounted = camera.get("selection") == "mounted_reference_instrument"
    target, receipt = mounted_target(state) if mounted else inspector_target(state) if state["state"]["focus"] == "VERITAS" else (None, None)
    focus = target["name"] if target else state["state"]["focus"]
    ids = [
        int(key)
        for key, value in semantic["idToLabels"].items()
        if focus.casefold() in {label.strip().casefold() for label in value.get("class", "").split(",")}
    ]
    assert ids, f"focused body is missing from semantic labels: {focus}"
    selected = np.isin(semantic["data"], ids)
    assert selected.any() and np.isfinite(depth[selected]).all()
    i = state["body_names"].index(focus) if target is None else None
    body = np.asarray(target["state"][:3] if target else state["snapshot"]["states"][i][:3])
    eye = np.asarray(camera["eye_eclipj2000_m"])
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.stack(
        (
            (x - width / 2) * camera["horizontal_aperture_usd"] / (width * camera["focal_length_usd"]),
            -(y - height / 2) * camera["vertical_aperture_usd"] / (height * camera["focal_length_usd"]),
            -np.ones_like(x),
        ),
        axis=-1,
    )
    rays = rays[selected]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    points = eye - body + (rays @ np.asarray(camera.get("camera_to_eclipj2000", camera.get("body_to_eclipj2000"))).T) * depth[selected, None]
    if target is not None:
        local = points @ np.asarray(target["body_to_inertial"])
        bounds = np.asarray(target["bounds_body_m"])
        tolerance = knob("OBS_RECORDING_SPACECRAFT_BOUNDS_TOL_M", 0.05)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("spacecraft bounds tolerance must be positive and finite")
        if np.any(local < bounds[0] - tolerance) or np.any(local > bounds[1] + tolerance):
            raise ValueError("depth or camera calibration places target pixels outside retained source spacecraft bounds")
        geometry = {
            "method": "source body-frame bounding envelope; not an exact mesh raycast or coverage test",
            "receipt": receipt,
            "source_bounds_body_m": bounds.tolist(),
            "reconstructed_bounds_body_m": [local.min(axis=0).tolist(), local.max(axis=0).tolist()],
            "tolerance_m": tolerance,
        }
    else:
        radius = np.linalg.norm(points, axis=1)
        expected = np.asarray(state["radii_m"][i])
        tolerance = knob("OBS_RECORDING_BODY_SHELL_RELATIVE_TOL", 0.02)
        assert radius.min() > expected.min() * (1 - tolerance) and radius.max() < expected.max() * (1 + tolerance), (
            "depth units or camera calibration place the visible surface outside its physical body shell"
        )
        geometry = {
            "method": "physical body shell",
            "reconstructed_surface_radius_m_range": [float(radius.min()), float(radius.max())],
            "tolerance_fraction": tolerance,
        }
    for labels in (semantic, instance):
        missing = set(map(int, np.unique(labels["data"]))) - set(map(int, labels["idToLabels"]))
        if missing:
            raise ValueError(f"visible segmentation ids lack retained labels: {sorted(missing)}")
    with (directory / "physical_state.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(state["body_names"])
    for index, row in enumerate(rows):
        assert row["body"] == state["body_names"][index]
        assert float(row["et_tdb_s"]) == state["snapshot"]["et"] and (row["active"] == "True") == state["snapshot"]["active"][index]
        expected = np.asarray(state["snapshot"]["states"][index], dtype=float)
        np.testing.assert_array_equal([float(row[key]) if row[key] else np.nan for key in ("x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s")], expected)
    summary = {
        "directory": str(directory),
        "manifest_sha256": sha256(directory / "manifest.json"),
        "resolution": [width, height],
        "focus": focus,
        "operator_focus": state["state"]["focus"],
        "foreground_pixels": int(selected.sum()),
        "depth_m_range": [float(depth[selected].min()), float(depth[selected].max())],
        "geometry": geometry,
        "semantic_ids": ids,
        "camera_model": params["cameraModel"],
        "renderer_reference_time": data["reference_time"],
    }
    return values, state, summary


def sequence(source):
    if source["status"] != "completed" or len(source["frames"]) != source["count"]:
        raise ValueError("sequence is not complete")
    summaries = []
    comparisons = []
    previous = None
    writers = set()
    products = set()
    steps = []
    for index, row in enumerate(source["frames"]):
        path = Path(row["manifest"])
        if row["index"] != index or sha256(path) != row["manifest_sha256"]:
            raise ValueError("sequence frame manifest changed or index has a gap")
        values, state, summary = load(path.parent)
        camera = state["camera"]
        et = source["initial_et"] + index * source["step_tdb_seconds"]
        if row["et"] != et or state["snapshot"]["et"] != et or state["snapshot"]["branch"] != source["branch"]:
            raise ValueError("sequence epoch or physical branch mismatch")
        if state["capture_configuration"] != source["capture_configuration"] or state["identity"]["session"] != source["session"]:
            raise ValueError("sequence source camera configuration or native session changed")
        if source["sampling"] == "encounter":
            packet = camera["inspector_packet"]
            identity = source["encounter_identity"]
            if camera["path"] != source["camera_path"] or any(packet[key] != identity[key] for key in identity):
                raise ValueError("sequence inspector or selected camera identity changed")
            steps.append(packet["step_id"])
            if len(steps) > 1 and steps[-1] <= steps[-2]:
                raise ValueError("sequence physical inspector steps did not advance")
        writers.add(row["writer_identity"])
        products.add(row["render_product"])
        summaries.append(summary)
        if previous is not None:
            old_values, old_state = previous
            delta = values["rgb"]["data"][..., :3].astype(float) - old_values["rgb"]["data"][..., :3].astype(float)
            movement = float(np.linalg.norm(np.asarray(camera["eye_eclipj2000_m"]) - old_state["camera"]["eye_eclipj2000_m"]))
            if source["sampling"] == "encounter" and movement == 0:
                raise ValueError("moving encounter captured a stationary camera state")
            comparisons.append(
                {
                    "left_index": index - 1,
                    "right_index": index,
                    "camera_translation_m": movement,
                    "rgb_rmse_dn": float(np.sqrt(np.mean(delta * delta))),
                    "different_rgb_pixels": int(np.any(delta != 0, axis=-1).sum()),
                }
            )
        previous = (values, state)
        print(f"Scientific sequence validated frame={index + 1}/{len(source['frames'])} epoch={et} target={summary['focus']}", flush=True)
    if len(writers) != 1 or len(products) != 1:
        raise ValueError("sequence replaced its persistent writer or render product")
    return {
        "status": "passed",
        "scope": "retained native buffers, source geometry bounds, projection, accepted composite epochs, forward steps, fixed calibration and persistent capture identity",
        "captures": summaries,
        "comparisons": comparisons,
        "writer_identity": next(iter(writers)),
        "render_product": next(iter(products)),
        "qualification": "geometry envelope and synchronization acceptance only; sensor radiometry, noise, mesh coverage, moving shutter and sustained throughput remain separate",
    }


def single_capture(directory):
    directory = directory.resolve()
    out = directory / "analysis" / uuid.uuid4().hex
    out.mkdir(parents=True)
    record = {
        "source": str(directory),
        "validator_sha256": sha256(__file__),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "status": "running",
        "scope": "retained source geometry bounds, full-resolution buffers, labels, camera projection and accepted physical epoch",
        "qualification": "one acquisition; no annotation-isolation comparison, exact mesh coverage, detector radiometry, noise or shutter-integration claim",
    }
    atomic_json(out / "result.json", record)
    print(f"Scientific capture validation started source={directory} output={out}", flush=True)
    try:
        _, state, summary = load(directory)
        record.update(
            status="passed",
            summary=summary,
            calibration=state["camera"],
            camera_safety=state["camera"].get("inspector_packet", {}).get("safety"),
            state_sha256=sha256(directory / "state.json"),
        )
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_json(out / "result.json", record)
        raise
    atomic_json(out / "result.json", record)
    print(f"Scientific capture validation passed path={out}/result.json", flush=True)
    return out / "result.json"


def main(path):
    source = json.loads(path.read_text())
    out = path.parent / "analysis" / uuid.uuid4().hex
    out.mkdir(parents=True)
    try:
        if source.get("schema") == "observatory-scientific-sequence-v1":
            result = sequence(source)
            result.update(source=str(path), source_sha256=sha256(path), validator_sha256=sha256(__file__))
            atomic_json(out / "result.json", result)
            print(f"Scientific sequence validation passed path={out}/result.json", flush=True)
            return
        captures = [load(Path(row["capture"]["directory"])) for row in source["cases"]]
        comparisons = []
        for index in range(1, len(captures)):
            left, a, _ = captures[index - 1]
            right, b, _ = captures[index]
            np.testing.assert_array_equal(a["snapshot"]["states"], b["snapshot"]["states"])
            np.testing.assert_array_equal(a["camera"]["matrix_stage_units"], b["camera"]["matrix_stage_units"])
            exact = {}
            for name in ("distance_to_camera", "semantic_segmentation", "instance_segmentation"):
                np.testing.assert_array_equal(left[name]["data"], right[name]["data"])
                exact[name] = True
            delta = right["rgb"]["data"][..., :3].astype(float) - left["rgb"]["data"][..., :3].astype(float)
            comparisons.append(
                {
                    "left_paths": source["cases"][index - 1]["paths_visible"],
                    "right_paths": source["cases"][index]["paths_visible"],
                    "exact_buffers": exact,
                    "rgb_rmse_dn": float(np.sqrt(np.mean(delta * delta))),
                    "rgb_mean_signed_dn": float(np.mean(delta)),
                    "rgb_max_absolute_dn": float(abs(delta).max()),
                }
            )
        result = {
            "status": "passed",
            "scope": "hashes, full-resolution buffers, calibration, physical-state synchronization, depth units and exact depth/label isolation from annotations",
            "rgb_scope": "retained stochastic differences include a same-visibility control; RGB is not asserted bitwise identical",
            "source": str(path),
            "source_sha256": sha256(path),
            "captures": [item[2] for item in captures],
            "comparisons": comparisons,
        }
        atomic_json(out / "result.json", result)
        print(f"Scientific capture validation passed path={out}/result.json", flush=True)
    except Exception as exc:
        atomic_json(out / "result.json", {"status": "failed", "error": str(exc), "source": str(path)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_report", type=Path, nargs="?")
    parser.add_argument("--capture-directory", type=Path)
    args = parser.parse_args()
    if bool(args.capture_report) == bool(args.capture_directory):
        parser.error("provide one capture report or --capture-directory")
    single_capture(args.capture_directory) if args.capture_directory else main(args.capture_report)
