"""Build portable, role-specific Group 2 deliveries from existing immutable captures.

This exporter never renders missing images, invents labels or loads a perception model.
Option B keeps the Factory filenames consumed by Group 2; Option A reuses the shared
capture tables and camera-label conversion. Held-out test exports expose inputs only.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from interface.group2.component_gt import FAMILY_IDS, GT_FIELDS, TAXONOMY_VERSION


DATASET_ROLES = ("development", "train", "validation", "test")
RGB_FILES = {"realtime_rgb": "rgb_rt.png", "pathtraced_rgb": "rgb_pt.png"}
IDENTITY_FIELDS = ("capture_id", "source_capture_id", "source_flight_id", "capture_run_id", "frame_id", "episode_id",
                   "control_step", "sim_time_s", "capture_kind")
STATIC_CALIBRATION = ("resolution", "intrinsics_pixels", "camera_in_body_transform", "camera_calibration")
TEST_METADATA_FIELDS = (*IDENTITY_FIELDS, *STATIC_CALIBRATION, "dt_s", "captured_at")
SEQUENCE_COLUMNS = ("sequence_index", "frame_key", *IDENTITY_FIELDS, "split", "metadata")
TRANSIENT = {"live", "staging", "tmp", "mode_0", "incoming", "pending", "episode_pending", "archive_pending"}
# Filesystem roots a delivery must never name: the receiver gets basenames, identities travel as sha256 fields.
HOST_PATH_ROOTS = ("/data/", "/home/", "/tmp/", "/mnt/", "/srv/", "/scratch/", "/var/", "/opt/")
# A host path inside a longer string (a command line, a message): the token runs to whitespace or a quote/separator.
EMBEDDED_HOST_PATH = re.compile(r"(?<![\w/.-])/(?:data|home|tmp|mnt|srv|scratch|var|opt)/[^\s\"'=,;:]+")


def portable_paths(value):
    """Replace absolute host paths anywhere in a record by their basenames; USD prim paths (/World/...) are kept.

    Capture records carry the scene contract and the Group 2 schema reference as workstation paths; the hashes
    beside them (factory_sha256, group2_schema_sha256, source_sha256, registry_sha256, manifest_sha256) are the
    identities a consumer needs, and the shared tree refuses any file naming a private directory. A path embedded
    in a longer string (the launcher's ``kit_args`` command line, 2026-10-19) and a dictionary key are reduced the
    same way, because the receiving validator reads whole files, not fields.
    """
    if isinstance(value, dict):
        return {portable_paths(key) if isinstance(key, str) else key: portable_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_paths(item) for item in value]
    if isinstance(value, str):
        if value.startswith(HOST_PATH_ROOTS):
            return Path(value).name
        return EMBEDDED_HOST_PATH.sub(lambda match: Path(match.group(0)).name, value)
    return value


def export_delivery(capture_dirs, destination, *, option="optionB", dataset_role="development", u2_packages=()):
    """Export selected saved captures atomically; test-role packages contain no answers or U2 records."""
    if option not in {"optionA", "optionB"} or dataset_role not in DATASET_ROLES:
        raise ValueError("Choose optionA/optionB and development/train/validation/test")
    if u2_packages and (option != "optionA" or dataset_role == "test"):
        raise ValueError("U2 truth records belong only in non-test Option A deliveries")
    destination = Path(destination).expanduser().absolute()
    if destination.exists():
        raise FileExistsError(destination)
    captures = _collect_captures(capture_dirs, require_gt=option == "optionB" and dataset_role != "test")
    if not captures:
        raise ValueError("No retained captures to export")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".group2_export_", dir=destination.parent) as temporary:
        pending = Path(temporary)
        frames, sequence, splits = [], [], {}
        for index, capture in enumerate(captures):
            entry, record = _export_capture(capture, pending, option=option, dataset_role=dataset_role)
            frame_key, split = entry["frame_key"], entry["split"]
            frames.append(entry)
            splits[frame_key] = split
            sequence.append({"sequence_index": index, "frame_key": frame_key,
                             **{key: record.get(key) for key in IDENTITY_FIELDS}, "split": split,
                             "metadata": entry["metadata"]})
        _write_csv(pending / "sequence_index.csv", SEQUENCE_COLUMNS, sequence)
        _write_json(pending / "splits.json", splits)
        native = _copy_u2_packages(u2_packages, pending, captures, frames) if u2_packages else []
        capture_manifest = pending / "manifest.json"
        if capture_manifest.exists():
            capture_manifest.rename(pending / "capture_manifest.json")
        manifest = {
            "schema": ("group3-factory-gt-export-v1" if option == "optionB" and dataset_role != "test"
                       else "group3-prediction-input-export-v1" if dataset_role == "test"
                       else "group3-optionA-export-v1"),
            "option": option, "dataset_role": dataset_role, "development_only": True,
            "scope": "Portable development delivery; no Group 2 acceptance or perception-driven flight qualification",
            "contains_labels": dataset_role != "test", "prediction_inputs_only": dataset_role == "test",
            "split_unit": "initial_state_seed", "sequence_index": "sequence_index.csv",
            "split_semantics": ("Internal labelled development train/val/test split; not an independent answer-free test"
                                if dataset_role == "development" else "Explicit delivery role shared by all selected pairs"),
            "temporal_order": "source_flight_id, capture_run_id, episode_id, control_step, frame_id, capture_id",
            "capture_identity": "capture_id is the stable frame_key for this delivery; source_capture_id preserves "
                                "the raw ID, which need only be unique inside its capture stream",
            "frames": frames, "u2_packages": native,
        }
        if (pending / "capture_manifest.json").is_file():
            manifest["capture_manifest"] = "capture_manifest.json"
            manifest["calibration"] = "calibration.json"
        if option == "optionB" and dataset_role != "test":
            manifest.update(taxonomy_version=TAXONOMY_VERSION, class_ids=FAMILY_IDS, ignore_id=255,
                            ignore_policy="Use component_ids=255 to exclude unlabelled pixels from loss and scoring; "
                                          "legacy color readers may map them to background",
                            pixel_coverage_is_not_surface_coverage=True)
        if dataset_role == "test":
            manifest["reader_scope"] = "Prediction inputs only; not the labelled Factory training reader contract"
        # Every delivery carries its own standard-library validator, as the U2 package does.
        tools = pending / "tools"
        tools.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("delivery_validation.py"), tools / "delivery_validation.py")
        manifest["validator"] = "tools/delivery_validation.py"
        manifest["file_sha256"] = {path.relative_to(pending).as_posix(): _sha256(path)
                                   for path in sorted(pending.rglob("*"))
                                   if path.is_file() and path != pending / "manifest.json"}
        _write_json(pending / "manifest.json", manifest)
        pending.rename(destination)
    return destination / "manifest.json"


def _collect_captures(capture_dirs, *, require_gt):
    """Discover finalized automatic episodes or complete manual photos without reading rolling caches."""
    from interface.group2.capture_delivery import ensure_capture_identity

    result, identities, discovered = [], set(), set()
    for supplied in capture_dirs:
        root = Path(supplied).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("A capture source must be a directory")
        if (root / "episode.json").is_file():
            sources = list(root.glob("step_*/frame.json"))
        elif (root / "metadata.json").is_file():
            sources = [root / "metadata.json"]
        else:
            sources = [*root.rglob("frame.json"), *root.rglob("metadata.json")]
        for source in sorted(sources):
            if any(part.startswith(".") or part in TRANSIENT for part in source.relative_to(root).parts[:-1]):
                continue
            _contained(root, source)
            if source in discovered:
                raise ValueError("Duplicate retained frame in export")
            discovered.add(source)
            record = _read_json(source)
            kind = "manual" if source.name == "metadata.json" else "auto"
            if kind == "auto":
                episode_path = source.parent.parent / "episode.json"
                _contained(root, episode_path)
                episode = _read_json(episode_path)
                if episode.get("status") not in {"completed", "interrupted"}:
                    raise ValueError("Stop the episode writer before exporting retained frames")
                for key in ("episode_id", "seed", "run_id", "episode_key"):
                    if record.get(key) != episode.get(key) or key not in episode:
                        raise ValueError(f"Frame/episode identity mismatch: {source}")
            if record.get("freeze_check") != "passed":
                raise ValueError(f"Frame has no verified frozen RT/PT pair: {source}")
            if not record.get("capture_run_id"):
                record["capture_run_id"] = record.get("run_id")
            record = ensure_capture_identity(record)
            record["capture_kind"] = kind
            # Old captures identify their capture stream, not necessarily the managed flight.
            record.setdefault("source_flight_id", None)
            identity = tuple(record.get(key) for key in ("source_flight_id", "capture_run_id", "capture_id"))
            if not all(value is None or isinstance(value, (str, int)) for value in identity):
                raise ValueError("Capture identity must contain scalar IDs")
            if identity in identities:
                raise ValueError("Duplicate retained frame in export")
            identities.add(identity)
            fields = dict(RGB_FILES)
            if require_gt:
                if (record.get("schema_version") != "group3-live-capture-v3"
                        or record.get("semantic_gt_verified") is not True):
                    raise ValueError(f"Frame has no verified same-camera semantic GT: {source}")
                if not GT_FIELDS.keys() <= record.keys():
                    raise ValueError(f"Missing GT file references: {source}")
                fields.update(GT_FIELDS)
            files = {key: _contained(root, source.parent / name) for key, name in fields.items()}
            _validate_capture_files(record, files, require_gt=require_gt)
            key = "f" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
            result.append({"key": key, "record": record, "files": files, "metadata": source, "kind": kind})
    return sorted(result, key=lambda item: tuple(str(item["record"].get(key) or "") for key in
                  ("source_flight_id", "capture_run_id")) +
                  (int(item["record"]["episode_id"]), int(item["record"]["control_step"]), int(item["record"]["frame_id"]),
                   str(item["record"]["capture_id"])))


def _validate_capture_files(record, files, *, require_gt):
    """Require complete equal-size images; labels remain measured artifacts, never inferred from context."""
    from PIL import Image

    sizes = []
    for path in files.values():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete GT capture or RGB pair: {path}")
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                sizes.append(image.size)
    if len(set(sizes)) != 1 or record.get("resolution") and list(sizes[0]) != record["resolution"]:
        raise ValueError("RGB and semantic GT dimensions disagree")
    if require_gt:
        table = _read_json(files["component_labels"])
        if table.get("frame_id") != record.get("frame_id") or table.get("class_ids") != FAMILY_IDS:
            raise ValueError("Component label table identity or taxonomy mismatch")
        if table.get("ignore_id") != 255:
            raise ValueError("Component labels must explicitly preserve ignore_id=255")


def _export_capture(capture, output, *, option, dataset_role):
    """Copy one pair and publish portable metadata/tables, sharing the same frame identity for both options."""
    from interface.group2.capture_delivery import append_delivery_tables

    key, source = capture["key"], capture["record"]
    group = f"seed:{source['seed']}"
    fraction = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 2**32
    split = ("train" if fraction < .7 else "val" if fraction < .85 else "test") if dataset_role == "development" else {
        "train": "train", "validation": "val", "test": "test"}[dataset_role]
    if option == "optionB":
        names = {"realtime_rgb": f"rgb_rt_{key}.png", "pathtraced_rgb": f"rgb_pt_{key}.png",
                 "semantic_gt": f"semantic_segmentation_{key}.png", "semantic_labels": f"segmentation_classes_{key}.json",
                 "component_gt": f"component_ids_{key}.png", "component_labels": f"component_labels_{key}.json"}
        metadata = f"frame_{key}.json"
    else:
        names = {field: f"captures/{key}/{filename}" for field, filename in RGB_FILES.items()}
        metadata = f"captures/{key}/" + ("metadata.json" if capture["kind"] == "manual" else "frame.json")
    names = {field: filename for field, filename in names.items() if field in capture["files"]}
    for field, filename in names.items():
        target = output / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(capture["files"][field], target)
    if dataset_role == "test":
        record = _prediction_input_metadata(source)
        record.update(schema_version="group3-prediction-input-frame-v1", **names)
        group = "g" + hashlib.sha256(group.encode()).hexdigest()[:24]
    else:
        record = deepcopy(source)
        record.pop("image_storage", None)
        record.pop("flight_context", None)
        record.pop("metadata_path", None)
        record.pop("option_a_archive_record", None)
        record.pop("option_b_archive_record", None)
        record.pop("option_b_metadata", None)
        for field in GT_FIELDS:
            record.pop(field, None)
        record = portable_paths(record)
        record.update(names)
        for renderer, field in (("realtime", "realtime_rgb"), ("pathtraced", "pathtraced_rgb")):
            record[renderer] = {**record.get(renderer, {}), "rgb": names[field]}
        record["path_base"] = "delivery_root"
    record.update(frame_key=key, capture_id=key, source_capture_id=source["capture_id"], metadata_path=metadata)
    _write_json(output / metadata, record)
    if dataset_role == "test":
        _append_test_inputs(output, record, option)
    else:
        table_record = {**record, **{field: str(output / name) for field, name in names.items()},
                        "metadata_path": str(output / metadata)}
        append_delivery_tables(output, table_record, option="A" if option == "optionA" else "B",
                               capture_kind=capture["kind"])
    hashes = {filename: _sha256(output / filename) for filename in (*names.values(), metadata)}
    return {"frame_key": key, "split": split, "split_group": group, "metadata": metadata,
            "files": names, "sha256": hashes, "source_metadata_sha256": _sha256(capture["metadata"])}, record


def _append_test_inputs(output, record, option):
    """Write only image identities and paths; truth tables are forbidden for prediction-only test packages."""
    rows = []
    if option == "optionA":
        columns = (*IDENTITY_FIELDS, "renderer", "image_path", "metadata")
        for renderer, field in (("realtime", "realtime_rgb"), ("pathtraced", "pathtraced_rgb")):
            rows.append({**{key: record.get(key) for key in IDENTITY_FIELDS}, "renderer": renderer,
                         "image_path": record[field], "metadata": record["metadata_path"]})
        path = output / "frames.csv"
    else:
        columns = (*IDENTITY_FIELDS, "realtime_rgb", "pathtraced_rgb", "metadata")
        rows.append({**{key: record.get(key) for key in (*IDENTITY_FIELDS, *RGB_FILES)},
                     "metadata": record["metadata_path"]})
        path = output / "pairs.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def _prediction_input_metadata(source):
    """Whitelist scalar identity and numeric static optics; arbitrary nested metadata never becomes test input."""
    import numpy as np

    record = {field: deepcopy(source[field]) for field in TEST_METADATA_FIELDS if field in source}
    for field, shape in (("resolution", (2,)), ("intrinsics_pixels", (3, 3)), ("camera_in_body_transform", (4, 4))):
        if field not in record:
            continue
        values = np.asarray(record[field], dtype=float)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Test input {field} must contain finite static calibration values")
        if field == "resolution" and (not np.equal(values, np.floor(values)).all() or (values <= 0).any()):
            raise ValueError("Test input resolution must contain positive dimensions")
        record[field] = values.astype(int).tolist() if field == "resolution" else values.tolist()
    calibration = {}
    optics = source.get("camera_calibration", {})
    for field in ("projection", "usd_camera_convention"):
        if field in optics:
            if not isinstance(optics[field], str):
                raise ValueError(f"Test input camera_calibration.{field} must be text")
            calibration[field] = optics[field]
    for field, shape in (("focal_length", ()), ("horizontal_aperture", ()), ("vertical_aperture", ()),
                         ("clipping_range", (2,))):
        if field in optics:
            values = np.asarray(optics[field], dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Test input camera_calibration.{field} must contain finite numbers")
            calibration[field] = values.tolist()
    record["camera_calibration"] = calibration
    return record


def _copy_u2_packages(packages, output, captures, frames):
    """Copy validated native records and rebind photo references only to already-copied delivery images."""
    from interface.group2.u2_native_validation import validate_native_package

    result, run_ids = [], set()
    for supplied in packages:
        source = Path(supplied).expanduser().resolve(strict=True)
        report = validate_native_package(source)
        if report.failed:
            raise ValueError("U2 package is not finalized and valid: " + report.text())
        manifest = _read_json(source / "manifest.json")
        run_id = manifest["run_id"]
        if run_id in run_ids:
            raise ValueError("Duplicate U2 run identity")
        run_ids.add(run_id)
        matched = [(capture, frame) for capture, frame in zip(captures, frames)
                   if capture["record"].get("source_flight_id") == run_id]
        if not matched:
            raise ValueError("U2 run_id does not match an explicit source_flight_id in the selected captures")
        episodes = {item["episode_id"]: item for item in manifest["episodes"]}
        for capture, _ in matched:
            record = capture["record"]
            episode = episodes.get(record["episode_id"])
            if (episode is None or episode["seed"] != record["seed"]
                    or not 0 <= record["control_step"] <= episode["steps"]):
                raise ValueError("Selected capture does not match the U2 episode, seed or recorded step range")
        name = "u2/" + hashlib.sha256(run_id.encode()).hexdigest()[:24]
        target = output / name
        target.mkdir(parents=True)
        for relative, digest in manifest["file_sha256"].items():
            original = _contained(source, source / relative)
            if _sha256(original) != digest:
                raise ValueError("U2 source changed while exporting")
            copied = target / relative
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, copied)
        if manifest.get("photos_index"):
            old = _read_json(source / "photos_index.json")
            photos = []
            for capture, frame in matched:
                record = capture["record"]
                photos.append({**{key: record.get(key) for key in IDENTITY_FIELDS},
                    "capture_id": frame["frame_key"], "source_capture_id": record["capture_id"],
                    "kind": capture["kind"], "metadata_path": frame["metadata"], "exists": True,
                    "metadata_sha256": frame["sha256"][frame["metadata"]],
                    "images": [{"renderer": field, "path": filename, "exists": True,
                                "bytes": (output / filename).stat().st_size, "sha256": frame["sha256"][filename]}
                               for field, filename in frame["files"].items()]})
            _write_json(target / "photos_index.json", {
                "schema": "group3-external-photo-index-v1", "images_embedded": False,
                "requires_external_files": True, "capture_available": bool(photos),
                "path_base": "delivery_root", "delivery_root_relative_to_package": "../..",
                "roots": [{"kind": "portable_delivery", "path": ".", "exists": True}], "captures": photos,
                "source_index_sha256": _sha256(source / "photos_index.json"),
                "source_capture_count": len(old.get("captures", [])),
                "selection": "Only captures selected into this portable delivery are indexed",
            })
            manifest["file_sha256"]["photos_index.json"] = _sha256(target / "photos_index.json")
        manifest["portable_derivation"] = {"source_manifest_sha256": _sha256(source / "manifest.json"),
                                            "photo_paths_relative_to": "delivery_root", "labels_present": True}
        _write_json(target / "manifest.json", manifest)
        copied_report = validate_native_package(target)
        if copied_report.failed:
            raise ValueError("Portable U2 package validation failed: " + copied_report.text())
        result.append({"run_id": run_id, "path": name, "source_manifest_sha256": _sha256(source / "manifest.json")})
    return result


def _contained(root, path):
    """Reject links and path escapes for every source file; never follow a metadata-provided external path."""
    from interface.group2.group2_storage import validate_storage_path
    return validate_storage_path(root, path)


def _read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
