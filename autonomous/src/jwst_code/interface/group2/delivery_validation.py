"""Validate a portable Group 2 delivery (Option A, Option B or prediction inputs) with the standard library only.

Group 2 receives the folder `interface.group2.component_gt` exports: a manifest with the SHA-256 of every file, a
sequence index, splits, the per-frame metadata and images, and for Option A the camera-pose labels and calibration,
for Option B the same-frame semantic and component ground truth. This module checks that what arrived is complete
and self-consistent and that it follows the documented contracts, the way `u2_native_validation.py` does for the U2
handoff package: inventory against hashes, table columns, rows against files, finite unit-quaternion labels, rigid
calibration transforms in the stated row-vector form, the component taxonomy, no answers in a test-role delivery
and no workstation paths anywhere. It never renders, never loads a model and reads no file outside the delivery.

    python tools/delivery_validation.py /path/to/delivery        # the copy every export ships
    python -m interface.group2.delivery_validation /path/to/delivery

Exit code 0 when nothing failed. The constants below mirror the exporter's; `tests/interface/group2/
test_delivery_validation.py` keeps them equal.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

EXPORT_SCHEMAS = {"group3-optionA-export-v1": "optionA", "group3-factory-gt-export-v1": "optionB",
                  "group3-prediction-input-export-v1": None}
CALIBRATION_SCHEMA = "group3-capture-calibration-v1"
IDENTITY_FIELDS = ("capture_id", "source_capture_id", "source_flight_id", "capture_run_id", "frame_id", "episode_id",
                   "control_step", "sim_time_s", "capture_kind")
SEQUENCE_COLUMNS = ("sequence_index", "frame_key", *IDENTITY_FIELDS, "split", "metadata")
IDENTITY_COLUMNS = ("capture_id", "source_flight_id", "capture_run_id", "frame_id", "episode_id", "control_step",
                    "sim_time_s", "capture_kind")
FRAME_COLUMNS = ("image_id", *IDENTITY_COLUMNS, "renderer", "image_path")
LABEL_COLUMNS = ("capture_id", "cam_x_m", "cam_y_m", "cam_z_m", "cam_qx", "cam_qy", "cam_qz", "cam_qw",
                 "cam_vx_mps", "cam_vy_mps", "cam_vz_mps", "cam_wx_radps", "cam_wy_radps", "cam_wz_radps")
GT_COLUMNS = ("semantic_gt", "semantic_labels", "component_gt", "component_labels")
PAIR_COLUMNS = (*IDENTITY_COLUMNS, "realtime_rgb", "pathtraced_rgb", *GT_COLUMNS, "gt_status")
SEGMENT_REGIONS = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
FAMILY_IDS = {"background": 0, **{name: i + 1 for i, name in enumerate(SEGMENT_REGIONS)}, "inspector": 9}
IGNORE_ID = 255
HOST_PATH_ROOTS = ("/data/", "/home/", "/tmp/", "/mnt/", "/srv/", "/scratch/", "/var/", "/opt/")
ANSWER_KEYS = {"true_state", "cam_x_m", "cam_qx", "camera_world_transform_gt", "body_world_pose_xyzw_gt",
               "semantic_gt", "component_gt", "labels", "u2_packages"}
TEXT_SUFFIXES = {".json", ".csv"}
QUATERNION_TOLERANCE = 1e-6
ROTATION_TOLERANCE = 1e-6


@dataclass
class Report:
    """PASS / FAIL / SKIP lines in the order checked, then the counts; the same shape as the U2 validator's report."""

    lines: list = field(default_factory=list)

    def ok(self, name, detail=""):
        self.lines.append(("PASS", name, detail))

    def fail(self, name, detail=""):
        self.lines.append(("FAIL", name, detail))

    def skip(self, name, detail=""):
        self.lines.append(("SKIP", name, detail))

    def check(self, condition, name, detail=""):
        (self.ok if condition else self.fail)(name, detail)
        return bool(condition)

    @property
    def failed(self):
        return [line for line in self.lines if line[0] == "FAIL"]

    def text(self):
        counts = {status: sum(1 for line in self.lines if line[0] == status) for status in ("PASS", "FAIL", "SKIP")}
        body = "\n".join(f"{status:4s} {name:48s} {detail}".rstrip() for status, name, detail in self.lines)
        return f"{body}\nPASS={counts['PASS']} FAIL={counts['FAIL']} SKIP={counts['SKIP']}"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return tuple(reader.fieldnames or ()), list(reader)


def _finite(values):
    try:
        numbers = [float(value) for value in values]
    except (TypeError, ValueError):
        return None
    return numbers if all(math.isfinite(number) for number in numbers) else None


def _inside(root, relative):
    """A delivery path is relative and stays inside the delivery."""
    try:
        candidate = (root / relative).resolve()
        return candidate if not Path(relative).is_absolute() and root.resolve() in candidate.parents else None
    except (OSError, ValueError):
        return None


def _host_paths(value):
    if isinstance(value, dict):
        return any(_host_paths(item) for item in value.values())
    if isinstance(value, list):
        return any(_host_paths(item) for item in value)
    return isinstance(value, str) and value.startswith(HOST_PATH_ROOTS)


def _rigid_row_form(matrix):
    """A 4x4 USD row-vector rigid transform: last column (0,0,0,1), orthonormal rotation block with determinant +1."""
    if not (isinstance(matrix, list) and len(matrix) == 4 and all(isinstance(row, list) and len(row) == 4 for row in matrix)):
        return False
    rows = [_finite(row) for row in matrix]
    if any(row is None for row in rows):
        return False
    if any(abs(rows[i][3] - (1.0 if i == 3 else 0.0)) > ROTATION_TOLERANCE for i in range(4)):
        return False
    r = [row[:3] for row in rows[:3]]
    for i in range(3):
        for j in range(3):
            dot = sum(r[i][k] * r[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-5:
                return False
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    return abs(det - 1.0) < 1e-5


def validate_delivery(root) -> Report:
    """Check one exported delivery folder; every finding is a line, nothing stops at the first problem."""
    root = Path(root)
    report = Report()
    manifest_path = root / "manifest.json"
    if not report.check(manifest_path.is_file(), "delivery.manifest", "manifest.json present"):
        return report
    try:
        manifest = _read_json(manifest_path)
    except (OSError, ValueError) as error:
        report.fail("delivery.manifest", f"unreadable: {error}")
        return report
    schema = manifest.get("schema")
    if not report.check(schema in EXPORT_SCHEMAS, "delivery.schema", str(schema)):
        return report
    option, role = manifest.get("option"), manifest.get("dataset_role")
    test_role = role == "test"
    report.check(option in {"optionA", "optionB"} and role in {"development", "train", "validation", "test"},
                 "delivery.option_role", f"{option} / {role}")
    report.check((EXPORT_SCHEMAS[schema] is None) == test_role and (EXPORT_SCHEMAS[schema] in (None, option)),
                 "delivery.schema_matches_role", "test role uses the prediction-input schema, labelled roles their option's")
    report.check(bool(manifest.get("prediction_inputs_only")) == test_role and bool(manifest.get("contains_labels")) != test_role,
                 "delivery.label_flags", "contains_labels / prediction_inputs_only agree with the role")

    # Inventory: every listed file exists with its hash; every file on disk is listed (the manifest excepted).
    inventory = manifest.get("file_sha256")
    if report.check(isinstance(inventory, dict) and inventory, "inventory.listed", f"{len(inventory or {})} files"):
        missing, mismatched, unlisted = [], [], []
        for relative, digest in inventory.items():
            path = _inside(root, relative)
            if path is None or not path.is_file():
                missing.append(relative)
            elif _sha256(path) != digest:
                mismatched.append(relative)
        listed = set(inventory)
        for path in root.rglob("*"):
            if path.is_file() and path != manifest_path and path.relative_to(root).as_posix() not in listed:
                unlisted.append(path.relative_to(root).as_posix())
        report.check(not missing, "inventory.files_present", ", ".join(missing[:5]))
        report.check(not mismatched, "inventory.sha256", ", ".join(mismatched[:5]))
        report.check(not unlisted, "inventory.no_unlisted_files", ", ".join(unlisted[:5]))

    # Sequence index and splits.
    frames = manifest.get("frames") or []
    keys = [entry.get("frame_key") for entry in frames]
    report.check(bool(frames) and len(set(keys)) == len(keys), "frames.unique_keys", f"{len(frames)} frames")
    sequence_path = root / str(manifest.get("sequence_index") or "sequence_index.csv")
    if report.check(sequence_path.is_file(), "sequence.present", sequence_path.name):
        columns, rows = _read_csv(sequence_path)
        report.check(columns == SEQUENCE_COLUMNS, "sequence.columns", ", ".join(columns))
        order = [(row.get("source_flight_id") or "", row.get("capture_run_id") or "", int(row["episode_id"] or 0),
                  int(row["control_step"] or 0), int(row["frame_id"] or 0)) for row in rows] if rows else []
        report.check([int(row["sequence_index"]) for row in rows] == list(range(len(rows))) and order == sorted(order),
                     "sequence.monotone", "sequence_index 0..n-1 in flight, episode, step, frame order")
        report.check({row["frame_key"] for row in rows} == set(keys), "sequence.matches_frames")
        report.check(all(_inside(root, row["metadata"]) and _inside(root, row["metadata"]).is_file() for row in rows),
                     "sequence.metadata_files")
    splits_path = root / "splits.json"
    if report.check(splits_path.is_file(), "splits.present"):
        splits = _read_json(splits_path)
        report.check(set(splits) == set(keys) and set(splits.values()) <= {"train", "val", "test"}, "splits.cover_frames")

    # Per-frame metadata: files referenced exist, no answers in a test role, no host paths anywhere.
    answers, host_paths, broken = [], [], []
    for entry in frames:
        metadata = _inside(root, entry.get("metadata", ""))
        if metadata is None or not metadata.is_file():
            broken.append(entry.get("frame_key")); continue
        record = _read_json(metadata)
        if _host_paths(record):
            host_paths.append(entry.get("frame_key"))
        if test_role and (set(record) & ANSWER_KEYS):
            answers.append(entry.get("frame_key"))
        for filename in (entry.get("files") or {}).values():
            path = _inside(root, filename)
            if path is None or not path.is_file() or not path.stat().st_size:
                broken.append(f"{entry.get('frame_key')}:{filename}")
    report.check(not broken, "frames.files_present", ", ".join(map(str, broken[:5])))
    if test_role:
        report.check(not answers, "test_role.no_answers_in_metadata", ", ".join(map(str, answers[:5])))
        report.check(not (root / "labels.csv").exists() and not (root / "u2").exists(), "test_role.no_label_tables")
    else:
        report.skip("test_role.no_answers_in_metadata", "labelled delivery")

    # Option A labels and calibration.
    if option == "optionA" and not test_role:
        labels_path = root / "labels.csv"
        if report.check(labels_path.is_file(), "optionA.labels_present"):
            columns, rows = _read_csv(labels_path)
            report.check(columns == LABEL_COLUMNS, "optionA.label_columns", ", ".join(columns))
            bad_norm, bad_values, bad_sign = [], [], []
            for row in rows:
                numbers = _finite(row[column] for column in LABEL_COLUMNS[1:]) if columns == LABEL_COLUMNS else None
                if numbers is None:
                    bad_values.append(row.get("capture_id")); continue
                quaternion = numbers[3:7]
                norm = math.sqrt(sum(component * component for component in quaternion))
                if abs(norm - 1.0) > QUATERNION_TOLERANCE:
                    bad_norm.append(row.get("capture_id"))
                if quaternion[3] < 0:
                    bad_sign.append(row.get("capture_id"))
            report.check(not bad_values, "optionA.labels_finite", ", ".join(map(str, bad_values[:5])))
            report.check(not bad_norm, "optionA.unit_quaternions", ", ".join(map(str, bad_norm[:5])))
            report.check(not bad_sign, "optionA.quaternion_sign", "w >= 0 (the exporter's canonical sign)")
            report.check({row["capture_id"] for row in rows} == {e.get("frame_key") for e in frames},
                         "optionA.labels_cover_frames", f"{len(rows)} rows")
        frames_table = root / "frames.csv"
        if report.check(frames_table.is_file(), "optionA.frames_present"):
            columns, rows = _read_csv(frames_table)
            report.check(columns == FRAME_COLUMNS, "optionA.frame_columns", ", ".join(columns))
            report.check(all(_inside(root, row["image_path"]) and _inside(root, row["image_path"]).is_file() for row in rows)
                         and {row["renderer"] for row in rows} <= {"realtime", "pathtraced"}, "optionA.frame_images")
        calibration_path = root / str(manifest.get("calibration") or "calibration.json")
        if calibration_path.is_file():
            calibration = _read_json(calibration_path)
            report.check(calibration.get("schema") == CALIBRATION_SCHEMA, "optionA.calibration_schema", str(calibration.get("schema")))
            contract = calibration.get("pose_contract") or {}
            report.check(contract.get("transform_convention") == "USD row vectors; translation in row 3"
                         and "target-to-camera" in str(contract.get("quaternion")), "optionA.pose_contract_stated")
            entries = calibration.get("calibrations") or {}
            good = []
            for name, item in entries.items():
                intrinsics = item.get("intrinsics_pixels")
                ok_intrinsics = (isinstance(intrinsics, list) and len(intrinsics) == 3 and _finite(sum(intrinsics, [])) is not None
                                 and intrinsics[0][0] > 0 and intrinsics[1][1] > 0
                                 and all(abs(intrinsics[2][k] - (1.0 if k == 2 else 0.0)) < 1e-9 for k in range(3)))
                good.append(ok_intrinsics and _rigid_row_form(item.get("camera_in_body_transform")))
            report.check(bool(entries) and all(good), "optionA.calibrations_rigid", f"{sum(good)} of {len(entries)} valid")
        else:
            report.skip("optionA.calibration", "no calibration.json in this delivery")

    # Option B ground truth.
    if option == "optionB" and not test_role:
        pairs_path = root / "pairs.csv"
        if report.check(pairs_path.is_file(), "optionB.pairs_present"):
            columns, rows = _read_csv(pairs_path)
            report.check(columns == PAIR_COLUMNS, "optionB.pair_columns", ", ".join(columns))
            present = all(_inside(root, row[column]) and _inside(root, row[column]).is_file()
                          for row in rows for column in ("realtime_rgb", "pathtraced_rgb", *GT_COLUMNS) if row.get(column))
            report.check(present, "optionB.pair_files")
            report.check({row["capture_id"] for row in rows} == {e.get("frame_key") for e in frames}, "optionB.pairs_cover_frames")
            taxonomy_ok = True
            for row in rows:
                table_path = _inside(root, row.get("component_labels") or "")
                if table_path is None or not table_path.is_file():
                    taxonomy_ok = False; continue
                table = _read_json(table_path)
                taxonomy_ok &= table.get("class_ids") == FAMILY_IDS and table.get("ignore_id") == IGNORE_ID
            report.check(taxonomy_ok, "optionB.component_taxonomy", "class_ids and ignore_id as documented")
        report.check(manifest.get("class_ids") == FAMILY_IDS and manifest.get("ignore_id") == IGNORE_ID,
                     "optionB.manifest_taxonomy")

    # Text files name no workstation paths.
    offenders = [path.relative_to(root).as_posix() for path in sorted(root.rglob("*"))
                 if path.is_file() and path.suffix in TEXT_SUFFIXES and any(
                     token in path.read_text(encoding="utf-8", errors="replace") for token in HOST_PATH_ROOTS)]
    report.check(not offenders and not host_paths, "portability.no_host_paths", ", ".join(offenders[:5]))

    # Copied U2 packages carry their own validator.
    u2_root = root / "u2"
    if u2_root.is_dir():
        for package in sorted(p for p in u2_root.iterdir() if p.is_dir()):
            tool = package / "tools" / "u2_native_validation.py"
            report.check((package / "manifest.json").is_file() and tool.is_file(), f"u2.{package.name[:12]}.package",
                         "manifest and validator present; run `python tools/u2_native_validation.py .` inside it")
    else:
        report.skip("u2.packages", "no U2 packages in this delivery")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("delivery", type=Path)
    args = parser.parse_args(argv)
    report = validate_delivery(args.delivery)
    print(report.text())
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
