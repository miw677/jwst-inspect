"""The shipped delivery validator accepts what the exporter writes and names what a tampered delivery lost."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from interface.group2 import capture_delivery, component_gt, delivery_export, delivery_validation
from interface.group2.delivery_export import export_delivery
from interface.group2.delivery_validation import validate_delivery
from tests.interface.group2.test_delivery_export import capture_source


def test_validator_constants_mirror_the_exporter():
    assert delivery_validation.IDENTITY_FIELDS == delivery_export.IDENTITY_FIELDS
    assert delivery_validation.SEQUENCE_COLUMNS == delivery_export.SEQUENCE_COLUMNS
    assert delivery_validation.IDENTITY_COLUMNS == capture_delivery.IDENTITY_COLUMNS
    assert delivery_validation.FRAME_COLUMNS == capture_delivery.FRAME_COLUMNS
    assert delivery_validation.LABEL_COLUMNS == capture_delivery.LABEL_COLUMNS
    assert delivery_validation.PAIR_COLUMNS == capture_delivery.PAIR_COLUMNS
    assert delivery_validation.CALIBRATION_SCHEMA == capture_delivery.CALIBRATION_SCHEMA
    assert delivery_validation.FAMILY_IDS == component_gt.FAMILY_IDS and delivery_validation.IGNORE_ID == component_gt.IGNORE_ID
    assert delivery_validation.HOST_PATH_ROOTS == delivery_export.HOST_PATH_ROOTS


def _delivery(tmp_path, option, role, steps=(1, 2, 3)):
    capture_source(tmp_path / f"source_{option}_{role}", run=f"run-{option}-{role}", steps=steps)
    destination = tmp_path / f"delivery_{option}_{role}"
    export_delivery([tmp_path / f"source_{option}_{role}"], destination, option=option, dataset_role=role)
    return destination


@pytest.mark.parametrize("option, role", [("optionA", "train"), ("optionB", "train"), ("optionA", "development"),
                                          ("optionA", "test"), ("optionB", "test")])
def test_fresh_exports_pass_and_ship_the_validator(tmp_path, option, role):
    destination = _delivery(tmp_path, option, role)
    report = validate_delivery(destination)
    assert not report.failed, report.text()
    assert (destination / "tools" / "delivery_validation.py").is_file()
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["validator"] == "tools/delivery_validation.py" and "tools/delivery_validation.py" in manifest["file_sha256"]
    names = {name for status, name, _ in report.lines if status == "PASS"}
    assert {"inventory.sha256", "sequence.monotone", "portability.no_host_paths"} <= names
    if option == "optionA" and role != "test":
        assert {"optionA.unit_quaternions", "optionA.calibrations_rigid"} <= names
    if option == "optionB" and role != "test":
        assert {"optionB.component_taxonomy", "optionB.pair_files"} <= names
    if role == "test":
        assert "test_role.no_answers_in_metadata" in names


def test_shipped_copy_runs_standalone_with_the_u2_validator_style(tmp_path):
    destination = _delivery(tmp_path, "optionA", "train")
    result = subprocess.run([sys.executable, "-B", str(destination / "tools" / "delivery_validation.py"), str(destination)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().splitlines()[-1].startswith("PASS=") and " FAIL=0 " in result.stdout.splitlines()[-1]


def test_tampering_is_named(tmp_path):
    destination = _delivery(tmp_path, "optionA", "train")
    # 1. a changed image: inventory hash
    image = next(destination.glob("captures/*/rgb_rt.png"))
    image.write_bytes(image.read_bytes() + b"x")
    report = validate_delivery(destination)
    assert any(name == "inventory.sha256" for status, name, _ in report.failed), report.text()
    # 2. a label row with a non-unit quaternion and a host path in a frame record
    labels = destination / "labels.csv"
    with labels.open(newline="") as handle:
        rows = list(csv.DictReader(handle)); columns = rows and list(rows[0])
    rows[0]["cam_qw"] = "0.5"
    with labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    frame = next(destination.glob("captures/*/frame.json"))
    record = json.loads(frame.read_text()); record["leak"] = "/data/scratch/someone/run"; frame.write_text(json.dumps(record))
    failed = {name for status, name, _ in validate_delivery(destination).failed}
    assert {"optionA.unit_quaternions", "portability.no_host_paths"} <= failed, failed
    # 3. a missing listed file and an unlisted extra file
    (destination / "splits.json").unlink(); (destination / "extra.txt").write_text("stray")
    failed = {name for status, name, _ in validate_delivery(destination).failed}
    assert {"inventory.files_present", "inventory.no_unlisted_files", "splits.present"} <= failed, failed


def test_test_role_with_answers_is_refused(tmp_path):
    destination = _delivery(tmp_path, "optionA", "test")
    frame = next(destination.glob("captures/*/frame.json"))
    record = json.loads(frame.read_text()); record["true_state"] = {"position_m": [0, 0, 0]}; frame.write_text(json.dumps(record))
    failed = {name for status, name, _ in validate_delivery(destination).failed}
    assert "test_role.no_answers_in_metadata" in failed and "inventory.sha256" in failed


def test_missing_or_foreign_manifest_fails_early(tmp_path):
    empty = tmp_path / "empty"; empty.mkdir()
    assert [name for _, name, _ in validate_delivery(empty).failed] == ["delivery.manifest"]
    (empty / "manifest.json").write_text(json.dumps({"schema": "something-else"}))
    assert [name for _, name, _ in validate_delivery(empty).failed] == ["delivery.schema"]
    assert delivery_validation.main([str(empty)]) == 1
