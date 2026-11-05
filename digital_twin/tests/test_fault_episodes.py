from __future__ import annotations

import hashlib
import json

import pytest

from dtlib.fault_episodes import _rebase_gravity_root, command_event, measurement_fault_truth_record, stage_gravity_inputs, write_json_atomic


def test_command_event_captures_sensor_only_fault_truth():
    command = {"schema": "fault_command_v1", "registry_sha256": "abc", "family": "attitude_estimate_bias",
               "kind": "inspector_fault", "channel": "attitude_estimate", "severity": "moderate", "seed": 51,
               "horizon_s": 1800.0, "onset_s": 400.0, "duration_s": 200.0, "bias_rad": 0.01,
               "axis": [1.0, 0.0, 0.0], "mode": "bias", "truth_access": "simulator_truth.damage_labels"}
    event = command_event(command, 1000.0)
    assert event is not None
    assert event["schema"] == "g1_24_fault_event_v1"
    assert event["fault_present"] is True
    assert event["truth_source"] == "fault_command"
    assert event["start_et"] == 1400.0 and event["end_et"] == 1600.0
    assert event["parameters"] == {"bias_rad": 0.01, "axis": [1.0, 0.0, 0.0], "mode": "bias"}
    assert command_event(None, 1000.0) is None


def test_write_json_atomic_writes_nested_record_and_digest(tmp_path):
    path = tmp_path / "nested" / "truth.json"
    payload = {"unit": {"kind": "healthy"}, "events": [{"event": "survey"}]}

    digest = write_json_atomic(path, payload)

    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert not path.with_name(path.name + ".tmp").exists()


def test_measurement_fault_truth_record_pairs_event_with_healthy_physics():
    command = {"schema": "fault_command_v1", "registry_sha256": "abc", "family": "attitude_estimate_bias",
               "kind": "inspector_fault", "channel": "attitude_estimate", "severity": "moderate", "seed": 51,
               "horizon_s": 1800.0, "onset_s": 400.0, "duration_s": 200.0, "bias_rad": 0.01,
               "axis": [1.0, 0.0, 0.0], "mode": "bias", "truth_access": "simulator_truth.damage_labels"}
    survey_event = {"et": 900.0, "event": "survey"}
    control = {"start_et": 1000.0, "events": [survey_event], "unit": {"unit_id": "jwst_healthy_e001", "target": "jwst",
               "episode": 1, "start_index": 42, "kind": "healthy"}, "inertial_parquet": "healthy.inertial.parquet"}
    unit = {**control["unit"], "unit_id": "jwst_attitude_estimate_bias_moderate_e001",
            "kind": "faulted", "family": "attitude_estimate_bias", "severity": "moderate"}

    truth = measurement_fault_truth_record(control, command, unit)

    assert truth["unit"]["unit_id"] == unit["unit_id"]
    assert truth["events"][0] == survey_event
    assert truth["events"][1]["family"] == "attitude_estimate_bias"
    assert truth["inertial_parquet"] == control["inertial_parquet"]
    assert truth["window"] == {}
    truth["events"][0]["event"] = "changed"
    assert control["events"] == [survey_event]

    control["events"].append({"event_type": "fault_injection", "fault_present": True})
    with pytest.raises(ValueError, match="without injected faults"):
        measurement_fault_truth_record(control, command, unit)


def test_command_event_rejects_invalid_timing():
    command = {"schema": "fault_command_v1", "registry_sha256": "abc", "family": "power_deviation",
               "kind": "inspector_fault", "channel": "power", "severity": "minor", "seed": 51,
               "horizon_s": 100.0, "onset_s": 80.0, "duration_s": 30.0, "power_scale": 1.2,
               "truth_access": "simulator_truth.damage_labels"}
    with pytest.raises(ValueError, match="invalid time window"):
        command_event(command, 1000.0)



def test_rebase_gravity_root_normalizes_checkpoint_and_receipt_environments(tmp_path, monkeypatch):
    attempt_root = tmp_path / "attempt"
    monkeypatch.setenv("DT_FAULT_GRAVITY_ROOT", str(attempt_root))
    environment = {"earth_harmonics": {"attempt_root": "/data/scratch/original_owner/attempt"}, "other": "unchanged"}

    _rebase_gravity_root(environment)

    assert environment["earth_harmonics"]["attempt_root"] == str(attempt_root.resolve())
    assert environment["other"] == "unchanged"


def test_stage_gravity_inputs_rebases_original_attempt_path_and_checks_pins(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    coefficients = b"pinned-coefficients"
    (source / "egm96_coefficients.npy").write_bytes(coefficients)
    metadata = {"source": {"path": str(source / "egm96.zip"), "retrieved_at": "2026-09-18T03:11:20.790265+00:00"},
                "coefficients_sha256": hashlib.sha256(coefficients).hexdigest()}
    (source / "egm96.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    original_root = "/data/scratch/original_owner/digital_twin/executions/original"
    pinned_metadata = json.loads(json.dumps(metadata))
    pinned_metadata["source"]["path"] = f"{original_root}/inputs/gravity/egm96.zip"
    metadata_bytes = (json.dumps(pinned_metadata, indent=2) + "\n").encode("utf-8")
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({"core": {"environment": {"earth_harmonics": {
        "attempt_root": original_root,
        "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "coefficients_sha256": hashlib.sha256(coefficients).hexdigest(),
    }}}}), encoding="utf-8")

    attempt = tmp_path / "attempt"
    manifest = stage_gravity_inputs(source, attempt, checkpoint)
    staged_metadata = attempt / "inputs/gravity/egm96.json"
    staged_coefficients = attempt / "inputs/gravity/egm96_coefficients.npy"
    assert hashlib.sha256(staged_metadata.read_bytes()).hexdigest() == manifest["egm96.json"]["sha256"]
    assert hashlib.sha256(staged_coefficients.read_bytes()).hexdigest() == manifest["egm96_coefficients.npy"]["sha256"]
    assert json.loads(staged_metadata.read_text(encoding="utf-8"))["source"]["path"] == f"{original_root}/inputs/gravity/egm96.zip"

    checkpoint_data = json.loads(checkpoint.read_text(encoding="utf-8"))
    checkpoint_data["core"]["environment"]["earth_harmonics"]["metadata_sha256"] = "not-the-pinned-hash"
    checkpoint.write_text(json.dumps(checkpoint_data), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata does not match checkpoint pin"):
        stage_gravity_inputs(source, tmp_path / "bad-attempt", checkpoint)
