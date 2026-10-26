"""Actual-flight handoff timing, partial results, immutable inputs and independent receiver validation."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig
from interface.group2.delivery_validation import HOST_PATH_ROOTS
from interface.group2.u2_recording import U2FlightRecorder
from interface.group2.u2_native_validation import consume_native, validate_native_package
from interface.group2.u2_validation import (
    APPLIED_COLUMNS, COMMANDED_COLUMNS, TRUTH_KINEMATIC_COLUMNS, NATIVE_SCHEMA, LEGACY_NATIVE_SCHEMA,
    consume, validate_package, sha256_file,
)


def _state(x=35):
    return SimpleNamespace(position_m=[[x, 0, 0]], quaternion_xyzw=[[0, 0, 0, 1]],
                           linear_velocity_mps=[[0.1, 0, 0]], angular_velocity_radps=[[0, 0, 0]])


def _inputs():
    return {"observation": torch.tensor([[0.7, 0, 0, 0, 0, 0, 1, .1, 0, 0, 0, 0, 0, .4, 0, .1, .7, 0]]),
            "navigation_goal": torch.tensor([[1., 0, 0]]), "flight_phase": torch.tensor([0]),
            "inspection_enabled": torch.tensor([False])}


def _row(step, *, episode=1, seed=20, phase="approach", physical=False):
    values = [35 + step * .01, 0, 0, 0, 0, 0, 1, .1, 0, 0, 0, 0, 0]
    return {"step": step, "episode_id": episode, "seed": seed, "dt_s": .1, "phase": phase,
            "manual_assisted": False, "termination_reason": "",
            **dict(zip(TRUTH_KINEMATIC_COLUMNS, values, strict=True)),
            **dict(zip(COMMANDED_COLUMNS, [.2, 0, 0, 0, 0, 0], strict=True)),
            **dict(zip(APPLIED_COLUMNS, [.07 if physical else 0, 0, 0, 0, 0, 0], strict=True))}


def _read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _recorder(tmp_path, *, physical=False):
    mission = FreeFlyerConfig()
    if physical:
        from dataclasses import asdict
        mission = dict(asdict(mission), thruster_model={"fixture": True})
    return U2FlightRecorder(tmp_path / "u2", run_id="run-1", mission=mission,
                            source_metadata={"backend": "cpu_test", "scene": "simple"})


def _flight(tmp_path, *, physical=False, mode="automatic", steps=1):
    recorder = _recorder(tmp_path, physical=physical)
    recorder.begin_episode(1, 20, _state(), "approach")
    action = torch.tensor([[.2, 0, 0, 0, 0, 0]])
    for k in range(steps):
        recorder.record_action(1, 20, k, _inputs(), action, control_mode=mode)
        row = _row(k + 1, phase="hold", physical=physical)
        recorder.after_step(k + 1, action, row)
    recorder.end_episode(True)
    recorder.close()
    return recorder.root


def _rehash(root):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    for relative in manifest["file_sha256"]:
        manifest["file_sha256"][relative] = sha256_file(root / relative)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _edit_csv(path, edit):
    rows = _read(path)
    edit(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _legacy_package(root):
    """Make a disposable v1 package with its historical blank-receipt semantics and no new metadata."""
    for relative in ("manifest.json", "contract.json", "episode_0001/episode.json"):
        path = root / relative
        value = json.loads(path.read_text())
        value["package_schema"] = LEGACY_NATIVE_SCHEMA
        value.pop("sensor_latency_modelled")
        if relative == "contract.json":
            value["receipt_time_s"] = "blank: no physical sensor/transport latency measurement"
        if relative.endswith("episode.json"):
            value["observation_timing"] = "synchronous simulation; sensor receipt latency is not measured"
        path.write_text(json.dumps(value), encoding="utf-8")
    _edit_csv(root / "episode_0001/observations.csv", lambda rows: [row.update(receipt_time_s="") for row in rows])
    _rehash(root)


def test_actual_input_is_copied_without_resampling_or_aliasing(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.begin_episode(1, 20, _state(), "approach")
    inputs, action = _inputs(), torch.tensor([[.2, 0, 0, 0, 0, 0]])
    # A noisy observed position need not equal true position divided by mission range.
    inputs["observation"][0, 0] = .712
    expected = inputs["observation"][0].tolist()
    recorder.record_action(1, 20, 0, inputs, action, true_state=_state())
    assert inputs["observation"][0].tolist() == expected
    inputs["observation"].zero_()
    inputs["navigation_goal"].zero_()
    recorder.after_step(1, action, _row(1))
    recorder.end_episode(True)
    recorder.close()
    folder = recorder.root / "episode_0001"
    obs = _read(folder / "observations.csv")[0]
    assert float(obs["obs_position_x_norm"]) == expected[0]
    assert obs["receipt_time_s"] == obs["acquisition_time_s"] == obs["available_at_sim_time_s"] == "0.0"
    context = json.loads((folder / "controller_inputs.jsonl").read_text())
    assert context["controller_context"]["navigation_goal"] == [[1, 0, 0]]
    report = validate_native_package(recorder.root)
    assert not report.failed, report.text()


def test_native_synchronous_receipts_cover_completed_steps_without_dropouts(tmp_path):
    root = _flight(tmp_path, steps=4)
    for relative in ("manifest.json", "contract.json", "episode_0001/episode.json"):
        metadata = json.loads((root / relative).read_text())
        assert metadata["package_schema"] == NATIVE_SCHEMA
        assert metadata["sensor_latency_modelled"] is False
    observations = _read(root / "episode_0001/observations.csv")
    assert [float(row["receipt_time_s"]) for row in observations] == pytest.approx([0, .1, .2, .3])
    assert all(row["obs_valid"] == "1" and row["receipt_time_s"] == row["acquisition_time_s"]
               == row["available_at_sim_time_s"] for row in observations)
    assert not any(row["event_type"].startswith("fault_") for row in _read(root / "episode_0001/events.csv"))
    result = consume(root / "episode_0001", window=2)
    assert result["availability_field"] == "receipt_time_s" and result["largest_window"] == 2
    assert result["valid_observations"] == 4 and not result["sensor_latency_modelled"]


@pytest.mark.parametrize("field", ["receipt_time_s", "acquisition_time_s", "available_at_sim_time_s"])
@pytest.mark.parametrize("value", ["", "0.05", "0.15", "nan", "inf", "-inf", "not-a-time"])
def test_native_rejects_missing_nonfinite_early_or_delayed_timing(tmp_path, field, value):
    root = _flight(tmp_path, steps=3)
    folder = root / "episode_0001"
    _edit_csv(folder / "observations.csv", lambda rows: rows[1].update({field: value}))
    _rehash(root)
    report = validate_package(root)
    assert any(check.endswith(".actual_observations") for check, _, _ in report.failed), report.text()
    with pytest.raises(ValueError):
        consume(folder)


@pytest.mark.parametrize("relative", ["manifest.json", "contract.json", "episode_0001/episode.json"])
@pytest.mark.parametrize("value", [None, True, 0, "false"])
def test_native_requires_explicit_boolean_latency_model_metadata(tmp_path, relative, value):
    root = _flight(tmp_path)
    path = root / relative
    metadata = json.loads(path.read_text())
    if value is None:
        metadata.pop("sensor_latency_modelled")
    else:
        metadata["sensor_latency_modelled"] = value
    path.write_text(json.dumps(metadata), encoding="utf-8")
    _rehash(root)
    report = validate_package(root)
    assert any(check.endswith(".sensor_latency_modelled") for check, _, _ in report.failed), report.text()


def test_legacy_native_blank_receipts_remain_readable_without_rewriting_package(tmp_path):
    root = _flight(tmp_path, steps=3)
    _legacy_package(root)
    before = {path.relative_to(root): sha256_file(path) for path in root.rglob("*") if path.is_file()}
    report = validate_package(root)
    assert not report.failed, report.text()
    result = consume(root / "episode_0001", window=2)
    assert result["package_schema"] == LEGACY_NATIVE_SCHEMA
    assert result["availability_field"] == "available_at_sim_time_s"
    assert result["valid_observations"] == 3 and result["largest_window"] == 2
    assert before == {path.relative_to(root): sha256_file(path) for path in root.rglob("*") if path.is_file()}
    # Legacy schema is a distinct contract, not permission to accept either receipt representation.
    _edit_csv(root / "episode_0001/observations.csv", lambda rows: rows[1].update(receipt_time_s="0.1"))
    _rehash(root)
    assert validate_package(root).failed


@pytest.mark.parametrize("relative", ["manifest.json", "contract.json", "episode_0001/episode.json"])
def test_native_rejects_mixed_schema_versions(tmp_path, relative):
    root = _flight(tmp_path)
    path = root / relative
    metadata = json.loads(path.read_text())
    metadata["package_schema"] = LEGACY_NATIVE_SCHEMA
    path.write_text(json.dumps(metadata), encoding="utf-8")
    _rehash(root)
    assert validate_package(root).failed


@pytest.mark.parametrize("mode", ["automatic", "manual", "recovery"])
@pytest.mark.parametrize("physical", [False, True])
def test_native_mode_and_actuation_are_not_forced_into_synthetic_contract(tmp_path, physical, mode):
    root = _flight(tmp_path, physical=physical, mode=mode)
    report = validate_native_package(root)
    assert not report.failed, report.text()
    commands = _read(root / "episode_0001/commands.csv")
    assert commands[0]["control_mode"] == mode
    if physical:
        assert float(commands[0]["applied_force_x_normalized"]) == .07
        assert commands[0]["applied_from_command_step"] == ""
    result = consume_native(root / "episode_0001", window=3)
    assert result["future_timestamp_leaks"] == 0
    assert result["manual_rows"] == int(mode == "manual")
    assert not result["sensor_latency_measured"]


def test_pending_action_with_no_post_state_stays_out_of_csv(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.begin_episode(1, 20, _state(), "approach")
    recorder.record_action(1, 20, 0, _inputs(), [[.2, 0, 0, 0, 0, 0]])
    recorder.close(status="failed", error="physics stopped before returning")
    folder = recorder.root / "episode_0001"
    assert len(_read(folder / "truth_state.csv")) == 1
    assert not _read(folder / "commands.csv")
    assert not _read(folder / "observations.csv")
    info = json.loads((folder / "episode.json").read_text())
    assert info["steps"] == 0 and info["incomplete_actions"][0]["step"] == 0
    assert "physics stopped" in info["incomplete_actions"][0]["reason"]
    report = validate_native_package(recorder.root)
    assert not report.failed, report.text()


def test_empty_run_and_zero_step_episodes_remain_honest_and_separate(tmp_path):
    recorder = _recorder(tmp_path)
    for _ in range(2):
        recorder.begin_episode(1, 20, _state(), "approach")
        recorder.end_episode(False)
    recorder.close(status="stopped")
    recorder.close()
    assert (recorder.root / "episode_0001/truth_state.csv").is_file()
    assert (recorder.root / "episode_0002/truth_state.csv").is_file()
    assert not validate_native_package(recorder.root).failed
    empty = U2FlightRecorder(tmp_path / "empty", run_id="empty", mission=FreeFlyerConfig())
    empty.close(status="failed", error="initialization failed")
    assert not validate_native_package(empty.root).failed


def test_refuse_overwrite_and_invalid_callback_sequence(tmp_path):
    recorder = _recorder(tmp_path)
    with pytest.raises(FileExistsError):
        _recorder(tmp_path)
    recorder.begin_episode(1, 20, _state(), "approach")
    with pytest.raises(ValueError, match="episode"):
        recorder.record_action(2, 20, 0, _inputs(), [[0] * 6])
    recorder.record_action(1, 20, 0, _inputs(), [[0] * 6])
    with pytest.raises(RuntimeError, match="no completed"):
        recorder.record_action(1, 20, 0, _inputs(), [[0] * 6])
    with pytest.raises(ValueError, match="next state"):
        recorder.after_step(2, [[0] * 6], _row(2))
    recorder.close(status="failed")


@pytest.mark.parametrize("kind", ["future", "missing_reset", "event", "nan_context", "fake_drop"])
def test_semantic_corruption_is_rejected_even_after_hashes_are_updated(tmp_path, kind):
    root = _flight(tmp_path)
    folder = root / "episode_0001"
    if kind == "future":
        _edit_csv(folder / "commands.csv", lambda rows: rows[0].update(controller_input_step="2"))
    elif kind == "missing_reset":
        _edit_csv(folder / "truth_state.csv", lambda rows: rows.pop(0))
    elif kind == "event":
        _edit_csv(folder / "events.csv", lambda rows: rows[1].update(event_time_s="9"))
    elif kind == "fake_drop":
        _edit_csv(folder / "observations.csv", lambda rows: rows[0].update(obs_valid="0", receipt_time_s=""))
    else:
        path = folder / "controller_inputs.jsonl"
        row = json.loads(path.read_text())
        row["controller_context"]["navigation_goal"] = [float("nan")]
        path.write_text(json.dumps(row) + "\n")
    _rehash(root)
    assert validate_native_package(root).failed
    with pytest.raises(ValueError):
        consume_native(folder)


def test_validator_rejects_hash_path_escape_and_missing_inventory(tmp_path):
    root = _flight(tmp_path)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["file_sha256"]["../outside.json"] = "fake"
    del manifest["file_sha256"]["episode_0001/events.csv"]
    path.write_text(json.dumps(manifest))
    report = validate_native_package(root)
    assert report.failed
    assert "Package path" in report.text()


def test_bundled_validator_knows_every_served_bc_frame_layout():
    from autonomous.behavior_cloning.bc_model import FRAME_LAYOUTS, frame_layout
    from interface.group2.u2_native_validation import BC_FRAME_SIZES

    assert BC_FRAME_SIZES == {schema: frame_layout(schema)[1] for schema in FRAME_LAYOUTS}


@pytest.mark.parametrize("legacy", [False, True])
def test_receiver_runs_without_site_packages_or_repository(tmp_path, legacy):
    root = _flight(tmp_path, steps=3)
    if legacy:
        _legacy_package(root)
    environment = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-B", "-S", str(root / "tools/u2_native_validation.py"), str(root)],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAIL=0" in result.stdout
    # Import only the two bundled tools; generic dispatch and causal consume need no project dependencies.
    script = ("import json, pathlib, sys; sys.path.insert(0, sys.argv[1]); "
              "from u2_validation import validate_package, consume; "
              "assert not validate_package(pathlib.Path(sys.argv[2])).failed; "
              "print(json.dumps(consume(pathlib.Path(sys.argv[2]) / 'episode_0001', window=2)))")
    result = subprocess.run([sys.executable, "-B", "-S", "-c", script, str(root / "tools"), str(root)],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    consumed = json.loads(result.stdout)
    assert consumed["valid_observations"] == 3 and consumed["largest_window"] == 2
    assert consumed["availability_field"] == ("available_at_sim_time_s" if legacy else "receipt_time_s")


@pytest.mark.parametrize("legacy", [False, True])
def test_handoff_cli_validates_and_consumes_both_native_schemas(tmp_path, capsys, legacy):
    from interface.group2.u2_handoff import main

    root = _flight(tmp_path)
    if legacy:
        _legacy_package(root)
    assert main(["validate", str(root)]) == 0
    assert "FAIL=0" in capsys.readouterr().out
    assert main(["consume", str(root / "episode_0001"), "--window", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["package_schema"] == (LEGACY_NATIVE_SCHEMA if legacy else NATIVE_SCHEMA)
    assert result["valid_observations"] == 1


def test_flush_occurs_by_tenth_transition_without_per_step_metadata_writes(tmp_path):
    recorder = _recorder(tmp_path)
    recorder.begin_episode(1, 20, _state(), "approach")
    metadata = recorder.root / "episode_0001/episode.json"
    original = metadata.read_bytes()
    action = [[.2, 0, 0, 0, 0, 0]]
    for k in range(10):
        recorder.record_action(1, 20, k, _inputs(), action)
        recorder.after_step(k + 1, action, _row(k + 1))
    assert len(_read(recorder.root / "episode_0001/commands.csv")) == 10
    assert metadata.read_bytes() == original
    recorder.end_episode(True)
    recorder.close()
    assert not validate_native_package(recorder.root).failed


def test_full_record_attachment_preserves_originals_and_only_indexes_retained_photos(tmp_path):
    recorder = _recorder(tmp_path)
    records = tmp_path / "original"
    records.mkdir()
    for name, content in (("telemetry.csv", "step,x\n1,35\n"), ("manifest.json", '{"original":true}'),
                          ("gate.json", '{"pass":false}'), ("worker.log", "not a metrics artifact")):
        (records / name).write_text(content)
    captures = tmp_path / "auto_capture"
    for folder in ("episode_a/step_0", ".live/pair_1", "mode_0/pair_2", "staging/pair_3"):
        directory = captures / folder
        directory.mkdir(parents=True)
        (directory / "frame.json").write_text(json.dumps({"frame_id": 0, "episode_id": 1, "control_step": 0}))
        (directory / "rgb_rt.png").write_bytes(b"photo RT")
        (directory / "rgb_pt.png").write_bytes(b"photo PT")
    recorder.attach_artifacts(records, {"auto_capture": captures, "manual_capture": None})
    recorder.close(status="stopped")
    assert (records / "telemetry.csv").read_bytes() == (recorder.root / "flight_records/telemetry.csv").read_bytes()
    assert not (recorder.root / "flight_records/worker.log").exists()
    assert not list(recorder.root.rglob("*.png"))
    index = json.loads((recorder.root / "photos_index.json").read_text())
    assert len(index["captures"]) == 1 and index["capture_available"]
    assert not index["images_embedded"] and index["requires_external_files"]
    assert all(image["exists"] for image in index["captures"][0]["images"])
    report = validate_native_package(recorder.root)
    assert not report.failed, report.text()
    with pytest.raises(RuntimeError):
        recorder.attach_artifacts(records)


def test_package_names_no_host_paths_and_keeps_original_record_hashes(tmp_path):
    from dataclasses import asdict

    mission = dict(asdict(FreeFlyerConfig()), asset_baseline={"root": "/data/shared/assets/baseline"})
    recorder = U2FlightRecorder(tmp_path / "u2", run_id="run-1", mission=mission, source_metadata={
        "backend": "cpu_test", "runtime": {"kit_portable_root": "/data/shared/kit"},
        "scene": {"source_contract": {"inspector": {"asset_usd": "/data/shared/assets/inspector.usd"}}}})
    recorder.begin_episode(1, 20, _state(), "approach")
    action = torch.tensor([[.2, 0, 0, 0, 0, 0]])
    for k in range(2):
        recorder.record_action(1, 20, k, dict(_inputs(), scene_usd="/data/shared/assets/scene.usd"), action)
        recorder.after_step(k + 1, action, _row(k + 1, phase="hold"))
    recorder.end_episode(True)
    records = tmp_path / "original"
    records.mkdir()
    for name, value in (("manifest.json", {"arguments": {"out_dir": "/data/scratch/u/run"},
                                           "gate_path": "/data/scratch/u/run/gate.json"}),
                        ("status.json", {"image_root": "/data/scratch/u/img"}),
                        ("config.json", {"kit_args": "--/app/w=1 --portable-root /home/u/.cache/isaac/group1 --/x=2"})):
        (records / name).write_text(json.dumps(value))
    (records / "telemetry.csv").write_text("step,x\n1,35\n")
    captures = tmp_path / "auto_capture"
    directory = captures / "episode_a/step_0"
    directory.mkdir(parents=True)
    (directory / "frame.json").write_text(json.dumps({"frame_id": 0, "episode_id": 1, "control_step": 0,
                                                      "realtime_rgb": "/data/scratch/u/img/rgb_rt.png"}))
    (directory / "rgb_rt.png").write_bytes(b"photo RT")
    (directory / "rgb_pt.png").write_bytes(b"photo PT")
    recorder.attach_artifacts(records, {"auto_capture": captures})
    recorder.close()
    for path in recorder.root.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            assert not [token for token in HOST_PATH_ROOTS if token in text], path
    assert (records / "telemetry.csv").read_bytes() == (recorder.root / "flight_records/telemetry.csv").read_bytes()
    manifest = json.loads((recorder.root / "manifest.json").read_text())
    entries = {item["source"]: item for item in manifest["flight_records"]}
    assert set(entries) == {"manifest.json", "status.json", "config.json", "telemetry.csv"}
    assert json.loads((recorder.root / "flight_records/config.json").read_text())["kit_args"] == "--/app/w=1 --portable-root group1 --/x=2"
    copy = recorder.root / "flight_records/manifest.json"
    assert entries["manifest.json"]["portable"] is True
    assert entries["manifest.json"]["source_sha256"] == sha256_file(records / "manifest.json")
    assert entries["manifest.json"]["sha256"] == sha256_file(copy)
    assert entries["manifest.json"]["bytes"] == copy.stat().st_size
    assert entries["telemetry.csv"]["portable"] is False
    assert entries["telemetry.csv"]["source_sha256"] == entries["telemetry.csv"]["sha256"]
    assert json.loads(copy.read_text()) == {"arguments": {"out_dir": "run"}, "gate_path": "gate.json"}
    index = json.loads((recorder.root / "photos_index.json").read_text())
    assert index["roots"][0]["path"] == captures.name
    assert index["captures"][0]["metadata_path"] == "episode_a/step_0/frame.json"
    images = index["captures"][0]["images"]
    assert all(image["exists"] and not Path(image["path"]).is_absolute() and (captures / image["path"]).is_file()
               for image in images)
    assert images[0]["recorded_reference"] == "rgb_rt.png"
    report = validate_native_package(recorder.root)
    assert not report.failed, report.text()
    assert manifest["source_metadata"]["runtime"]["kit_portable_root"] == "kit"
    episode = json.loads((recorder.root / "episode_0001/episode.json").read_text())
    assert episode["resolved_config"]["mission"]["asset_baseline"]["root"] == "baseline"


def test_dagger_teacher_queries_are_a_separate_restricted_stream(tmp_path):
    recorder = U2FlightRecorder(tmp_path / "u2", run_id="dagger", mission=FreeFlyerConfig(),
                                source_metadata={"purpose": "dagger_sampling", "controller": "bc"})
    recorder.begin_episode(1, 20, _state(), "approach")
    with pytest.raises(ValueError, match="actual queried"):
        recorder.record_action(1, 20, 0, _inputs(), [[.2, 0, 0, 0, 0, 0]])
    teacher = torch.tensor([[.9, 0, 0, 0, 0, 0]])
    inputs = _inputs()
    inputs["bc_inference"] = {"feature_schema": "jwst-bc-state-error-v2", "frame_size": 53,
                              "encoded_features": [[0.0] * 53]}
    recorder.record_action(1, 20, 0, inputs, [[.2, 0, 0, 0, 0, 0]], teacher_action=teacher)
    expected = teacher[0].tolist()
    teacher.zero_()
    recorder.after_step(1, [[.2, 0, 0, 0, 0, 0]], _row(1))
    recorder.end_episode(True)
    recorder.close()
    folder = recorder.root / "episode_0001"
    label = json.loads((folder / "teacher_labels.jsonl").read_text())
    assert label["teacher_action"] == expected and label["label_stream"] == "restricted"
    context = json.loads((folder / "controller_inputs.jsonl").read_text())
    assert "teacher_action" not in context["controller_context"]
    assert _read(folder / "commands.csv")[0]["commanded_force_x_normalized"] == "0.2"
    report = validate_native_package(recorder.root)
    assert not report.failed, report.text()


def test_general_receiver_dispatches_native_and_parallel_collections(tmp_path):
    from interface.group2.u2_validation import consume, validate_package
    root_a = _flight(tmp_path / "worker_a")
    root_b = _flight(tmp_path / "worker_b")
    _legacy_package(root_b)
    assert not validate_package(root_a).failed
    assert consume(root_a / "episode_0001")["future_timestamp_leaks"] == 0
    # A collection references direct complete native packages, not their interior episode directories.
    collection = tmp_path / "collection"
    collection.mkdir()
    import shutil
    shutil.copytree(root_a, collection / "worker_a")
    shutil.copytree(root_b, collection / "worker_b")
    manifest = {"schema": "group3-u2-collection-v1", "status": "completed", "finalized": True,
                "error": None, "members": ["worker_a", "worker_b"], "missing": [], "failed": []}
    path = collection / "manifest.json"
    path.write_text(json.dumps(manifest))
    report = validate_package(collection)
    assert not report.failed, report.text()
    manifest["members"].append("worker_a")
    path.write_text(json.dumps(manifest))
    assert validate_package(collection).failed


@pytest.mark.parametrize("field,value", [
    ("obs_coverage_fraction", "-0.01"), ("obs_coverage_fraction", "1.01"),
    ("obs_abort_requested", "0.5"), ("obs_abort_requested", "2"),
])
def test_observation_domain_constraints_reject_invalid_values_with_valid_hashes(tmp_path, field, value):
    root = _flight(tmp_path)
    _edit_csv(root / "episode_0001/observations.csv", lambda rows: rows[0].update({field: value}))
    _rehash(root)
    report = validate_native_package(root)
    assert any("actual_observations" in name for name, _, _ in report.failed), report.text()


@pytest.mark.parametrize("mode,requires_features", [("automatic", True), ("manual", False), ("recovery", False)])
def test_bc_automatic_flight_requires_actual_encoded_inputs_while_override_modes_do_not(tmp_path, mode,
                                                                                      requires_features):
    root = _flight(tmp_path, mode=mode)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_metadata"]["controller"] = "bc"
    manifest_path.write_text(json.dumps(manifest))
    report = validate_native_package(root)
    assert bool(report.failed) == requires_features, report.text()


@pytest.mark.parametrize("encoded_size,valid", [(53, True), (44, False), (52, False), (54, False)])
def test_bc_encoded_input_must_match_the_feature_frame_width(tmp_path, encoded_size, valid):
    root = _flight(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_metadata"]["controller"] = "bc"
    manifest_path.write_text(json.dumps(manifest))
    context_path = root / "episode_0001/controller_inputs.jsonl"
    context = json.loads(context_path.read_text())
    context["controller_context"]["bc_inference"] = {"feature_schema": "jwst-bc-state-error-v2", "frame_size": 53,
                                                     "encoded_features": [[0.0] * encoded_size]}
    context_path.write_text(json.dumps(context) + "\n")
    _rehash(root)
    report = validate_native_package(root)
    assert not report.failed if valid else report.failed, report.text()
