"""CLI access to the Dashboard's real result readers, with an isolated scheduler and no GPU execution."""
import base64
import json
from pathlib import Path

import pytest

from autonomous.evaluation.artifact_io import atomic_json
from interface import cli_runtime as cli
from interface.group2.group2_storage import Group2Storage
from interface.learning_tasks import LearningTasks
from interface.run_config import defaults
from tests.helpers import start
from tests.interface.group2.test_option_storage import publish


@pytest.fixture
def result_manager(manager, monkeypatch):
    """Retain shared storage/readers while isolating polling and the scheduler transport."""
    monkeypatch.setattr(cli, "FlightTasks", lambda root, **kwargs: manager)
    monkeypatch.setattr(manager, "poll", lambda: None)
    monkeypatch.setattr(manager.backend, "enable_existing_allocation", lambda: None)
    return manager


def read_cli(capsys, *arguments):
    """Require one parseable JSON response, including exports delivered through the SSH text channel."""
    assert cli.execute_cli(list(arguments)) == 0
    return json.loads(capsys.readouterr().out)


def model_directory(root):
    """Build a valid lightweight artifact reference without deserializing model weights."""
    model = root / "saved-model"
    atomic_json(model / "training_report.json", {})
    config = {**defaults(), "controller": "bc", "u2_handoff": True, "episodes": 7, "stream": False}
    atomic_json(model / "bc_run_config.json", config)
    (model / "policy.pt").write_bytes(b"Fixture weights are hashed but never loaded")
    return model


def test_history_and_capabilities_reuse_managers_without_submitting(result_manager, capsys):
    manager = result_manager
    item = start(manager, scene="simple")
    submissions = sum(command[0] == "sbatch" for command, _ in manager.calls)
    assert read_cli(capsys, "--list") == manager.list()
    assert read_cli(capsys, "--capabilities") == manager.capabilities()
    assert sum(command[0] == "sbatch" for command, _ in manager.calls) == submissions
    assert read_cli(capsys, "--status", item["id"])["id"] == item["id"]


def test_telemetry_pages_keep_byte_cursor_episode_boundary_and_partial_tail(result_manager, capsys):
    manager = result_manager
    item = start(manager, scene="simple")
    folder = manager.backend.output_folder(manager._run_directory(item["id"]), item["children"][0])
    rows = [{"episode_id": 1, "step": step} for step in range(2002)] + [{"episode_id": 2, "step": 1}]
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (folder / "telemetry.jsonl").write_bytes(data + b'{"episode_id":2')
    first = read_cli(capsys, "--telemetry", item["id"], "--episode", "1")
    assert first == manager.telemetry(item["id"], "simple", episode=1)
    assert first["rows"] == rows[:2000] and first["more"]
    second = read_cli(capsys, "--telemetry", item["id"], "--cursor", str(first["cursor"]), "--episode", "1")
    assert second["rows"] == rows[2000:2002] and not second["more"]
    last = read_cli(capsys, "--telemetry", item["id"], "--cursor", str(second["cursor"]), "--episode", "2")
    assert last["rows"] == rows[-1:] and not last["more"]


def test_artifact_export_preserves_bytes_across_chunks_and_uses_shared_allowlist(result_manager, capsys):
    manager = result_manager
    item = start(manager, scene="simple")
    folder = manager.backend.output_folder(manager._run_directory(item["id"]), item["children"][0])
    content = b"step,reward\r\n" + b"1,12\r\n" * 20000 + b"last,3"
    path = folder / "telemetry.csv"
    path.write_bytes(content)
    args = ("--artifact", item["id"], "--result-file", "telemetry.csv")
    result = read_cli(capsys, *args)
    assert result == {"path": str(manager.artifact_path(item["id"], "simple", "telemetry.csv")),
                      "filename": "telemetry.csv", "size_bytes": len(content)}
    exported = read_cli(capsys, *args, "--include-data")
    assert base64.b64decode(exported.pop("data_base64"), validate=True) == content
    assert exported == result
    with pytest.raises(ValueError, match="Invalid artifact"):
        cli.execute_cli(["--artifact", item["id"], "--result-file", "../config.json"])
    with pytest.raises(ValueError, match="Invalid scene"):
        cli.execute_cli([*args, "--result-scene", "another-group"])


def test_large_artifact_exports_fail_before_output_but_keep_scp_path(result_manager, monkeypatch, capsys):
    manager = result_manager
    item = start(manager, scene="simple")
    folder = manager.backend.output_folder(manager._run_directory(item["id"]), item["children"][0])
    (folder / "telemetry.csv").write_bytes(b"123456789")
    monkeypatch.setattr(cli, "MAX_RESULT_EXPORT_BYTES", 8)
    arguments = ["--artifact", item["id"], "--result-file", "telemetry.csv"]
    with pytest.raises(ValueError, match="export limit"):
        cli.execute_cli([*arguments, "--include-data"])
    assert not capsys.readouterr().out
    assert read_cli(capsys, *arguments)["path"] == str(folder / "telemetry.csv")


def test_missing_result_never_starts_a_new_flight(result_manager):
    manager = result_manager
    with pytest.raises(FileNotFoundError):
        cli.execute_cli(["--artifact", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "--result-file", "gate.json"])
    assert not any(command[0] == "sbatch" for command, _ in manager.calls)


def test_images_export_a_matching_pair_and_archive_index(result_manager, capsys, monkeypatch):
    manager = result_manager
    item = start(manager, scene="group1")
    folder = manager.backend.output_folder(manager._run_directory(item["id"]), item["children"][0])
    atomic_json(folder / "manifest.json", {"runtime": {"group2_capture": {"output": "capture_a"}}})
    images = manager.storage.capture_root(item["id"])
    storage = Group2Storage(images, retention_root=images.parent, cadence_steps=10)
    try:
        storage.begin_episode(episode=1, seed=42, run_id="capture_a")
        publish(storage)
        pair = manager.latest_pair(item["id"])
        response = read_cli(capsys, "--images", item["id"], "--include-data")
        assert response["available"] and response["record"] == pair["record"]
        for name, expected in pair["rgb_bytes"].items():
            image = response["images"][name]
            assert base64.b64decode(image["data_base64"], validate=True) == expected
            assert image["path"] == pair["record"][name]
        assert read_cli(capsys, "--archives", item["id"]) == manager.archives(item["id"])
        monkeypatch.setattr(cli, "MAX_RESULT_EXPORT_BYTES", 5)
        with pytest.raises(ValueError, match="Image pair exceeds"):
            cli.execute_cli(["--images", item["id"], "--include-data"])
        assert not capsys.readouterr().out
    finally:
        storage.close()


def test_no_images_has_same_unavailable_response(result_manager, capsys):
    item = start(result_manager, scene="simple")
    assert read_cli(capsys, "--images", item["id"], "--include-data") == {"available": False}


def test_imported_model_appears_in_dashboard_learning_overview(result_manager, capsys):
    manager = result_manager
    model = model_directory(manager.root)
    reference = read_cli(capsys, "--import-artifact", "model", str(model))
    dashboard = LearningTasks(manager).overview()
    assert any(item["path"] == reference["path"] for item in dashboard["artifacts"])
    assert read_cli(capsys, "--list", "--task-type", "learning") == json.loads(json.dumps(dashboard))
    (model / "bc_run_config.json").unlink()
    with pytest.raises(ValueError, match="Missing bc_run_config"):
        cli.execute_cli(["--import-artifact", "model", str(model)])
    assert not any(command[0] == "sbatch" for command, _ in manager.calls)


def test_learning_logs_use_dashboard_bounded_tail(result_manager, capsys):
    manager = result_manager
    learning = LearningTasks(manager)
    task = learning.start({"stage": "optimize", "settings": {"scene": "simple"}})
    folder = learning._folder(task["id"])
    (folder / "worker.log").write_text("x" * 40000 + "worker failure detail", encoding="utf-8")
    assert read_cli(capsys, "--learning-log", task["id"]) == learning.log_tail(task["id"])


@pytest.mark.parametrize("enabled", [False, True])
def test_playback_uses_dashboard_single_live_episode_and_current_handoff(result_manager, capsys, enabled):
    manager = result_manager
    model = model_directory(manager.root)
    flags = ["--u2-handoff"] if enabled else []
    task = read_cli(capsys, "--playback", str(model), *flags)
    config = task["config"]
    assert config["stream"] is True and config["episodes"] == 1
    assert config["capture"]["enabled"] is False and config["u2_handoff"] is enabled
    assert config["checkpoint"] == str(model / "policy.pt")
    submissions = [kwargs for command, kwargs in manager.calls if command[0] == "sbatch"]
    assert len(submissions) == 1
    assert json.loads(Path(submissions[0]["env"]["RUN_CONFIG"]).read_text()) == config


@pytest.mark.parametrize("keep", [False, True])
def test_playback_wait_closes_the_live_session_like_a_flight_wait(result_manager, monkeypatch, capsys, keep):
    watched = []
    monkeypatch.setattr(cli, "_watch_flight", lambda manager, result, *, close: watched.append((result["id"], close)) or 0)
    flags = ["--keep-session"] if keep else []
    assert cli.execute_cli(["--playback", str(model_directory(result_manager.root)), "--wait", *flags]) == 0
    task = json.loads(capsys.readouterr().out)
    assert watched == [(task["id"], not keep)]


def test_playback_reports_failed_submission_receipt_to_shell(result_manager, monkeypatch, capsys):
    """A failed or interrupted inline worker must not look successful to a shell script."""
    receipt = {"id": "failed-model-flight", "children": [{"state": "failed"}]}
    monkeypatch.setattr(LearningTasks, "playback", lambda *a, **k: receipt)
    assert cli.execute_cli(["--playback", "/model"]) == 2
    assert json.loads(capsys.readouterr().out) == receipt


@pytest.mark.parametrize("arguments", [
    ["--list"], ["--list", "--task-type", "learning"], ["--capabilities"],
    ["--import-artifact", "model", "/not/read"], ["--learning-log", "old-job"], ["--playback", "/not/read"],
    ["--telemetry", "old-flight", "--cursor", "42", "--episode", "1"], ["--archives", "old-flight"],
    ["--images", "old-flight", "--include-data"],
    ["--artifact", "old-flight", "--result-file", "telemetry.csv", "--include-data"],
    ["--playback", "/not/read", "--inspection-mode", "segment_total_nbv", "--segment-regions", "mirror", "bus"],
])
def test_result_dry_run_never_constructs_manager_or_creates_root(tmp_path, monkeypatch, capsys, arguments):
    root = tmp_path / "must-not-exist"
    monkeypatch.setattr(cli, "FlightTasks", lambda *a, **k: pytest.fail("Dry-run constructed a manager"))
    result = read_cli(capsys, *arguments, "--output", str(root), "--dry-run")
    assert result["root"] == str(root) and not root.exists()


@pytest.mark.parametrize("arguments", [
    ["--list", "--status", "old-flight"], ["--list", "--archives", "old-flight"],
    ["--list", "--controller", "scripted"], ["--list", "--set", "continuous=false"],
    ["--list", "--stage", "train"], ["--telemetry", "id", "--include-data"],
    ["--list", "--cursor", "0"], ["--cursor", "0"], ["--episode", "1"], ["--include-data"],
    ["--result-file", "worker.log"], ["--artifact", "id"], ["--import-artifact", "wrong", "/path"],
    ["--telemetry", "id", "--cursor", "-1"], ["--telemetry", "id", "--episode", "-1"],
    ["--archives", "id", "--task-type", "learning"], ["--playback", "/model", "--mode", "headless"],
    ["--playback", "/model", "--segment-coverage-target", "0.9"], ["--region-check", "/model", "--stage", "train"],
    ["--region-check", "/model", "--region-dynamic-check", "/model"],
    ["--cpu-compatibility", "/model", "--region-check", "/model"],
])
def test_result_option_mistakes_fail_before_any_manager_or_submission(monkeypatch, arguments):
    monkeypatch.setattr(cli, "FlightTasks", lambda *a, **k: pytest.fail("Invalid operation constructed a manager"))
    with pytest.raises(ValueError):
        cli.execute_cli(arguments)
