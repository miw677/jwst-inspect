"""Managed task IDs, classified outputs and legacy lookup without native GPU work."""
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous.evaluation.recorder import atomic_json
from interface import cli_runtime as cli, task_storage
from interface.dashboard.dashboard_flights import FlightTasks
from interface.dashboard.dashboard_learning import LearningTasks
from interface.task_storage import TaskStorage


def test_minute_ids_retry_collisions_without_overwriting(tmp_path, monkeypatch):
    """Two starts in the same minute remain distinct even when their first random suffix collides."""
    monkeypatch.setattr(task_storage, "datetime", SimpleNamespace(
        now=lambda timezone: datetime(2026, 10, 1, 21, 30, 59, tzinfo=timezone)))
    suffixes = iter([4827, 4827, 6193])
    monkeypatch.setattr(task_storage.secrets, "randbelow", lambda _: next(suffixes))
    store = TaskStorage(tmp_path / "cli", layout="cli")
    assert not store.root.exists()
    first, folder = store.create("learning", "bc_train")
    (folder / "marker.txt").write_text("keep")
    second, other = store.create("learning", "bc_train")
    assert first == "20261001_2130_bc_train_4827"
    assert second == "20261001_2130_bc_train_6193"
    assert folder.parent == other.parent == store.root / "headless/bc"
    assert (folder / "marker.txt").read_text() == "keep"


@pytest.mark.parametrize("policy", ["scripted", "bc", "ppo"])
@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_classified_and_flat_layouts_share_id_lookup(tmp_path, policy, mode):
    """A reader of the same root can locate either launch layout by ID without knowing the mode."""
    cli_store = TaskStorage(tmp_path, layout="cli")
    dashboard = TaskStorage(tmp_path)
    task_id, folder = cli_store.create("flight", f"{policy}_{mode}")
    atomic_json(folder / "comparison.json", {"id": task_id})
    assert folder == tmp_path / mode / policy / task_id
    assert dashboard.directory(task_id, "flight") == folder
    assert list(dashboard.records("flight")) == [folder / "comparison.json"]
    flat_id, flat = dashboard.create("flight", f"{policy}_{mode}")
    assert flat == tmp_path / flat_id
    assert cli_store.directory(flat_id, "flight") == flat


def test_legacy_records_and_artifact_registries_remain_readable(tmp_path):
    """Old IDs, absolute artifact paths and both registry locations survive the new layout."""
    store = TaskStorage(tmp_path, layout="cli")
    flight_id, learning_id = "a" * 32, "b" * 32
    atomic_json(tmp_path / flight_id / "comparison.json", {"id": flight_id})
    atomic_json(tmp_path / "learning" / learning_id / "request.json", {"id": learning_id, "created_at": 5})
    new_id, folder = store.create("learning", "bc_pipeline")
    atomic_json(folder / "request.json", {"id": new_id, "created_at": 2})
    assert store.directory(flight_id, "flight") == tmp_path / flight_id
    assert store.directory(learning_id, "learning") == tmp_path / "learning" / learning_id
    assert len(list(store.records("learning"))) == 2
    assert [item["id"] for item in cli._learning_history(tmp_path)] == [learning_id, new_id]
    assert store.artifact_registries() == [tmp_path / "learning/artifacts.json", tmp_path / "headless/bc/artifacts.json"]


@pytest.mark.parametrize("value", ["../outside", "/absolute", "a" * 31, "20261001_2130_bc_train_4827/other", None])
def test_invalid_ids_cannot_escape_task_root(tmp_path, value):
    with pytest.raises(ValueError):
        TaskStorage(tmp_path).directory(value, "learning")


def test_duplicate_copies_are_not_arbitrarily_controlled(tmp_path):
    store = TaskStorage(tmp_path, layout="cli")
    task_id, folder = store.create("flight", "scripted_headless")
    (tmp_path / task_id).mkdir()
    with pytest.raises(ValueError, match="Ambiguous"):
        store.directory(task_id, "flight")


def test_classified_path_rejects_symlink_parent(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "cli"
    root.mkdir()
    try:
        (root / "headless").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symbolic links is unavailable")
    with pytest.raises(ValueError, match="link"):
        TaskStorage(root, layout="cli").create("flight", "scripted_headless")
    assert not list(outside.iterdir())


@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_cli_submission_control_and_outputs_follow_classified_layout(manager, tmp_path, monkeypatch, capsys, mode):
    """Exercise real CLI managers and their scheduler arguments, with only Slurm transport replaced."""
    root = tmp_path / "cli"
    created = []

    def factory(path, **kwargs):
        instance = FlightTasks(path, execute=manager.execute, **kwargs)
        monkeypatch.setattr(instance.backend, "capabilities", lambda: {"slurm": True})
        monkeypatch.setattr(instance.backend, "enable_existing_allocation", lambda: None)
        monkeypatch.setattr(instance.backend, "query_job", lambda _: "PENDING")
        created.append(instance)
        return instance

    monkeypatch.setattr(cli, "FlightTasks", factory)
    assert cli.execute_cli(["--mode", mode, "--output", str(root), "--group2-factory-root", str(tmp_path)]) == 0
    capsys.readouterr()
    task = created[0].list()[0]
    folder = root / mode / "scripted" / task["id"]
    assert Path(task["directory"]) == folder and (folder / "comparison.json").is_file()
    assert not (root / "learning").exists() and not (root / "headless/bc").exists()
    command, options = next(call for call in manager.calls if call[0][0] == "sbatch")
    assert Path(options["env"]["OUT_DIR"]) == folder / "metrics"
    assert Path(options["env"]["GROUP2_STORAGE_ROOT"]) == folder / "group2_capture"
    assert Path(options["env"]["GROUP2_RETENTION_ROOT"]) == folder.parent
    assert "--partition=" + ("interactive" if mode == "webrtc" else "batch") in command
    assert cli.execute_cli(["--output", str(root), "--status", task["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["directory"] == str(folder)
    assert cli.execute_cli(["--output", str(root), "--command", "stop", "--run-id", task["id"]]) == 0
    assert len([call for call in manager.calls if call[0][0] == "sbatch"]) == 1


@pytest.mark.parametrize("pipeline", [False, True])
def test_learning_submit_and_registry_use_headless_bc(manager, monkeypatch, capsys, pipeline):
    manager.storage = TaskStorage(manager.root, layout="cli")
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    learning = LearningTasks(manager)
    item = learning.start({"stage": "optimize", "run_all": pipeline,
                           "settings": {"wall_time_override": True, "wall_minutes": 60}})
    folder = manager.root / "headless/bc" / item["id"]
    assert ("_bc_pipeline_" if pipeline else "_bc_optimize_") in item["id"]
    assert item["directory"] == str(folder)
    assert (folder / "request.json").is_file() and not (manager.root / "learning").exists()
    assert not any((folder / stage).exists() for stage in ("collect", "train", "validate"))
    assert learning.overview()["tasks"][0]["id"] == item["id"]
    assert cli._learning_history(manager.root)[0]["id"] == item["id"]
    argv, options = next(call for call in manager.calls if call[0][0] == "sbatch")
    assert Path(options["env"]["BC_WORKFLOW_REQUEST"]) == folder / "request.json"
    monkeypatch.setattr(cli, "FlightTasks", lambda _, **kwargs: manager)
    assert cli.execute_cli(["--output", str(manager.root), "--status", item["id"], "--task-type", "learning"]) == 0
    assert json.loads(capsys.readouterr().out)["directory"] == str(folder)


def test_active_flight_blocks_other_cli_categories(manager, monkeypatch):
    """Directory classification must not bypass the common root's active-task protection."""
    manager.storage = TaskStorage(manager.root, layout="cli")
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    manager.start({"stream": False, "capture": {"enabled": False}})
    with pytest.raises(ValueError, match="Finish the current run"):
        manager.start({"stream": True, "capture": {"enabled": False}})
    with pytest.raises(ValueError, match="Stop the active flight"):
        LearningTasks(manager).start({"stage": "optimize"})
    assert len([call for call in manager.calls if call[0][0] == "sbatch"]) == 1


def test_default_roots_and_old_dashboard_status_fallback(tmp_path, monkeypatch, capsys):
    """Old default-root task commands still work, without creating the new default CLI directory."""
    root = tmp_path / "cli"
    old_root = tmp_path / "jwst_dashboard"
    monkeypatch.setenv("JWST_CLI_ROOT", str(root))
    monkeypatch.setenv("JWST_DASHBOARD_ROOT", str(old_root))
    assert cli.default_cli_output_root() == str(root)
    legacy_id = "c" * 32
    atomic_json(old_root / legacy_id / "comparison.json", {"id": legacy_id, "created_at": 1, "children": []})
    assert cli.execute_cli(["--status", legacy_id]) == 0
    assert json.loads(capsys.readouterr().out)["directory"] == str(old_root / legacy_id)
    assert not root.exists()
    monkeypatch.delenv("JWST_CLI_ROOT")
    if cli.sys.platform == "linux":
        assert cli.default_cli_output_root() == f"/data/scratch/{cli.current_user()}/cli"
    else:
        assert Path(cli.default_cli_output_root()) == Path(cli.__file__).resolve().parents[1] / "output/cli"
