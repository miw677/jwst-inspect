"""Read both output layouts without copying results, mixing IDs or starting workers."""
from pathlib import Path
import pytest
from autonomous.evaluation.recorder import atomic_json
from interface.dashboard.dashboard_learning import LearningTasks, SETTINGS
from interface.task_storage import TaskStorage


def record(store, task_id, stage, *, state="completed", created=1):
    folder = store.directory(task_id, "learning")
    folder.mkdir(parents=True)
    atomic_json(folder / "request.json", {"id": task_id, "created_at": created, "stages": [stage],
        "state": state, "settings": dict(SETTINGS), "inputs": {}, "job_id": None})
    atomic_json(folder / "progress.json", {"state": state, "stage": stage,
        "completed_stages": [stage] if state == "completed" else []})
    (folder / "worker.log").write_text(str(store.root), encoding="utf-8")
    return folder


def test_two_roots_and_colliding_ids_keep_paths_and_logs_separate(manager, tmp_path):
    cli = TaskStorage(tmp_path / "cli", layout="cli")
    task_id = "20261001_1200_bc_train_1234"
    first = record(manager.storage, task_id, "train")
    second = record(cli, task_id, "train", created=2)
    learning = LearningTasks(manager, history_roots=[cli.root])
    before = {p: p.read_bytes() for root in (first, second) for p in root.rglob('*') if p.is_file()}
    overview = learning.overview()
    tasks = overview["tasks"]
    assert len(tasks) == 2 and {t["source"] for t in tasks} == {"CLI", "Dashboard"}
    assert len({t["history_id"] for t in tasks}) == 2
    for task in tasks:
        assert learning.get(task["history_id"])["folder"] == task["folder"]
        assert str(Path(task["folder"]).parents[2] if task["source"] == "CLI" else manager.root) in learning.log_tail(task["history_id"])["text"]
    assert all(p.read_bytes() == data for p, data in before.items())
    assert not any(command[0] in ("sbatch", "scancel") for command, _ in manager.calls)
    with pytest.raises(ValueError, match="Unknown learning history root"):
        learning.log_tail("unregistered:" + task_id)


def test_custom_root_is_explicit_and_broken_history_keeps_catalog(manager, tmp_path):
    extra = TaskStorage(tmp_path / "custom", layout="cli")
    folder = record(extra, "20261001_1200_bc_optimize_1234", "optimize")
    assert not LearningTasks(manager, history_roots=[]).overview()["tasks"]
    (folder / "request.json").write_text('{broken', encoding="utf-8")
    result = LearningTasks(manager, history_roots=[extra.root]).overview()
    assert result["history_errors"]
    assert len(result["search_catalog"]["control"]["jwst"]) == 14


def test_rejected_development_comparison_is_retained(manager):
    folder = record(manager.storage, "20261001_1200_bc_validate_1234", "validate", state="failed")
    atomic_json(folder / "validate/candidate_selection.json", {"state": "rejected", "candidates": [{"index": 0}]})
    comparison = {"qualified": False, "scenarios": [], "reports": {}, "curves": {}}
    atomic_json(folder / "validate/candidate_0000/flight/comparison.json", comparison)
    task = LearningTasks(manager, history_roots=[]).get(folder.name)
    assert task["validate_progress"] is None
    assert task["development_comparisons"] == [{"index": 0, "comparison": comparison}]
    assert task["state"] == "failed"
