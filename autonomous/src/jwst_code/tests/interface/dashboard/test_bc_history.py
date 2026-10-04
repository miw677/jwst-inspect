"""Read both output layouts without copying results, mixing IDs or starting workers."""
from pathlib import Path
import pytest
from autonomous.evaluation.artifact_io import atomic_json
from interface.learning_tasks import LearningTasks, artifact_reference
from interface.learning_requests import SETTINGS
from interface.task_storage import TaskStorage


def record(store, task_id, stage, *, state="completed", created=1):
    folder = store.directory(task_id, "learning")
    folder.mkdir(parents=True)
    atomic_json(folder / "request.json", {"id": task_id, "created_at": created, "stages": [stage],
        "state": state, "settings": dict(SETTINGS), "inputs": {}, "job_id": None,
        "entrypoint": store.layout, "storage_layout": store.layout, "storage_root": str(store.root)})
    atomic_json(folder / "progress.json", {"state": state, "stage": stage,
        "completed_stages": [stage] if state == "completed" else []})
    (folder / "worker.log").write_text(str(store.root), encoding="utf-8")
    return folder


def test_bc_delivery_history_uses_selected_registered_output_root(manager, tmp_path):
    task_id = '20261003_1200_bc_dagger_1234'
    cli = TaskStorage(tmp_path / 'cli', layout='cli')
    record(manager.storage, task_id, 'dagger')
    record(cli, task_id, 'dagger', created=2)
    package = cli.handoff_root(task_id) / 'dagger/round_01/flights'
    atomic_json(package / 'manifest.json', {'package_schema': 'group3-u2-native-package-v1',
                'status': 'running', 'finalized': False})
    tasks = LearningTasks(manager, history_roots=[cli.root]).overview()['tasks']
    assert tasks[0]['source'] == 'CLI'
    assert tasks[0]['handoff_packages'][0]['path'] == str(package)
    assert tasks[0]['handoff_packages'][0]['stage'] == 'dagger'
    assert tasks[1]['handoff_packages'] == []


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


def test_published_and_legacy_models_keep_stage_and_validation_status(manager, tmp_path):
    """A trained checkpoint is discoverable but never promoted to flight-qualified by its loss."""
    source = tmp_path / "legacy-model"
    atomic_json(source / "bc_run_config.json", {"controller": "bc"})
    atomic_json(source / "training_report.json", {"best_validation_mse": .00001, "hidden_sizes": [128, 128]})
    (source / "policy.pt").write_bytes(b"metadata fixture; never loaded")
    learning = LearningTasks(manager, history_roots=[])
    legacy = learning.register("model", source)
    task_id = "20261003_1200_bc_pipeline_1234"
    trained = manager.storage.publish_model(source, stage="train", task_id=task_id)
    refined = manager.storage.publish_model(source, stage="dagger", task_id=task_id)
    final = manager.storage.publish_model(source, stage="validate", task_id=task_id)
    atomic_json(tmp_path / "comparison.json", {"qualified": True})
    manager.storage.record_model_validation(final, tmp_path / "comparison.json", True)
    folder = record(manager.storage, task_id, "validate")
    refs = {name: {"model": artifact_reference("model", path)}
            for name, path in (("train", trained), ("dagger", refined), ("validate", final))}
    atomic_json(folder / "progress.json", {"state": "completed", "stage": "validate",
        "stages": ["train", "dagger", "validate"], "completed_stages": ["train", "dagger", "validate"],
        "artifacts": refs["validate"], "stage_artifacts": refs})
    overview = learning.overview()
    assert overview["history_errors"] == []
    models = {ref["path"]: ref for ref in overview["artifacts"] if ref["kind"] == "model"}
    assert len(models) == 4
    assert (models[str(trained)]["source_kind"], models[str(trained)]["validation_status"]) == ("train", "unvalidated")
    assert (models[str(refined)]["source_kind"], models[str(refined)]["validation_status"]) == ("dagger", "unvalidated")
    assert models[str(final)]["validation_status"] == "qualified"
    assert models[legacy["path"]]["validation_status"] == "unvalidated"
    task = overview["tasks"][0]
    assert task["stage_artifacts"] == refs
    assert task["training_summary"]["path"] == str(trained)
    assert task["training_summary"]["status"] == "saved_model"


def test_dagger_progress_reads_only_current_collection_round(manager):
    """DAgger reports its own live flights and stops counting them once retraining begins."""
    folder = record(manager.storage, "20261003_1200_bc_dagger_1234", "dagger", state="running")
    progress = {"state": "running", "phase": "collecting", "round": 2, "rounds": 3,
                "round_results": [{"round": 1, "new_samples": 125}]}
    atomic_json(folder / "dagger/dagger_progress.json", progress)
    batch = folder / "dagger/round_02/flights"
    atomic_json(batch / "experiment.json", {"scenarios": [{"name": "combined_2", "base_steps": 12000}]})
    atomic_json(batch / "metrics/status.json", {"state": "running", "latest": {
        "episode_id": 1, "step": 123, "phase": "hover"}, "summaries": []})
    learning = LearningTasks(manager, history_roots=[])
    task = learning.get(folder.name)
    assert task["dagger_progress"] == progress
    assert task["flight_activity"]["label"].startswith("DAgger round 2")
    assert task["flight_activity"]["cases"][0]["step"] == 123
    atomic_json(folder / "dagger/dagger_progress.json", {**progress, "phase": "training"})
    assert learning.get(folder.name)["flight_activity"] is None
