"""Interrupted numerical training must match continuous epochs and never accept a different experiment."""
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from autonomous.behavior_cloning.bc_model import load_checkpoint
from autonomous.behavior_cloning.p3_train import (
    PreparedTrainingData, evaluate_actions, phase_sampling_weights, train_candidate,
)
from autonomous.behavior_cloning.training_checkpoint import (
    TrainingInterrupted, load_training_checkpoint,
)
from autonomous.behavior_cloning.workflow_checkpoint import run_lock
from tests.autonomous.behavior_cloning.fixtures import fixture_dataset


@pytest.mark.parametrize("damaged", [False, True])
def test_recorded_automl_cannot_create_a_replacement_study(tmp_path, monkeypatch, damaged):
    from autonomous.behavior_cloning import p3_automl_search
    from autonomous.evaluation.artifact_io import atomic_json

    fixture_dataset(tmp_path / "data", episodes=6)
    output = tmp_path / "search"
    atomic_json(output / "automl_search.json", {"state": "interrupted", "trials": []})
    if damaged:
        (output / "training.sqlite3").write_bytes(b"damaged database")
    monkeypatch.setattr(p3_automl_search.require_optuna(), "create_study",
                        lambda *args, **kwargs: pytest.fail("recovery attempted to replace the original study"))
    with pytest.raises(ValueError, match="study database"):
        p3_automl_search.tune_bc(tmp_path / "data", output, resume=True, trials=1, shortlist=1, device="cpu")


@pytest.mark.parametrize("replacement", ["other_name", "other_fingerprint", "missing_trial", "changed_parameters", None])
def test_readonly_study_validation_checks_original_search_identity(tmp_path, replacement):
    from autonomous.behavior_cloning.p3_automl_search import require_training_study
    from autonomous.behavior_cloning.automl_settings import require_optuna
    from autonomous.behavior_cloning.workflow_checkpoint import file_hash
    from autonomous.evaluation.artifact_io import atomic_json

    optuna = require_optuna()
    database = tmp_path / "training.sqlite3"
    storage = optuna.storages.RDBStorage("sqlite:///" + database.as_posix())
    study = optuna.create_study(study_name="other" if replacement == "other_name" else "bc-training", storage=storage)
    study.set_user_attr("fingerprint", "other" if replacement == "other_fingerprint" else "original")
    if replacement != "missing_trial":
        trial = study.ask()
        trial.suggest_int("fixture_parameter", 2, 2)
    atomic_json(tmp_path / "automl_search.json", {"fingerprint": "original", "trials": [{
        "index": 0, "number": 0, "parameters": {"fixture_parameter": 1 if replacement == "changed_parameters" else 2},
        "state": "interrupted"}]})
    storage.remove_session()
    storage.engine.dispose()
    before = file_hash(database)
    if replacement is None:
        require_training_study(tmp_path, verify=True)
    else:
        with pytest.raises(ValueError, match="original AutoML"):
            require_training_study(tmp_path, verify=True)
    assert file_hash(database) == before


def test_training_memory_budget_respects_award_and_actual_workers():
    from gpu.gpu_limits import awarded_memory_bytes

    gib = 1024 ** 3
    assert awarded_memory_bytes(96 * gib, workers=2, environ={"JWST_GPU_MEM_BUDGET_GB": "18"}) == 9 * gib
    assert awarded_memory_bytes(96 * gib, workers=3, environ={"JWST_GPU_MEM_BUDGET_GB": "18",
                                                           "JWST_GPU_MEM_FRACTION": ".125"}) == 4 * gib
    with pytest.raises(ValueError, match="memory setting"):
        awarded_memory_bytes(96 * gib, environ={"JWST_GPU_MEM_FRACTION": "nan"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_auto_residency_obeys_injected_award_despite_free_card_memory(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    supply = PreparedTrainingData(tmp_path / "data", 7).device_data("cuda:0", "auto", memory_budget_bytes=1024)
    assert supply.residency == "cpu" and not supply.resident


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_normalization_is_identical_across_resident_and_pinned_data(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 7)
    statistics = [data.device_data("cuda:0", mode).normalization() for mode in ("cuda", "cpu")]
    assert all(torch.equal(first, second) for first, second in zip(*statistics))
    assert all(value.device.type == "cpu" for value in statistics[0])


@pytest.mark.parametrize("balance_phases", [False, True])
def test_resume_matches_continuous_weights_optimizer_and_sampling(tmp_path, balance_phases):
    torch.set_num_threads(2)
    fixture_dataset(tmp_path / "data", episodes=8)
    options = dict(epochs=5, patience=9, hidden_sizes=(16,), seed=71, batch_size=13,
                   balance_phases=balance_phases, evaluate_test=False)
    uninterrupted = train_candidate(tmp_path / "data", tmp_path / "continuous", **options)

    def interrupt(epoch, metrics):
        if epoch == 2:
            raise TrainingInterrupted("fixture shutdown after committed epoch")

    with pytest.raises(TrainingInterrupted):
        train_candidate(tmp_path / "data", tmp_path / "resumed", on_epoch=interrupt, **options)
    saved = load_training_checkpoint(tmp_path / "resumed")
    assert saved["epoch"] == 2 and saved["optimizer"]["state"]
    random.random()
    np.random.rand(30)
    torch.rand(30)
    resumed = train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True, **options)
    assert resumed["history"] == uninterrupted["history"]
    first, second = (load_training_checkpoint(tmp_path / name) for name in ("continuous", "resumed"))
    for name in first["model"]:
        assert torch.equal(first["model"][name], second["model"][name])
    for index, moments in first["optimizer"]["state"].items():
        for name, value in moments.items():
            assert torch.equal(value, second["optimizer"]["state"][index][name])
    assert torch.equal(first["rng"]["sampler"], second["rng"]["sampler"])
    assert len(list((tmp_path / "resumed/checkpoints").glob("epoch_*.pt"))) <= 3
    assert load_checkpoint(tmp_path / "resumed/policy.pt")[1]["best_epoch"] == uninterrupted["best_epoch"]


@pytest.mark.parametrize("changed_sidecar", [False, True])
def test_finalization_resumes_after_training_sidecar_commits(tmp_path, monkeypatch, changed_sidecar):
    from autonomous.behavior_cloning import p3_train

    torch.set_num_threads(2)
    fixture_dataset(tmp_path / "data", episodes=6)
    output = tmp_path / "model"
    options = dict(epochs=2, patience=5, seed=19, hidden_sizes=(8,), evaluate_test=False)
    original_json = p3_train.atomic_json

    def fail_report(path, value, **kwargs):
        if path.name == "training_report.json":
            raise OSError("interrupted after training sidecar publication")
        return original_json(path, value, **kwargs)

    monkeypatch.setattr(p3_train, "atomic_json", fail_report)
    with pytest.raises(OSError, match="after training sidecar"):
        train_candidate(tmp_path / "data", output, **options)
    sidecar = output / "training_env.json"
    recorded = json.loads(sidecar.read_text())
    assert load_training_checkpoint(output)["epoch"] == 2
    assert not (output / "training_report.json").exists()
    policy = (output / "policy.pt").read_bytes()
    if changed_sidecar:
        sidecar.write_text(json.dumps({**recorded, "scene": "different-scene"}))
    sidecar_bytes = sidecar.read_bytes()
    monkeypatch.setattr(p3_train, "atomic_json", original_json)
    if changed_sidecar:
        with pytest.raises(ValueError, match="training environment differs"):
            train_candidate(tmp_path / "data", output, resume=True, **options)
        assert (output / "policy.pt").read_bytes() == policy
        assert not (output / "training_report.json").exists()
    else:
        report = train_candidate(tmp_path / "data", output, resume=True, **options)
        assert len(report["history"]) == 2
        assert report["training_env"] == recorded
        assert load_checkpoint(output / "policy.pt")[1]["training_env"] == recorded
    assert sidecar.read_bytes() == sidecar_bytes


def test_checkpoint_fallback_identity_and_explicit_continuation(tmp_path):
    torch.set_num_threads(2)
    fixture_dataset(tmp_path / "data", episodes=6)
    output = tmp_path / "model"
    options = dict(epochs=3, patience=5, seed=19, hidden_sizes=(8,), evaluate_test=False)
    expected = train_candidate(tmp_path / "data", output, **options)
    with pytest.raises(FileExistsError, match="resume"):
        train_candidate(tmp_path / "data", output, **options)
    with pytest.raises(ValueError, match="identity changed"):
        train_candidate(tmp_path / "data", output, resume=True, **{**options, "learning_rate": .02})
    index = json.loads((output / "checkpoints/index.json").read_text())
    (output / "checkpoints" / index["latest"]["file"]).write_bytes(b"interrupted/corrupted generation")
    with pytest.warns(RuntimeWarning, match="previous complete epoch"):
        restored = train_candidate(tmp_path / "data", output, resume=True, **options)
    assert restored["history"] == expected["history"]
    continued = train_candidate(tmp_path / "data", tmp_path / "continued", continue_from=output,
                                 **{**options, "epochs": 1, "learning_rate": .02})
    assert continued["continuation_parent"]["optimizer"] == "reset"
    assert len(continued["history"]) == 1


def test_failed_index_commit_preserves_previous_generation(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import training_checkpoint as checkpoint

    torch.set_num_threads(2)
    fixture_dataset(tmp_path / "data", episodes=6)
    original = checkpoint.atomic_json

    def fail_publish(path, value, **kwargs):
        if path.name == "index.json" and value["latest"]["epoch"] == 2:
            raise OSError("disk unavailable before commit")
        return original(path, value, **kwargs)

    monkeypatch.setattr(checkpoint, "atomic_json", fail_publish)
    options = dict(epochs=3, patience=9, seed=9, hidden_sizes=(8,), evaluate_test=False)
    with pytest.raises(OSError, match="before commit"):
        train_candidate(tmp_path / "data", tmp_path / "model", **options)
    assert load_training_checkpoint(tmp_path / "model")["epoch"] == 1
    monkeypatch.setattr(checkpoint, "atomic_json", original)
    result = train_candidate(tmp_path / "data", tmp_path / "model", resume=True, **options)
    assert len(result["history"]) == 3


@pytest.mark.parametrize("continuation", [False, True])
def test_first_epoch_file_before_index_replays_recorded_initialization(tmp_path, monkeypatch, continuation):
    from autonomous.behavior_cloning import training_checkpoint as checkpoint

    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=2, patience=5, seed=31, hidden_sizes=(8,), evaluate_test=False)
    if continuation:
        train_candidate(tmp_path / "data", tmp_path / "parent", **{**options, "seed": 17})
        options["continue_from"] = tmp_path / "parent"
    expected = train_candidate(tmp_path / "data", tmp_path / "continuous", **options)
    original = checkpoint.atomic_json

    def interrupt_initial_index(path, value, **kwargs):
        if path.name == "index.json" and value["latest"]["epoch"] == 0:
            raise OSError("killed before initial index publication")
        return original(path, value, **kwargs)

    monkeypatch.setattr(checkpoint, "atomic_json", interrupt_initial_index)
    with pytest.raises(OSError, match="initial index"):
        train_candidate(tmp_path / "data", tmp_path / "resumed", **options)
    assert list((tmp_path / "resumed/checkpoints").glob("epoch_000000_*.pt"))
    assert (tmp_path / "resumed/checkpoints/initialization.json").is_file()
    preview = checkpoint.inspect_training_recovery(tmp_path / "resumed", verify=True)
    assert preview["selected"] == "initialization" and preview["saved_epoch"] is None
    assert preview["saved_at"] > 0
    monkeypatch.setattr(checkpoint, "atomic_json", original)
    random.random()
    np.random.rand(5)
    torch.rand(5)
    # The persisted parent is sufficient, even when resume does not repeat the warm-start argument.
    resumed_options = {key: value for key, value in options.items() if key != "continue_from"}
    actual = train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True, **resumed_options)
    assert actual["history"] == expected["history"]
    if continuation:
        assert actual["continuation_parent"] == expected["continuation_parent"]
    first, second = (load_training_checkpoint(tmp_path / name) for name in ("continuous", "resumed"))
    assert all(torch.equal(first["model"][key], second["model"][key]) for key in first["model"])
    assert torch.equal(first["rng"]["torch"], second["rng"]["torch"])
    assert first["rng"]["python"] == second["rng"]["python"]
    assert first["rng"]["numpy"] == second["rng"]["numpy"]


def test_preinitialization_continuation_checks_submitted_hash_and_reuses_parent(tmp_path):
    from autonomous.behavior_cloning.p3_train import validate_continuation

    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=1, patience=5, seed=31, hidden_sizes=(8,), evaluate_test=False)
    train_candidate(tmp_path / "data", tmp_path / "parent", **options)
    data = PreparedTrainingData(tmp_path / "data", 31)
    parent = validate_continuation(tmp_path / "parent", (8,), data.manifest["contract_hash"])
    (tmp_path / "resumed").mkdir()  # Worker died during dataset setup, before any numerical checkpoint.
    actual = train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True,
        continue_from=parent["path"], continue_from_sha256=parent["sha256"], **options)
    assert actual["continuation_parent"] == parent
    with pytest.raises(ValueError, match="since submission"):
        train_candidate(tmp_path / "data", tmp_path / "changed", continue_from=parent["path"],
                        continue_from_sha256="0" * 64, **options)
    with pytest.raises(ValueError, match="architecture"):
        validate_continuation(tmp_path / "parent", (16,), data.manifest["contract_hash"])


@pytest.mark.parametrize("parent_format", ["policy", "recovery"])
@pytest.mark.parametrize("corruption", ["missing", "wrong_shape"])
def test_continuation_preflight_strictly_checks_parent_weights(tmp_path, parent_format, corruption):
    from autonomous.behavior_cloning.p3_train import validate_continuation
    from autonomous.behavior_cloning.training_checkpoint import save_training_checkpoint

    fixture_dataset(tmp_path / "data", episodes=6)
    parent = tmp_path / "parent"
    train_candidate(tmp_path / "data", parent, epochs=1, patience=5, seed=31,
                    hidden_sizes=(8,), evaluate_test=False)
    data = PreparedTrainingData(tmp_path / "data", 31)
    if parent_format == "policy":
        source = parent / "policy.pt"
        payload = torch.load(source, map_location="cpu", weights_only=True)
        weights = payload["state_dict"]
    else:
        source = parent
        payload = load_training_checkpoint(parent)
        weights = payload["best_model"]
    if corruption == "missing":
        del weights["force.0.weight"]
    else:
        weights["force.0.weight"] = weights["force.0.weight"][:1]
    if parent_format == "policy":
        torch.save(payload, source)
    else:
        save_training_checkpoint(parent, payload)
    random_state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="Continuation checkpoint weights are incompatible"):
        validate_continuation(source, (8,), data.manifest["contract_hash"])
    assert torch.equal(torch.get_rng_state(), random_state)


@pytest.mark.parametrize("parent_format", ["policy", "recovery"])
def test_continuation_from_a_frame_v2_parent_is_refused_before_loading_weights(tmp_path, parent_format):
    """A frame-v2 (jwst-bc-state-error-v2) policy flies on, but its narrower normalization cannot warm-start a
    frame v3 network."""
    from autonomous.behavior_cloning import bc_model
    from autonomous.behavior_cloning.p3_train import validate_continuation
    from autonomous.behavior_cloning.training_checkpoint import save_training_checkpoint

    fixture_dataset(tmp_path / "data", episodes=6)
    parent = tmp_path / "parent"
    train_candidate(tmp_path / "data", parent, epochs=1, patience=5, seed=31, hidden_sizes=(8,), evaluate_test=False)
    data = PreparedTrainingData(tmp_path / "data", 31)
    older = bc_model.BCNetwork((8,), bc_model.FEATURE_SCHEMA_V2).state_dict()
    if parent_format == "policy":
        source = parent / "policy.pt"
        payload = torch.load(source, map_location="cpu", weights_only=True)
        payload.update(feature_schema=bc_model.FEATURE_SCHEMA_V2, frame_size=53, state_dict=older)
        torch.save(payload, source)
        assert bc_model.read_checkpoint(source)["frame_size"] == 53
    else:
        source = parent
        payload = load_training_checkpoint(parent)
        payload["best_model"] = older
        save_training_checkpoint(parent, payload)
    with pytest.raises(ValueError, match="feature frame"):
        validate_continuation(source, (8,), data.manifest["contract_hash"])


def test_committed_continuation_resume_does_not_require_live_parent_files(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=1, patience=5, seed=31, hidden_sizes=(8,), evaluate_test=False)
    train_candidate(tmp_path / "data", tmp_path / "parent", **options)
    with pytest.raises(TrainingInterrupted):
        train_candidate(tmp_path / "data", tmp_path / "resumed", continue_from=tmp_path / "parent",
                        stop_requested=lambda: True, **options)
    saved_parent = load_training_checkpoint(tmp_path / "resumed")["parent"]
    (tmp_path / "parent/checkpoints/index.json").unlink()
    actual = train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True,
        continue_from=tmp_path / "parent", continue_from_sha256=saved_parent["sha256"], **options)
    assert actual["continuation_parent"] == saved_parent


def test_resume_reuses_normalization_and_rejects_corrupt_committed_index(tmp_path, monkeypatch):
    from autonomous.behavior_cloning.training_data import DeviceTrainingData

    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=2, patience=5, seed=31, hidden_sizes=(8,), evaluate_test=False)
    with pytest.raises(TrainingInterrupted):
        train_candidate(tmp_path / "data", tmp_path / "resumed", stop_requested=lambda: True, **options)
    normalize = DeviceTrainingData.normalization

    def require_saved_statistics(self, saved=None):
        assert saved is not None
        return normalize(self, saved)

    monkeypatch.setattr(DeviceTrainingData, "normalization", require_saved_statistics)
    actual = train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True, **options)
    assert actual["training_numerical_settings"]["normalization"] == "cpu-float32-population-v1"
    (tmp_path / "resumed/checkpoints/index.json").write_text('{"schema": "damaged"}')
    with pytest.raises(ValueError, match="incompatible BC training checkpoint index"):
        train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True, **options)


def test_stop_before_first_epoch_is_resumable_and_writers_are_exclusive(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=1, hidden_sizes=(8,), evaluate_test=False)
    with pytest.raises(TrainingInterrupted):
        train_candidate(tmp_path / "data", tmp_path / "model", stop_requested=lambda: True, **options)
    assert load_training_checkpoint(tmp_path / "model")["epoch"] == 0
    with run_lock(tmp_path / "model", name="training.lock"):
        with pytest.raises(RuntimeError, match="Another worker owns"):
            train_candidate(tmp_path / "data", tmp_path / "model", resume=True, **options)
    result = train_candidate(tmp_path / "data", tmp_path / "model", resume=True, **options)
    assert len(result["history"]) == 1


def test_missing_index_never_silently_restarts_existing_training(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=1, hidden_sizes=(8,), evaluate_test=False)
    train_candidate(tmp_path / "data", tmp_path / "model", **options)
    (tmp_path / "model/checkpoints/index.json").unlink()
    with pytest.raises(ValueError, match="no committed index"):
        train_candidate(tmp_path / "data", tmp_path / "model", resume=True, **options)


def test_index_only_loader_retains_original_cpu_rng_consumption(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    features, actions, phases = PreparedTrainingData(tmp_path / "data", 5).tensors()["train"]
    for balanced in (False, True):
        generators = [torch.Generator().manual_seed(41) for _ in range(2)]
        old_data = TensorDataset(features, actions, torch.arange(len(features)))
        new_data = TensorDataset(torch.arange(len(features)))
        loaders = []
        for data, generator in zip((old_data, new_data), generators):
            weights = phase_sampling_weights(phases)
            sampler = WeightedRandomSampler(weights, len(weights), generator=generator) if balanced else None
            loaders.append(DataLoader(data, batch_size=13, sampler=sampler, shuffle=not balanced, generator=generator))
        for _ in range(3):
            old = torch.cat([batch[-1] for batch in loaders[0]])
            new = torch.cat([batch[0] for batch in loaders[1]])
            assert torch.equal(old, new) and torch.equal(generators[0].get_state(), generators[1].get_state())


def test_device_reduction_preserves_global_and_per_phase_denominators(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 5)
    rows = data.tensors()["validation"]
    from autonomous.behavior_cloning.bc_model import BCNetwork

    model = BCNetwork((8,))
    with torch.inference_mode():
        expected = (model(rows[0]) - rows[1]).square()
    actual = evaluate_actions(model, rows, device="cpu", batch_size=7)
    assert "scaled_mse" not in actual
    assert actual["mse"] == pytest.approx(float(expected.mean()), rel=1e-6)
    scale = torch.tensor([.2, .2, .2, .01, .02, .005])
    scaled = evaluate_actions(model, rows, device="cpu", batch_size=7, action_scale=scale)
    assert scaled["mse"] == pytest.approx(actual["mse"], rel=1e-6)
    assert scaled["scaled_mse"] == pytest.approx(float((expected / scale.square()).mean()), rel=1e-6)
    assert actual["force_mse"] == pytest.approx(float(expected[:, :3].mean()), rel=1e-6)
    assert actual["torque_mse"] == pytest.approx(float(expected[:, 3:].mean()), rel=1e-6)
    for phase, value in actual["phase_mse"].items():
        assert value == pytest.approx(float(expected[rows[2] == int(phase)].mean()), rel=1e-6)


def test_resume_honors_already_reached_early_stop(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_train

    fixture_dataset(tmp_path / "data", episodes=6)
    values = iter((1.0, .5, .6))
    monkeypatch.setattr(p3_train, "evaluate_actions",
                        lambda *args, **kwargs: {"scaled_mse": next(values)})

    def interrupt(epoch, metrics):
        if epoch == 3:
            raise TrainingInterrupted("shutdown after early-stop epoch commit")

    options = dict(epochs=10, patience=1, hidden_sizes=(8,), evaluate_test=False)
    with pytest.raises(TrainingInterrupted):
        train_candidate(tmp_path / "data", tmp_path / "model", on_epoch=interrupt, **options)
    # The exhausted validation iterator also ensures resume does not execute another epoch.
    report = train_candidate(tmp_path / "data", tmp_path / "model", resume=True, **options)
    assert len(report["history"]) == 3 and report["best_epoch"] == 2


def test_optuna_report_prune_boundary_replays_same_epoch(tmp_path):
    from autonomous.behavior_cloning.automl_settings import require_optuna
    from autonomous.behavior_cloning.p3_automl_search import train_search_candidate

    optuna = require_optuna()
    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 12)
    study = optuna.create_study()
    trial = study.ask()
    task = {"source": str(tmp_path / "data"), "directory": str(tmp_path / "model"),
            "dataset_sha256": data.manifest_sha256, "seed": 12, "index": 0, "device": "cpu",
            "epochs": 4, "patience": 9,
            "parameters": {"hidden_width": 8, "hidden_layers": 1,
                           "learning_rate": .001, "batch_size": 16, "weight_decay": 0.0}}

    def interrupted_prune():
        raise TrainingInterrupted("crash after report, before pruning decision")

    trial.should_prune = interrupted_prune
    with pytest.raises(TrainingInterrupted):
        train_search_candidate(task, training_data=data, trial=trial)
    assert list(trial._get_latest_trial().intermediate_values) == [1]
    assert load_training_checkpoint(tmp_path / "model")["epoch"] == 1
    trial.should_prune = lambda: True
    result = train_search_candidate({**task, "resume": True}, training_data=data, trial=trial)
    assert result == {"state": "pruned"}
    assert list(trial._get_latest_trial().intermediate_values) == [1]


def test_automl_resume_keeps_trial_directory_and_runs_only_missing_epochs(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_train, p3_automl_search

    fixture_dataset(tmp_path / "data", episodes=6)
    monkeypatch.setenv("JWST_GPU_WORKERS", "1")
    validations = []
    evaluate = p3_train.evaluate_actions

    def counted(*args, **kwargs):
        validations.append(True)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(p3_train, "evaluate_actions", counted)
    train = p3_automl_search.train_candidate

    def interrupted(*args, **kwargs):
        callback = kwargs["on_epoch"]

        def on_epoch(epoch, metrics):
            callback(epoch, metrics)
            if epoch == 2:
                raise TrainingInterrupted("fixture candidate interruption")

        kwargs["on_epoch"] = on_epoch
        return train(*args, **kwargs)

    monkeypatch.setattr(p3_automl_search, "train_candidate", interrupted)
    options = dict(trials=1, shortlist=1, epochs=4, patience=9, seed=17, device="cpu")
    with pytest.raises(TrainingInterrupted):
        p3_automl_search.tune_bc(tmp_path / "data", tmp_path / "search", **options)
    before = json.loads((tmp_path / "search/automl_search.json").read_text())
    monkeypatch.setattr(p3_automl_search, "train_candidate", train)
    after = p3_automl_search.tune_bc(tmp_path / "data", tmp_path / "search", resume=True, **options)
    assert len(validations) == 4
    assert after["trials"][0]["directory"] == before["trials"][0]["directory"]
    assert after["trials"][0]["number"] == before["trials"][0]["number"]
    assert len(after["trials"][0]["attempts"]) == 1


def test_managed_continuation_resume_preserves_parent_provenance_for_initial_replay(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_automl_search

    fixture_dataset(tmp_path / "data", episodes=6)
    output = tmp_path / "model"
    output.mkdir()
    arguments = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(p3_automl_search, "train_candidate", lambda *args, **kwargs: arguments.append(kwargs) or {})
    services = SimpleNamespace(verify_reference=lambda _: tmp_path / "data",
                               artifact_reference=lambda kind, path: {"kind": kind, "path": str(path)})
    options = {"training_automl": False, "training_space": {}, "epochs": 1, "patience": 2,
               "seed": 14, "resume": True, "continue_from": "original-parent-policy.pt"}
    p3_automl_search.run_training_search({"path": "dataset"}, options, output, services=services)
    assert arguments[0]["resume"] is True and arguments[0]["continue_from"] == "original-parent-policy.pt"


def test_completed_pruning_decision_cannot_change_after_resume(tmp_path):
    from autonomous.behavior_cloning.automl_settings import require_optuna
    from autonomous.behavior_cloning.p3_automl_search import train_search_candidate

    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 12)
    trial = require_optuna().create_study().ask()
    task = {"source": str(tmp_path / "data"), "directory": str(tmp_path / "model"),
            "dataset_sha256": data.manifest_sha256, "seed": 12, "index": 0, "device": "cpu",
            "epochs": 1, "patience": 9,
            "parameters": {"hidden_width": 8, "hidden_layers": 1,
                           "learning_rate": .001, "batch_size": 16, "weight_decay": 0.0}}
    trial.should_prune = lambda: False
    completed = train_search_candidate(task, training_data=data, trial=trial)
    assert completed["state"] == "completed"
    assert trial._get_latest_trial().user_attrs["bc_prune_epoch_1"] is False
    trial.should_prune = lambda: True
    resumed = train_search_candidate({**task, "resume": True}, training_data=data, trial=trial)
    assert resumed["state"] == "completed"


@pytest.mark.skipif(os.name == "nt", reason="POSIX worker signals are verified on workstation")
@pytest.mark.parametrize("signal_name", ["SIGUSR1", "SIGTERM"])
def test_automl_child_signal_commits_boundary_and_can_resume(tmp_path, signal_name):
    from autonomous.behavior_cloning.automl_settings import require_optuna
    from autonomous.behavior_cloning.p3_automl_search import train_search_candidate

    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 12)
    storage = "sqlite:///" + (tmp_path / "study.sqlite3").as_posix()
    study = require_optuna().create_study(study_name="bc-training", storage=storage)
    trial = study.ask()
    task = {"source": str(tmp_path / "data"), "directory": str(tmp_path / "model"),
            "dataset_sha256": data.manifest_sha256, "seed": 12, "index": 0, "device": "cpu",
            "epochs": 2, "patience": 9, "trials": 1, "trial_id": trial._trial_id, "storage": storage,
            "parameters": {"hidden_width": 8, "hidden_layers": 1,
                           "learning_rate": .001, "batch_size": 16, "weight_decay": 0.0}}
    task_path, ready = tmp_path / "task.json", tmp_path / "ready"
    task_path.write_text(json.dumps(task), encoding="utf-8")
    script = '''import json, sys, time
from pathlib import Path
import torch
from autonomous.behavior_cloning import p3_automl_search as search
from autonomous.behavior_cloning.training_checkpoint import TrainingInterrupted
torch.set_num_threads(2)
original = search.train_candidate
def train(*args, **kwargs):
    report = kwargs['on_epoch']
    def pause_at_committed_epoch(epoch, metrics):
        report(epoch, metrics)
        Path(sys.argv[2]).write_text(str(epoch))
        while not kwargs['stop_requested']():
            time.sleep(.01)
    kwargs['on_epoch'] = pause_at_committed_epoch
    return original(*args, **kwargs)
search.train_candidate = train
try:
    search.train_search_candidate(json.loads(Path(sys.argv[1]).read_text()))
except TrainingInterrupted:
    raise SystemExit(23)
raise SystemExit(99)
'''
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3]) + os.pathsep
                   + os.environ.get("PYTHONPATH", "")}
    process = subprocess.Popen([sys.executable, "-c", script, str(task_path), str(ready)], env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 45
        while not ready.is_file() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.05)
        assert ready.is_file(), "Numerical worker did not reach the committed epoch boundary"
        process.send_signal(getattr(signal, signal_name))
        output, _ = process.communicate(timeout=30)
        assert process.returncode == 23, output
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
    assert load_training_checkpoint(tmp_path / "model")["epoch"] == 1
    torch.set_num_threads(2)
    result = train_search_candidate({**task, "resume": True}, training_data=data, trial=trial)
    assert result["state"] == "completed"
    assert len(load_training_checkpoint(tmp_path / "model")["history"]) == 2


def test_failed_tell_cannot_publish_completed_candidate_receipt():
    from autonomous.behavior_cloning.p3_automl_search import finish_search_candidate

    def unavailable(*args, **kwargs):
        raise OSError("study commit unavailable")

    entry = {"state": "running"}
    with pytest.raises(OSError, match="study commit"):
        finish_search_candidate({"state": "completed", "validation_mse": .01}, entry, object(),
                                SimpleNamespace(tell=unavailable))
    assert entry == {"state": "running"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable; device residence needs native verification")
def test_cuda_resident_and_bounded_pinned_rows_match_cpu_sampling(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 7)
    tensors = data.tensors()
    indices = torch.tensor([3, 1, 4, 2, 0, 5])
    for mode in ("cuda", "cpu"):
        supply = data.device_data("cuda:0", mode)
        for _ in range(5):
            rows = supply.batch("train", indices)
            for expected, actual in zip(tensors["train"], rows):
                assert torch.equal(expected[indices], actual.cpu())
        assert supply.residency == mode
        assert len(supply.buffers) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable; epoch/device comparison needs GPU")
def test_cuda_training_resident_fallback_and_resume_agree(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    options = dict(epochs=3, patience=9, hidden_sizes=(16,), seed=72, batch_size=11,
                   evaluate_test=False, device="cuda:0")
    expected = train_candidate(tmp_path / "data", tmp_path / "resident", training_data_device="cuda", **options)
    transferred = train_candidate(tmp_path / "data", tmp_path / "pinned", training_data_device="cpu", **options)
    for resident, pinned in zip(expected["history"], transferred["history"]):
        assert resident["train_mse"] == pytest.approx(pinned["train_mse"], rel=1e-5, abs=1e-8)
        assert resident["validation"]["mse"] == pytest.approx(pinned["validation"]["mse"], rel=1e-5, abs=1e-8)

    def interrupt(epoch, metrics):
        if epoch == 1:
            raise TrainingInterrupted("fixture shutdown")

    with pytest.raises(TrainingInterrupted):
        train_candidate(tmp_path / "data", tmp_path / "resumed", on_epoch=interrupt, **options)
    resumed = train_candidate(tmp_path / "data", tmp_path / "resumed", resume=True, **options)
    assert resumed["history"] == expected["history"]
    reference = load_checkpoint(tmp_path / "resident/policy.pt")[1]["state_dict"]
    actual = load_checkpoint(tmp_path / "resumed/policy.pt")[1]["state_dict"]
    assert all(torch.equal(reference[key], actual[key]) for key in reference)
