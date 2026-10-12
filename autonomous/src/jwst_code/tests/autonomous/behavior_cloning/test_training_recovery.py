"""Interrupted numerical training must match continuous epochs and never accept a different experiment."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from autonomous.behavior_cloning.bc_model import load_checkpoint
from autonomous.behavior_cloning.p3_train import PreparedTrainingData, evaluate_actions, train_candidate
from autonomous.behavior_cloning.training_checkpoint import (
    TrainingInterrupted, load_training_checkpoint,
)
from autonomous.behavior_cloning.workflow_checkpoint import run_lock
from tests.autonomous.behavior_cloning.fixtures import fixture_dataset


def test_training_memory_budget_respects_award_and_actual_workers():
    from gpu.gpu_limits import awarded_memory_bytes

    gib = 1024 ** 3
    assert awarded_memory_bytes(96 * gib, workers=2, environ={"JWST_GPU_MEM_BUDGET_GB": "18"}) == 9 * gib
    assert awarded_memory_bytes(96 * gib, workers=3, environ={"JWST_GPU_MEM_BUDGET_GB": "18",
                                                           "JWST_GPU_MEM_FRACTION": ".125"}) == 4 * gib
    with pytest.raises(ValueError, match="memory setting"):
        awarded_memory_bytes(96 * gib, environ={"JWST_GPU_MEM_FRACTION": "nan"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_auto_residency_obeys_small_award_despite_free_card_memory(tmp_path, monkeypatch):
    fixture_dataset(tmp_path / "data", episodes=6)
    monkeypatch.setenv("JWST_GPU_MEM_BUDGET_GB", "0.000001")
    supply = PreparedTrainingData(tmp_path / "data", 7).device_data(2, "cuda:0", "auto")
    assert supply.residency == "cpu" and not supply.resident


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_bounded_cuda_normalization_matches_population_statistics():
    from autonomous.behavior_cloning.training_data import _device_normalization

    generator = torch.Generator().manual_seed(413)
    features = torch.randn((9001, 44), generator=generator)
    mean, std = _device_normalization(features.cuda())
    assert torch.allclose(mean.cpu(), features.mean(dim=0), atol=1e-6, rtol=1e-6)
    assert torch.allclose(std.cpu(), features.std(dim=0, unbiased=False), atol=1e-6, rtol=1e-6)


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
    features, actions, phases = PreparedTrainingData(tmp_path / "data", 5).tensors(2)["train"]
    for balanced in (False, True):
        generators = [torch.Generator().manual_seed(41) for _ in range(2)]
        old_data = TensorDataset(features, actions, torch.arange(len(features)))
        new_data = TensorDataset(torch.arange(len(features)))
        loaders = []
        for data, generator in zip((old_data, new_data), generators):
            weights = torch.bincount(phases.long(), minlength=8).clamp_min(1)[phases.long()].double().reciprocal()
            sampler = WeightedRandomSampler(weights, len(weights), generator=generator) if balanced else None
            loaders.append(DataLoader(data, batch_size=13, sampler=sampler, shuffle=not balanced, generator=generator))
        for _ in range(3):
            old = torch.cat([batch[-1] for batch in loaders[0]])
            new = torch.cat([batch[0] for batch in loaders[1]])
            assert torch.equal(old, new) and torch.equal(generators[0].get_state(), generators[1].get_state())


def test_device_reduction_preserves_global_and_per_phase_denominators(tmp_path):
    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 5)
    rows = data.tensors(2)["validation"]
    from autonomous.behavior_cloning.bc_model import BCNetwork

    model = BCNetwork(88, (8,))
    with torch.inference_mode():
        expected = (model(rows[0]) - rows[1]).square()
    actual = evaluate_actions(model, rows, device="cpu", batch_size=7)
    assert actual["mse"] == pytest.approx(float(expected.mean()), rel=1e-6)
    assert actual["force_mse"] == pytest.approx(float(expected[:, :3].mean()), rel=1e-6)
    assert actual["torque_mse"] == pytest.approx(float(expected[:, 3:].mean()), rel=1e-6)
    for phase, value in actual["phase_mse"].items():
        assert value == pytest.approx(float(expected[rows[2] == int(phase)].mean()), rel=1e-6)


def test_resume_honors_already_reached_early_stop(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_train

    fixture_dataset(tmp_path / "data", episodes=6)
    values = iter((1.0, .5, .6))
    monkeypatch.setattr(p3_train, "evaluate_actions", lambda *args, **kwargs: {"mse": next(values)})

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
            "parameters": {"hidden_width": 8, "hidden_layers": 1, "history_steps": 2,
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


def test_managed_continuation_resume_restores_parent_from_epoch_not_warm_start(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p3_automl_search

    fixture_dataset(tmp_path / "data", episodes=6)
    output = tmp_path / "model"
    output.mkdir()
    arguments = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(p3_automl_search, "train_candidate", lambda *args, **kwargs: arguments.append(kwargs))
    services = SimpleNamespace(verify_reference=lambda _: tmp_path / "data",
                               artifact_reference=lambda kind, path: {"kind": kind, "path": str(path)})
    options = {"training_automl": False, "training_space": {}, "epochs": 1, "patience": 2,
               "seed": 14, "resume": True, "continue_from": "original-parent-policy.pt"}
    p3_automl_search.run_training_search({"path": "dataset"}, options, output, services=services)
    assert arguments[0]["resume"] is True and arguments[0]["continue_from"] is None


def test_completed_pruning_decision_cannot_change_after_resume(tmp_path):
    from autonomous.behavior_cloning.automl_settings import require_optuna
    from autonomous.behavior_cloning.p3_automl_search import train_search_candidate

    fixture_dataset(tmp_path / "data", episodes=6)
    data = PreparedTrainingData(tmp_path / "data", 12)
    trial = require_optuna().create_study().ask()
    task = {"source": str(tmp_path / "data"), "directory": str(tmp_path / "model"),
            "dataset_sha256": data.manifest_sha256, "seed": 12, "index": 0, "device": "cpu",
            "epochs": 1, "patience": 9,
            "parameters": {"hidden_width": 8, "hidden_layers": 1, "history_steps": 2,
                           "learning_rate": .001, "batch_size": 16, "weight_decay": 0.0}}
    trial.should_prune = lambda: False
    completed = train_search_candidate(task, training_data=data, trial=trial)
    assert completed["state"] == "completed"
    assert trial._get_latest_trial().user_attrs["bc_prune_epoch_1"] is False
    trial.should_prune = lambda: True
    resumed = train_search_candidate({**task, "resume": True}, training_data=data, trial=trial)
    assert resumed["state"] == "completed"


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
    tensors = data.tensors(2)
    indices = torch.tensor([3, 1, 4, 2, 0, 5])
    for mode in ("cuda", "cpu"):
        supply = data.device_data(2, "cuda:0", mode)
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
