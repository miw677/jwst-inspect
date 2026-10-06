"""CPU fixtures for the supervisor; no test here establishes native PPO or GPU recovery."""
import json
from pathlib import Path
import signal
import subprocess

import pytest
import torch

from autonomous.ppo import recovery


def checkpoint(directory, iteration=8, weight=1., *, combined=False):
    """Create an owned tiny actor checkpoint using the actual playback file layout."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "params").mkdir(exist_ok=True)
    (directory / "params" / "agent.yaml").write_text("class_name: OnPolicyRunner\n", encoding="utf-8")
    state = {"actor.0.weight" if combined else "mlp.0.weight": torch.full((2, 3), weight),
             "obs_normalizer.count": torch.tensor(1)}
    path = directory / f"model_{iteration}.pt"
    torch.save({"iter": iteration, "model_state_dict" if combined else "actor_state_dict": state}, path)
    return path


@pytest.fixture
def recovery_request():
    return {"mode": "recovery", "training": {"iterations": 20, "checkpoint": "", "save_interval": 5},
            "recovery": {"interrupt_iteration": 8, "resume_iterations": 4, "poll_seconds": .001,
                         "stall_seconds": .02, "interrupt_timeout_seconds": .01, "minimum_transitions": 4}}


@pytest.fixture
def workers(monkeypatch):
    """Model process ownership/signals while exercising real checkpoint inspection and artifact writes."""
    monkeypatch.setenv("SLURM_JOB_ID", "cpu-fixture-only")
    options = {"mode": "success"}
    launched = []

    class Worker:
        def __init__(self, command, **kwargs):
            self.command, self.kwargs, self.signals = command, kwargs, []
            self.pid, self.returncode = 91000 + len(launched), None
            self.output = Path(command[command.index("--output") + 1])
            self.recovery_request = json.loads(Path(command[command.index("--worker") + 1]).read_text())
            launched.append(self)
            training = self.recovery_request["training"]
            if self.output.name == "phase1":
                if options["mode"] == "early_exit":
                    self.returncode = 0
                elif options["mode"] not in {"stall", "cancel"}:
                    path = checkpoint(self.output)
                    self.progress(path, 8, 16)
                    recovery.atomic_json(self.output / "training_manifest.json", {"environment_contract": "fixture"})
            else:
                source = recovery.inspect_checkpoint(Path(training["checkpoint"]))
                source["optimizer_restored"] = True
                weight = 1. if options["mode"] == "same_actor" else 2.
                path = checkpoint(self.output, 12, weight)
                self.progress(path, 12, 4)
                if options["mode"] == "wrong_source":
                    source["sha256"] = "not-the-requested-checkpoint"
                if options["mode"] == "no_optimizer":
                    source["optimizer_restored"] = False
                if options["mode"] == "source_mutation":
                    Path(training["checkpoint"]).write_bytes(b"changed after load")
                manifest = {"loaded_checkpoint": source, "transitions": 4}
                if options["mode"] == "no_transitions":
                    del manifest["transitions"]
                recovery.atomic_json(self.output / "training_manifest.json", manifest)
                self.returncode = 5 if options["mode"] == "resume_failure" else 0

        def progress(self, path, iteration, transitions):
            recovery.atomic_json(self.output / "progress.json", {
                "state": "running", "iteration": iteration, "transitions": transitions,
                "latest_checkpoint": str(path)})

        def poll(self):
            if options["mode"] == "cancel":
                raise KeyboardInterrupt("fixture cancellation")
            if options["mode"] == "stall":
                self.kwargs["stdout"].write("Busy logging without training progress\n")
                self.kwargs["stdout"].flush()
            return self.returncode

        def wait(self, timeout):
            if options["mode"] == "ignore_interrupt" and self.signals == [signal.SIGINT]:
                raise subprocess.TimeoutExpired(self.command, timeout)
            return self.returncode

    def send(worker, requested_signal):
        worker.signals.append(requested_signal)
        if requested_signal == signal.SIGINT:
            worker.returncode = 130
        else:
            worker.returncode = -15

    monkeypatch.setattr(recovery.subprocess, "Popen", Worker)
    monkeypatch.setattr(recovery, "_signal_worker", send)
    # No real PID/group is created by this fixture on either host platform.
    if recovery.os.name == "posix":
        monkeypatch.setattr(recovery.os, "killpg", lambda *args: None)
    return options, launched


def test_success_uses_exact_immutable_checkpoint_and_new_process(tmp_path, recovery_request, workers):
    _, launched = workers
    result = recovery.run_recovery(recovery_request, tmp_path)
    assert result["engineering_gate_green"] and result["state"] == "complete"
    assert not result["policy_quality_verified"]
    assert len(launched) == 2 and launched[0].pid != launched[1].pid
    assert launched[0].signals == [signal.SIGINT]
    assert launched[0].recovery_request["training"]["save_interval"] == 1
    assert launched[1].recovery_request["training"]["iterations"] == 4
    source = Path(launched[1].recovery_request["training"]["checkpoint"])
    assert source.parent == tmp_path / "resume_source"
    assert (source.parent / "training_manifest.json").is_file()
    assert recovery.inspect_checkpoint(source)["sha256"] == result["source_checkpoint"]["sha256"]
    assert result["resumed_transitions"] == 4
    assert (tmp_path / "phase1.log").is_file() and (tmp_path / "resume.log").is_file()
    ownership = "start_new_session" if recovery.os.name == "posix" else "creationflags"
    assert launched[0].kwargs[ownership]
    assert recovery_request["training"]["save_interval"] == 5  # Caller settings are not mutated.


def test_fast_checkpoint_publisher_does_not_starve_stable_selection(tmp_path, recovery_request, workers, monkeypatch):
    """Newer checkpoints can arrive every poll while an older, immutable checkpoint is already readable."""
    original_read = recovery._read_progress
    def progressing(directory):
        result = original_read(directory)
        if directory.name == "phase1":
            iteration = result["iteration"] + 1
            path = checkpoint(directory, iteration, 1.)
            recovery.atomic_json(directory / "progress.json", {
                "iteration": iteration, "transitions": iteration * 2, "latest_checkpoint": str(path)})
        return result
    monkeypatch.setattr(recovery, "_read_progress", progressing)
    result = recovery.run_recovery(recovery_request, tmp_path)
    assert result["engineering_gate_green"] and result["source_checkpoint"]["iteration"] == 8


@pytest.mark.parametrize("mode, error", [
    ("wrong_source", "resume_loaded_exact_checkpoint"), ("same_actor", "actor_parameters_changed"),
    ("no_optimizer", "optimizer_restored"), ("source_mutation", "source_unchanged"),
    ("no_transitions", "actual phase transitions"), ("resume_failure", "Resume trainer exited 5"),
])
def test_resume_failures_retain_evidence(tmp_path, recovery_request, workers, mode, error):
    options, _ = workers
    options["mode"] = mode
    with pytest.raises((RuntimeError, ValueError), match=error):
        recovery.run_recovery(recovery_request, tmp_path)
    result = json.loads((tmp_path / "recovery_evidence.json").read_text())
    assert result["state"] == "failed" and not result["engineering_gate_green"]
    assert (tmp_path / "resume_source" / "params" / "agent.yaml").is_file()


@pytest.mark.parametrize("mode, exception", [
    ("early_exit", RuntimeError), ("stall", TimeoutError),
    ("ignore_interrupt", subprocess.TimeoutExpired), ("cancel", KeyboardInterrupt),
])
def test_interruption_failures_cleanup_only_owned_worker(tmp_path, recovery_request, workers, mode, exception):
    options, launched = workers
    options["mode"] = mode
    with pytest.raises(exception):
        recovery.run_recovery(recovery_request, tmp_path)
    assert len(launched) == 1 and signal.SIGTERM in launched[0].signals
    result = json.loads((tmp_path / "recovery_evidence.json").read_text())
    assert result["state"] == "failed" and not result["engineering_gate_green"]
    assert (tmp_path / "phase1_supervisor.json").is_file()


def test_requires_allocation_and_preserves_previous_evidence(tmp_path, recovery_request, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm GPU allocation"):
        recovery.run_recovery(recovery_request, tmp_path)
    original = (tmp_path / "recovery_evidence.json").read_bytes()
    with pytest.raises(FileExistsError, match="new output directory"):
        recovery.run_recovery(recovery_request, tmp_path)
    assert (tmp_path / "recovery_evidence.json").read_bytes() == original


@pytest.mark.parametrize("raw", [{"poll_seconds": 0}, {"stall_seconds": float("inf")},
                                 {"resume_iterations": 1.5}, {"minimum_transitions": True},
                                 {"unsupported": 5}, {"poll_seconds": 5, "stall_seconds": 1},
                                 {"interrupt_iteration": 1000000}, {"resume_iterations": 1000001}])
def test_rejects_invalid_watchdog_settings(raw):
    with pytest.raises(ValueError):
        recovery.validate_recovery_settings(raw)


@pytest.mark.parametrize("combined", [False, True])
def test_actor_digest_ignores_normalizer_and_iteration_changes(tmp_path, combined):
    path = checkpoint(tmp_path, combined=combined)
    first = recovery.inspect_checkpoint(path)
    state = torch.load(path, weights_only=False)
    state["iter"] += 1
    key = "model_state_dict" if combined else "actor_state_dict"
    state[key]["obs_normalizer.count"] += 1
    torch.save(state, path)
    second = recovery.inspect_checkpoint(path)
    assert first["sha256"] != second["sha256"]
    assert first["actor_parameter_sha256"] == second["actor_parameter_sha256"]
    next(iter(state[key].values())).add_(1)
    torch.save(state, path)
    assert recovery.inspect_checkpoint(path)["actor_parameter_sha256"] != second["actor_parameter_sha256"]


def test_ignores_unowned_checkpoint_path(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        recovery._checkpoint_path({"latest_checkpoint": str(tmp_path.parent / "foreign.pt")}, tmp_path)


@pytest.mark.parametrize("invalid", ["missing_actor", "nonfinite_actor", "invalid_iteration"])
def test_rejects_unusable_checkpoint_before_interrupt(tmp_path, invalid):
    path = checkpoint(tmp_path)
    state = torch.load(path, weights_only=False)
    if invalid == "missing_actor":
        state["actor_state_dict"].pop("mlp.0.weight")
    elif invalid == "nonfinite_actor":
        state["actor_state_dict"]["mlp.0.weight"].fill_(float("nan"))
    else:
        state["iter"] = -1
    torch.save(state, path)
    with pytest.raises(ValueError):
        recovery.inspect_checkpoint(path)


def test_cleanup_escalates_when_owned_worker_ignores_termination(monkeypatch):
    calls = []
    class StubbornWorker:
        pid = 12345
        def wait(self, timeout):
            if len(calls) == 1:
                raise subprocess.TimeoutExpired("owned fixture", timeout)
            return -9
    monkeypatch.setattr(recovery, "_signal_worker", lambda process, requested: calls.append(requested))
    if recovery.os.name == "posix":
        monkeypatch.setattr(recovery.os, "killpg", lambda *args: None)
    recovery._stop_worker(StubbornWorker(), .01)
    assert calls == [signal.SIGTERM, None]
