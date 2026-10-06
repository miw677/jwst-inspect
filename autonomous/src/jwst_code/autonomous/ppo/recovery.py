"""Supervise an owned PPO trainer through interruption and exact-checkpoint recovery.

Adapted from Christian Coffrant's ccoffrant/ab-completion recover_smoke.py (f1d7360).
This is engineering evidence; passing it does not qualify the policy for flight.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

from autonomous.controllers.ppo_controller import checkpoint_files
from autonomous.evaluation.artifact_io import atomic_json


def run_recovery(request: dict, output: Path) -> dict:
    """Train, interrupt an owned process, and verify a fresh process resumes an immutable checkpoint.

    ``request`` is the launcher's mode/training/recovery envelope. Existing allocation and native-worker
    checks remain mandatory. Failure records and child logs are retained before the exception propagates.
    """
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("phase1", "resume", "resume_source", "recovery_evidence.json"):
        if (output / name).exists():
            raise FileExistsError(f"Recovery output already contains {name}: use a new output directory")
    started = time.monotonic()
    evidence = {"state": "starting", "job_id": os.environ.get("SLURM_JOB_ID", ""),
                "engineering_gate_green": False, "policy_quality_verified": False}
    atomic_json(output / "recovery_evidence.json", evidence)
    try:
        if not evidence["job_id"]:
            raise RuntimeError("PPO recovery requires an existing Slurm GPU allocation")
        if not isinstance(request.get("training"), dict):
            raise ValueError("Recovery requires a normalized training request")
        settings = validate_recovery_settings(request.get("recovery", {}))
        training = dict(request["training"])
        if training.get("checkpoint"):
            raise ValueError("Recovery starts a fresh trainer; do not supply an initial checkpoint")
        training.update(checkpoint="", save_interval=1,
                        iterations=max(int(training.get("iterations", 1)), settings["interrupt_iteration"] + 2))
        evidence.update(settings=settings, state="phase1")
        atomic_json(output / "recovery_evidence.json", evidence)
        with _handle_termination():
            first = _monitor_worker(training, output, "phase1", settings, interrupt=True)
            evidence["phase1"] = first
            source = first["source_checkpoint"]
            config = Path(source["path"]).parent / "params" / "agent.yaml"
            source_config_hash = _digest(config)
            resumed_training = dict(training, checkpoint=source["path"], iterations=settings["resume_iterations"])
            evidence["state"] = "resume"
            atomic_json(output / "recovery_evidence.json", evidence)
            second = _monitor_worker(resumed_training, output, "resume", settings, interrupt=False)
            evidence["resume"] = second
            manifest_path = output / "resume" / "training_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            progress = _read_progress(output / "resume")
            resumed_path = _checkpoint_path(progress, output / "resume")
            resumed = inspect_checkpoint(resumed_path)
            loaded = manifest.get("loaded_checkpoint") or {}
            transitions = _actual_transitions(manifest)
            checks = {
                "controlled_interruption": first["interrupt_sent"],
                "resume_exit_zero": second["exit_code"] == 0,
                "resume_loaded_exact_checkpoint": (
                    bool(loaded.get("path")) and Path(loaded["path"]).resolve() == Path(source["path"])
                    and loaded.get("sha256") == source["sha256"]
                    and loaded.get("iteration") == source["iteration"]),
                "optimizer_restored": loaded.get("optimizer_restored") is True,
                "resume_advanced_iteration": resumed["iteration"] > source["iteration"],
                "actor_parameters_changed": resumed["actor_parameter_sha256"] != source["actor_parameter_sha256"],
                "source_unchanged": _digest(Path(source["path"])) == source["sha256"],
                "source_agent_config_unchanged": _digest(config) == source_config_hash,
                "minimum_real_transitions": transitions >= settings["minimum_transitions"],
            }
            evidence.update(source_checkpoint=source, resumed_checkpoint=resumed, resumed_transitions=transitions,
                            checks=checks, engineering_gate_green=all(checks.values()))
            if not evidence["engineering_gate_green"]:
                failed = ", ".join(key for key, passed in checks.items() if not passed)
                raise RuntimeError(f"PPO recovery engineering checks failed: {failed}")
        evidence["state"] = "complete"
    except BaseException as error:
        evidence.update(state="failed", engineering_gate_green=False,
                        error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        evidence["elapsed_seconds"] = time.monotonic() - started
        atomic_json(output / "recovery_evidence.json", evidence)
    return evidence


def inspect_checkpoint(path: Path) -> dict:
    """Hash learned actor weights, excluding critic, optimizer and observation-normalizer state.

    Only use on checkpoints produced by this owned trainer. Loading arbitrary third-party pickles is not
    supported. Both current separate actor state and earlier combined actor/critic checkpoints are read.
    """
    import torch

    path, _ = checkpoint_files(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("actor_state_dict")
    prefix = "mlp."
    if not isinstance(state, dict):
        state, prefix = checkpoint.get("model_state_dict", {}), "actor."
    parameters = [(key, value) for key, value in sorted(state.items())
                  if key.startswith(prefix) and key.endswith((".weight", ".bias"))]
    if not parameters or any(not torch.is_tensor(value) or not torch.isfinite(value).all()
                             for _, value in parameters):
        raise ValueError("Checkpoint contains no finite canonical actor parameters")
    iteration = checkpoint.get("iter")
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Checkpoint must record its nonnegative saved iteration")
    actor_hash = hashlib.sha256()
    for name, value in parameters:
        actor_hash.update(f"{name}:{value.dtype}:{tuple(value.shape)}:".encode("utf-8"))
        actor_hash.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return {"path": str(path), "sha256": _digest(path), "bytes": path.stat().st_size, "iteration": iteration,
            "actor_parameter_sha256": actor_hash.hexdigest()}


def validate_recovery_settings(raw: dict) -> dict:
    """Validate bounded watchdog settings independently of native training configuration."""
    defaults = {"interrupt_iteration": 8, "resume_iterations": 4, "minimum_transitions": 1,
                "poll_seconds": 1., "stall_seconds": 300., "interrupt_timeout_seconds": 30.}
    if not isinstance(raw, dict) or set(raw) - set(defaults):
        raise ValueError("Unknown recovery settings")
    settings = dict(defaults, **raw)
    for name, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Recovery {name} must be finite and positive")
        if name.endswith("seconds"):
            if value > 86400:
                raise ValueError(f"Recovery {name} cannot exceed one day")
        elif not isinstance(value, int):
            raise ValueError(f"Recovery {name} must be an integer")
    if settings["interrupt_iteration"] > 999998 or settings["resume_iterations"] > 1000000:
        raise ValueError("Recovery iteration budgets exceed the native trainer limit")
    if settings["poll_seconds"] >= settings["stall_seconds"]:
        raise ValueError("Recovery poll_seconds must be less than stall_seconds")
    return settings


def _monitor_worker(training: dict, output: Path, phase: str, settings: dict, *, interrupt: bool) -> dict:
    """Observe durable worker progress; always stop this process group when supervision fails."""
    phase_dir = output / phase
    phase_dir.mkdir()
    request_path = output / f"{phase}_request.json"
    atomic_json(request_path, {"mode": "train", "training": training})
    package = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(package / "launchers" / "run_ppo_training.py"),
               "--worker", str(request_path), "--output", str(phase_dir)]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    ownership = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    status = {"phase": phase, "command": command, "interrupt_sent": False}
    previous_progress, stable_signature = None, None
    last_progress = time.monotonic()
    with (output / f"{phase}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=package, env=env, stdout=log, stderr=subprocess.STDOUT, **ownership)
        status["pid"] = process.pid
        try:
            while process.poll() is None:
                progress = _read_progress(phase_dir)
                marker = (progress.get("iteration"), progress.get("transitions"))
                if marker != previous_progress and marker != (None, None):
                    previous_progress, last_progress = marker, time.monotonic()
                if interrupt and progress.get("latest_checkpoint"):
                    # A fast trainer may publish a newer file every poll. Recheck the previously observed
                    # file, which should now be stable, instead of endlessly chasing the newest checkpoint.
                    checkpoint = (Path(stable_signature[0]) if stable_signature
                                  else _checkpoint_path(progress, phase_dir))
                    stat = checkpoint.stat()
                    signature = (str(checkpoint), stat.st_size, stat.st_mtime_ns)
                    if signature == stable_signature:
                        source = inspect_checkpoint(checkpoint)
                        if source["iteration"] >= settings["interrupt_iteration"]:
                            snapshot = _snapshot_checkpoint(checkpoint, source, output / "resume_source")
                            if process.poll() is not None:
                                raise RuntimeError("Trainer exited before controlled interruption")
                            status.update(source_checkpoint=snapshot, original_checkpoint=source, interrupt_sent=True)
                            atomic_json(output / "interruption.json", status)
                            _signal_worker(process, signal.SIGINT)
                            status["exit_code"] = process.wait(timeout=settings["interrupt_timeout_seconds"])
                            break
                    latest = _checkpoint_path(progress, phase_dir)
                    latest_stat = latest.stat()
                    stable_signature = (str(latest), latest_stat.st_size, latest_stat.st_mtime_ns)
                status.update(progress=progress, stall_age_seconds=time.monotonic() - last_progress)
                atomic_json(output / "heartbeat.json", status)
                if status["stall_age_seconds"] > settings["stall_seconds"]:
                    raise TimeoutError(f"PPO {phase} made no training progress within the stall timeout")
                time.sleep(settings["poll_seconds"])
            status["exit_code"] = process.returncode
            if interrupt and not status["interrupt_sent"]:
                raise RuntimeError(f"Trainer exited {process.returncode} before controlled interruption")
            if interrupt and process.returncode not in (0, 130, -signal.SIGINT):
                raise RuntimeError(f"Interrupted trainer exited unexpectedly: {process.returncode}")
            if not interrupt and process.returncode != 0:
                raise RuntimeError(f"Resume trainer exited {process.returncode}; see {phase}.log")
            if os.name == "posix":
                # A finished trainer must not leave its plugins alive before the next Kit process starts.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except BaseException as error:
            status["error"] = {"type": type(error).__name__, "message": str(error)}
            try:
                _stop_worker(process, settings["interrupt_timeout_seconds"])
            except BaseException as cleanup_error:
                status["cleanup_error"] = {"type": type(cleanup_error).__name__, "message": str(cleanup_error)}
            raise
        finally:
            atomic_json(output / f"{phase}_supervisor.json", status)
    return status


def _snapshot_checkpoint(path: Path, original: dict, destination: Path) -> dict:
    """Freeze the selected checkpoint and its playback/configuration contract before interruption."""
    destination.mkdir()
    (destination / "params").mkdir()
    snapshot = destination / path.name
    shutil.copyfile(path, snapshot)
    shutil.copyfile(path.parent / "params" / "agent.yaml", destination / "params" / "agent.yaml")
    contract = path.parent / "training_manifest.json"
    shutil.copyfile(contract, destination / contract.name)
    if _digest(snapshot) != original["sha256"] or _digest(path) != original["sha256"]:
        raise RuntimeError("Checkpoint changed during immutable resume snapshot")
    return inspect_checkpoint(snapshot)


def _checkpoint_path(progress: dict, phase_dir: Path) -> Path:
    """Accept only checkpoint files owned by this phase, never a stale/external progress path."""
    value = progress.get("latest_checkpoint")
    if not isinstance(value, str) or not value:
        raise ValueError("Worker did not publish a checkpoint path")
    path = Path(value)
    path = (phase_dir / path).resolve() if not path.is_absolute() else path.resolve()
    if path.parent != phase_dir.resolve():
        raise ValueError("Worker checkpoint is outside its assigned phase directory")
    return path


def _read_progress(directory: Path) -> dict:
    """Tolerate an absent/temporarily incomplete progress file while the bounded watchdog runs."""
    try:
        value = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _actual_transitions(manifest: dict) -> int:
    """Require a measured phase counter; never synthesize transitions from iteration or environment counts."""
    value = manifest.get("transitions")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Worker manifest does not contain actual phase transitions")
    return value


def _signal_worker(process: subprocess.Popen, requested_signal: int | None) -> None:
    """Signal only the process group created for this worker; Windows is for local test fixtures."""
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGKILL if requested_signal is None else requested_signal)
    elif requested_signal == signal.SIGINT:
        process.send_signal(signal.CTRL_BREAK_EVENT)
    elif requested_signal == signal.SIGTERM:
        process.terminate()
    else:
        process.kill()


def _stop_worker(process: subprocess.Popen, timeout: float) -> None:
    """Bound cleanup of the owned process group, including descendants after leader exit on POSIX."""
    try:
        _signal_worker(process, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            _signal_worker(process, None)
        except ProcessLookupError:
            pass
        process.wait(timeout=timeout)
    if os.name == "posix":
        # Waiting for the leader alone does not prove that its Kit/plugin subprocesses also exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@contextmanager
def _handle_termination():
    """Convert allocation termination into an exception so the supervisor can clean up owned children."""
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGTERM)
        def interrupted(signum, frame):
            raise InterruptedError("PPO recovery supervisor received termination")
        signal.signal(signal.SIGTERM, interrupted)
    try:
        yield
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _digest(path: Path) -> str:
    """Hash exactly the retained artifact bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


