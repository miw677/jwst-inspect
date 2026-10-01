"""CLI parity, SSH argument safety, artifact inheritance and scheduler integration without GPU execution."""
from argparse import Namespace
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous.evaluation.recorder import atomic_json
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS, control_space
from autonomous.behavior_cloning.p1_automl_search import optimization_settings, validate_settings
from interface import cli_runtime as cli
from interface.dashboard.dashboard_config import REWARD_RANGES, defaults, validate_config
from interface.dashboard.dashboard_learning import LearningTasks, validate_learning_settings
from interface.dashboard import dashboard_workstation as workstation
from launchers import run_cli


def flight(*argv, saved=None):
    """Resolve actual public flags without starting a worker."""
    return cli.flight_config(vars(cli.build_parser().parse_args(argv)), {} if saved is None else saved)


def teacher(directory, *, continuous=False):
    """Qualified metadata fixture, with no claim of measured native physics."""
    settings = optimization_settings(validate_learning_settings({"scene": "simple", "continuous": continuous}))
    for name, value in {"settings.json": settings, "result.json": {"teacher_exported": True},
                        "teacher_run_config.json": settings["base_config"],
                        "teacher_experiment.json": {"parameters": {}}, "acceptance_limits.json": settings["limits"]}.items():
        atomic_json(directory / name, value)
    return directory


@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_fresh_defaults_match_dashboard(mode):
    actual = flight("--mode", mode)
    assert actual == validate_config({"stream": mode == "webrtc"})
    assert actual["continuous"] is True and actual["episode_length_steps"] == 8000
    assert actual["scene"] == "group1" and actual["group1_scene_mode"] == "jwst"


def test_saved_false_and_cli_overrides_are_lossless():
    saved = defaults()
    saved.update(continuous=False, episodes=9, episode_length_steps=9000)
    original = deepcopy(saved)
    assert flight(saved=saved)["continuous"] is False
    actual = flight("--continuous", "1", "--episodes", "2", "--max-steps", "8000",
                    "--mode", "headless", "--gpu-slices", "8", "--gpu-time-limit", "125", saved=saved)
    assert (actual["continuous"], actual["episodes"], actual["episode_length_steps"]) == (True, 2, 8000)
    assert (actual["gpu_slices"], actual["wall_time_minutes"], actual["wall_time_override"]) == (8, 125, True)
    assert saved == original
    assert flight("--no-continuous")["continuous"] is False
    assert flight("--continuous", "false")["continuous"] is False


@pytest.mark.parametrize("name", list(CONTROL_PARAMETERS))
def test_every_registered_control_has_an_effective_cli_option(name):
    expected = defaults()
    value = control_space(expected)[name]["low"]
    expected[CONTROL_PARAMETERS[name][0]][name] = value
    assert flight("--" + name.replace("_", "-"), str(value)) == validate_config(expected)


@pytest.mark.parametrize("name", list(REWARD_RANGES))
def test_every_reward_weight_can_be_set(name):
    expected = defaults()
    expected["reward"][name] = REWARD_RANGES[name][0]
    assert flight("--reward-" + name.replace("_", "-"), str(REWARD_RANGES[name][0])) == validate_config(expected)


def test_aliases_units_capture_and_scene():
    actual = flight("--scene", "solar", "--mode", "webrtc", "--distance-recovery", "0.4",
                    "--speed-response", "0.9", "--camera-alignment", "0.9", "--turn-braking", "1.3",
                    "--available-thrust", "8.05", "--available-torque", "4.05", "--angular-speed-limit", "9.1",
                    "--coverage-angle", "41", "--capture", "--no-capture-archive",
                    "--group2-capture-every", "50", "--group2-resolution", "640", "480", "--group2-pt-spp", "64",
                    "--group2-factory-root", "/data/test factory", "--keep-capture", "50=5")
    assert actual["group1_scene_mode"] == "solar" and actual["scripted"]["radial_gain_per_s"] == .4
    assert actual["mission"]["max_thrust_n"] == 8.05
    assert actual["mission"]["angular_velocity_limit_radps"] == pytest.approx(math.radians(9.1))
    capture = actual["capture"]
    assert capture["enabled"] and not capture["archive"]
    assert capture["resolution"] == [640, 480] and capture["pt_spp"] == 64
    assert capture["cadence_steps"] == 50 and capture["keep_by_cadence"]["50"] == 5
    assert capture["factory_root"] == "/data/test factory"


def test_model_playback_loads_saved_config(tmp_path):
    config = validate_config({"controller": "bc", "checkpoint": "placeholder.pt", "continuous": False,
                              "mission": {"max_thrust_n": 8.0}})
    atomic_json(tmp_path / "bc_run_config.json", config)
    result = flight("--model", str(tmp_path), "--mode", "headless")
    assert result["controller"] == "bc" and result["continuous"] is False
    assert result["mission"]["max_thrust_n"] == 8.0 and result["checkpoint"] == str(tmp_path / "policy.pt")
    assert flight("--controller", "bc", "--checkpoint", str(tmp_path / "policy.pt"))["continuous"] is False


@pytest.mark.parametrize("argv", [
    ["--available-thrust", "12.05"], ["--available-torque", "1.49"], ["--coverage-angle", "40.5"],
    ["--gpu-slices", "33"], ["--gpu-time-limit", "0"], ["--steps", "8000"], ["--teacher", "/teacher"],
    ["--scene", "jwst", "--scene-source", "simple"], ["--run-id", "invented"],
    ["--angular-speed-limit", "10", "--angular-velocity-limit-radps", ".17"],
])
def test_invalid_or_ignored_flight_arguments_are_rejected(argv):
    with pytest.raises(ValueError):
        flight(*argv)


def test_bc_defaults_dry_run_creates_nothing(tmp_path, capsys):
    root = tmp_path / "not-created"
    assert cli.execute_cli(["--stage", "all", "--output", str(root), "--dry-run"]) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["stages"] == ["optimize", "collect", "train", "validate"]
    assert item["settings"] == validate_learning_settings({})
    assert item["time_budget"]["source"] == "automatic"
    assert item["effective_flight_config"]["continuous"] is True and not root.exists()


def test_bc_overrides_and_teacher_lineage(tmp_path, capsys):
    path = teacher(tmp_path / "teacher")
    atomic_json(path / "teacher_experiment.json", {"parameters": {"radial_gain_per_s": .45}})
    args = ["--stage", "collect", "--teacher", str(path), "--episodes", "8", "--gpu-time-limit", "60",
            "--output", str(tmp_path / "results"), "--dry-run", "--run-remaining"]
    assert cli.execute_cli(args) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["stages"] == ["collect", "train", "validate"] and item["settings"]["episodes"] == 8
    assert item["time_budget"]["wall_minutes"] == 60 and item["time_budget"]["source"] == "manual"
    assert item["effective_flight_config"]["continuous"] is False
    assert item["effective_flight_config"]["scripted"]["radial_gain_per_s"] == .45
    with pytest.raises(ValueError, match="inherits continuous"):
        cli.execute_cli([*args, "--continuous"])


@pytest.mark.parametrize("arguments", [["--mode", "webrtc"], ["--available-thrust", "6"], ["--controller", "scripted"]])
def test_bc_learning_rejects_inapplicable_flags(arguments):
    with pytest.raises(ValueError):
        cli.execute_cli(["--stage", "all", "--dry-run", *arguments])


def test_authored_study_init_resume_and_estimate(tmp_path, capsys):
    path = tmp_path / "study"
    assert cli.execute_cli(["--init-study", str(path), "--trials", "2", "--steps", "1000", "--scene", "simple",
                            "--no-continuous"]) == 0
    created = json.loads((path / "settings.json").read_text())
    assert created == validate_settings(created)
    assert created["budget"] == 2 and created["base_config"]["continuous"] is False
    capsys.readouterr()
    assert cli.execute_cli(["--resume-study", str(path), "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["study_output"] == str(path) and preview["time_budget"]["scene"] == "simple"
    assert preview["time_budget"]["stages"]["optimize"]["work_units"] == 3 * 1000 * (2 * 4 + 2 * 8)
    assert preview["effective_flight_config"]["continuous"] is False
    with pytest.raises(ValueError, match="authored study"):
        cli.execute_cli(["--resume-study", str(path), "--trials", "10", "--dry-run"])


def test_ssh_values_are_data_not_shell_and_local_config_is_embedded(tmp_path):
    path = tmp_path / "saved config.json"
    atomic_json(path, {"continuous": False})
    payload = {"argv": ["--config", str(path), "--set", 'checkpoint="$(bad); `bad`"']}
    options = Namespace(host="research-host", project="~/my project's source", remote_python="/env/bin/python")
    calls = []
    def execute(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=17)
    assert run_cli.forward_request(options, payload, execute=execute) == 17
    argv, kwargs = calls[0]
    assert argv[-2] == "research-host" and "--request-stdin" in argv[-1]
    assert "bad" not in argv[-1] and str(path) not in argv[-1]
    sent = json.loads(kwargs["input"])
    assert sent["argv"] == payload["argv"] and sent["config"] == {"continuous": False}


@pytest.mark.parametrize("option,value", [("host", "-oProxyCommand=bad"), ("host", "x y"),
                                          ("project", "relative/path"), ("remote_python", "python")])
def test_transport_rejects_ambiguous_target(option, value):
    options = Namespace(host="workstation", project="/project", remote_python="/env/bin/python")
    setattr(options, option, value)
    with pytest.raises(ValueError):
        run_cli.forward_request(options, {"argv": []}, execute=lambda *a, **k: pytest.fail("must not connect"))


@pytest.mark.parametrize("kind", ["flight", "learning"])
def test_cli_submits_through_existing_dashboard_managers(manager, monkeypatch, kind):
    monkeypatch.setattr(cli, "FlightTasks", lambda _, **kwargs: manager)
    monkeypatch.setattr(manager.backend, "enable_existing_allocation", lambda: None)
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "PENDING")
    args = ["--gpu-slices", "6", "--gpu-time-limit", "120"]
    args += ["--stage", "optimize", "--trials", "2", "--steps", "1000"] if kind == "learning" else [
        "--mode", "headless", "--max-steps", "8000", "--no-continuous"]
    assert cli.execute_cli(args) == 0
    submissions = [call for call in manager.calls if call[0][0] == "sbatch"]
    assert len(submissions) == 1
    command, kwargs = submissions[0]
    assert "--gres=shard:6" in command and "--time=120" in command
    env = kwargs["env"]
    if kind == "learning":
        request = json.loads(Path(env["BC_WORKFLOW_REQUEST"]).read_text())
        assert request["settings"]["trials"] == 2 and request["settings"]["steps"] == 1000
        assert request["stages"] == ["optimize"]
    else:
        assert json.loads(Path(env["RUN_CONFIG"]).read_text()) == flight(*args)


def test_current_gpu_allocation_is_verified_and_reused(manager, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "interactive")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "assigned-GPU")
    monkeypatch.setenv("SBATCH_GRES", "shard:32")
    from gpu import slurm_jobs
    monkeypatch.setattr(slurm_jobs, "current_user", lambda: "test-user")
    monkeypatch.setattr(manager.backend, "_execute_command", lambda command: SimpleNamespace(stdout=(
        "JobId=123 UserId=test-user(1001) JobState=RUNNING AllocTRES=cpu=8,gres/shard=8 "
        "TimeLimit=02:00:00 RunTime=00:30:00")))
    manager.backend.enable_existing_allocation()
    calls = []
    def run_worker(command, env, log):
        calls.append((command, env, log))
        config = json.loads(Path(env["RUN_CONFIG"]).read_text())
        assert config["continuous"] is True
        atomic_json(Path(env["OUT_DIR"]) / "status.json", {"state": "completed"})
    monkeypatch.setattr(manager.backend, "_run_allocated", run_worker)
    result = manager.start(flight("--mode", "headless"))
    assert not any(call[0][0] == "sbatch" for call in manager.calls)
    assert calls[0][0][0] == "bash" and calls[0][0][1].endswith("run_batch.sbatch")
    assert calls[0][1]["CUDA_VISIBLE_DEVICES"] == "assigned-GPU" and "SBATCH_GRES" not in calls[0][1]
    child = result["children"][0]
    assert child["job_id"] == "123" and child["owns_allocation"] is False and child["state"] == "completed"
    assert child["allocation"]["slices"] == 8


def test_small_allocation_rejected_before_task_creation(manager):
    manager.backend.allocation = {"job_id": "123", "slices": 2, "remaining_seconds": 60}
    with pytest.raises(ValueError, match="current allocation has"):
        manager.start(flight("--mode", "headless"))
    assert not list(manager.root.glob("*/comparison.json"))
    with pytest.raises(ValueError, match="remaining time"):
        manager.start(flight("--mode", "headless", "--gpu-slices", "1"))


def test_cpu_allocation_is_not_reused(manager, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "cpu")
    manager.backend.enable_existing_allocation()
    assert manager.backend.allocation is None


def test_status_and_control_do_not_resolve_new_flight_settings(manager, monkeypatch, capsys):
    monkeypatch.setattr(cli, "FlightTasks", lambda _, **kwargs: manager)
    LearningTasks(manager)
    item = manager.start(flight("--mode", "headless"))
    before = len([call for call in manager.calls if call[0][0] == "sbatch"])
    assert cli.execute_cli(["--status", item["id"]]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == item["id"]
    assert cli.execute_cli(["--command", "stop", "--run-id", item["id"]]) == 0
    assert len([call for call in manager.calls if call[0][0] == "sbatch"]) == before


def test_cancel_never_cancels_borrowed_parent_allocation(manager, monkeypatch):
    tasks = LearningTasks(manager)
    monkeypatch.setattr(manager.backend, "query_job", lambda _: "RUNNING")
    item = tasks.start({"stage": "optimize", "settings": {}})
    path = tasks._folder(item["id"]) / "request.json"
    request = json.loads(path.read_text())
    request.update(owns_allocation=False, state="running")
    atomic_json(path, request)
    with pytest.raises(ValueError, match="existing allocation"):
        tasks.cancel(item["id"])
    assert not any(call[0][0] == "scancel" for call in manager.calls)


def test_authored_study_worker_uses_frozen_settings_and_resume_directory(tmp_path, monkeypatch):
    from autonomous.behavior_cloning import workflow, p1_automl_search

    settings = optimization_settings(validate_learning_settings({"scene": "simple", "continuous": False}))
    study = tmp_path / "prior-study"
    request = tmp_path / "job" / "request.json"
    atomic_json(request, {"settings": {}, "inputs": {}, "stages": ["optimize"],
                          "study_settings": settings, "study_output": str(study)})
    received = []
    def run_study(frozen, directory, *, runner):
        received.append((frozen, directory, runner))
        return {"teacher_exported": True}
    monkeypatch.setattr(p1_automl_search, "run_study", run_study)
    services = workflow.WorkflowServices(runner_factory=lambda *a, **k: "native-runner",
        artifact_reference=lambda kind, path: {"kind": kind, "path": str(path)})
    result = workflow.run_workflow(request, validate_settings=validate_learning_settings, services=services)
    assert received == [(settings, study, "native-runner")]
    assert result["artifacts"]["teacher"]["path"] == str(study) and result["state"] == "completed"


def test_submission_refusal_reports_recorded_task_id(manager, monkeypatch, capsys):
    import subprocess

    monkeypatch.setattr(cli, "FlightTasks", lambda _, **kwargs: manager)
    monkeypatch.setattr(manager.backend, "enable_existing_allocation", lambda: None)
    def reject(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "sbatch", stderr="allocation denied")
    monkeypatch.setattr(manager.backend, "submit_gpu", reject)
    assert run_cli.main(["--local", "--stage", "optimize", "--gpu-time-limit", "60"]) == 2
    error = capsys.readouterr().err
    assert "allocation denied" in error and "Recorded task ID:" in error


def test_dry_run_invalid_json_config_is_not_ignored(tmp_path):
    with pytest.raises(ValueError, match="JSON object"):
        cli.execute_cli(["--dry-run", "--output", str(tmp_path / "none")], config=[])
    assert not (tmp_path / "none").exists()


def test_auto_gpu_time_clears_saved_checkbox_for_flight_and_learning():
    result = flight("--auto-gpu-time", saved={"wall_time_override": True, "wall_time_minutes": 180})
    assert result["wall_time_override"] is False and result["wall_time_minutes"] == 60
    args = vars(cli.build_parser().parse_args(["--stage", "optimize", "--auto-gpu-time"]))
    body = cli.learning_body(args, {"wall_time_override": True, "wall_minutes": 180})
    request = cli.prepare_learning_request(body)
    assert request["time_budget"]["source"] == "automatic"


def test_finished_borrowed_worker_does_not_become_running_again(manager, monkeypatch):
    item = manager.start(flight("--mode", "headless"))
    directory = manager._run_directory(item["id"])
    child = item["children"][0]
    child.update(owns_allocation=False, state="running")
    atomic_json(manager.backend.output_folder(directory, child) / "status.json", {"state": "completed"})
    monkeypatch.setattr(manager.backend, "query_job", lambda _: pytest.fail("Parent state cannot reopen a worker"))
    manager._poll_slurm_worker(directory, child)
    assert child["state"] == "completed"
