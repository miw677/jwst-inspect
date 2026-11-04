"""Live flight: a saved BC model or its teacher on one seed, through one shared config owner for Dashboard and CLI."""
import json
from pathlib import Path

import pytest

from autonomous.behavior_cloning.p1_automl_search import optimization_settings
from autonomous.behavior_cloning.workflow import artifact_reference
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
from autonomous.evaluation.artifact_io import atomic_json
from interface import cli_runtime
from interface.learning_requests import live_flight_config, teacher_flight_config, validate_learning_settings
from interface.learning_tasks import LearningTasks
from interface.run_config import defaults
from tests.autonomous.behavior_cloning.fixtures import exported_teacher, saved_bc_model

EXPORTED = {"radial_gain_per_s": .45, "orbit_speed_mps": .35, "velocity_gain_per_s": .9, "nbv_travel_weight": .03}


def teacher(directory, parameters=EXPORTED, scene="simple"):
    return exported_teacher(directory, optimization_settings(validate_learning_settings({"scene": scene})), parameters)


def model(directory, teacher_directory=None):
    """A saved BC model with no capability records whose own budget is longer than the teacher's, as after a longer
    collection; every Live flight is open to it."""
    budget = json.loads((teacher_directory / "teacher_run_config.json").read_text())["episode_length_steps"] \
        if teacher_directory else 8000
    saved_bc_model(directory, None)
    atomic_json(directory / "bc_run_config.json", {**defaults(), "controller": "bc", "u2_handoff": True,
                                                    "episode_length_steps": budget + 2000, "seed": 77})
    if teacher_directory:
        atomic_json(directory / "learning_context.json", {"teacher": artifact_reference("teacher", teacher_directory)})
    return directory


def submitted(manager):
    calls = [kwargs for argv, kwargs in manager.calls if argv[0] == "sbatch"]
    return [json.loads(Path(kwargs["env"]["RUN_CONFIG"]).read_text()) for kwargs in calls]


@pytest.fixture
def fresh_support():
    """Forget the process-wide command-support cache around a test that reads a model's capability records."""
    from interface import learning_results

    learning_results._maneuver_support.cache_clear()
    yield
    learning_results._maneuver_support.cache_clear()


def test_teacher_flies_its_exported_parameters_on_the_chosen_seed_and_case_budget(manager, tmp_path):
    folder = teacher(tmp_path / "teacher")
    budget = json.loads((folder / "teacher_run_config.json").read_text())["episode_length_steps"]
    task = LearningTasks(manager).playback(model(tmp_path / "model", folder), policy="teacher", seed=20760964)
    config = task["config"]
    assert config["controller"] == "scripted" and not config["checkpoint"]
    for name, value in EXPORTED.items():
        assert config[CONTROL_PARAMETERS[name][0]][name] == value
    assert config["scripted"]["safety_speed_fraction"] == 1.0
    assert (config["seed"], config["episodes"], config["episode_length_steps"]) == (20760964, 1, budget)
    assert config["stream"] is True and config["capture"]["enabled"] is False and config["u2_handoff"] is False
    assert submitted(manager) == [config]


def test_bc_flies_the_case_seed_with_the_teacher_budget_unless_steps_are_given(manager, tmp_path):
    folder = teacher(tmp_path / "teacher")
    budget = json.loads((folder / "teacher_run_config.json").read_text())["episode_length_steps"]
    saved = model(tmp_path / "model", folder)
    config = LearningTasks(manager).playback(saved, seed=20760908, u2_handoff=True)["config"]
    assert config["controller"] == "bc" and config["checkpoint"] == str(saved.resolve() / "policy.pt")
    assert (config["seed"], config["episode_length_steps"], config["u2_handoff"]) == (20760908, budget, True)
    manager.control(manager.list()[0]["id"], "close_session")
    explicit = live_flight_config(saved, steps=4321)
    assert explicit["episode_length_steps"] == 4321 and explicit["seed"] == 77      # the saved seed stays the default


def test_teacher_folding_is_the_cli_preview_and_every_searched_value_lands(tmp_path):
    bounds = optimization_settings(validate_learning_settings({"scene": "simple"}))["bounds"]
    highest = {name: high for name, (_, high) in bounds.items()}          # every searched value at its upper bound
    folder = teacher(tmp_path / "teacher", highest)
    base = json.loads((folder / "teacher_run_config.json").read_text())
    previous = cli_runtime.flight_config(dict(highest), {**base, "u2_handoff": False})
    assert {**teacher_flight_config(folder, exact=False), "u2_handoff": False} == previous
    folded = teacher_flight_config(folder)
    for name, value in highest.items():
        assert folded[CONTROL_PARAMETERS[name][0]][name] == pytest.approx(value)


@pytest.mark.parametrize("options", [
    {"policy": "scripted"}, {"policy": "original_bc"}, {"policy": None},
    {"seed": True}, {"seed": -1}, {"seed": 2 ** 31}, {"seed": "5"},
    {"steps": 0}, {"steps": 864001}, {"steps": True}, {"u2_handoff": "yes"},
    {"inspection_mode": "regions"}, {"segment_regions": ["mirror"]}, {"inspection_mode": "segment_total_nbv"},
    {"inspection_mode": "segment_total_nbv", "segment_regions": "mirror"},
    {"inspection_mode": "segment_total_nbv", "segment_regions": ["mirror"], "region_history": False},
])
def test_invalid_live_requests_submit_nothing(manager, tmp_path, options):
    saved = model(tmp_path / "model", teacher(tmp_path / "teacher"))
    with pytest.raises(ValueError):
        LearningTasks(manager).playback(saved, **options)
    assert not submitted(manager)


def test_teacher_needs_unchanged_lineage_and_a_current_setting_for_every_parameter(manager, tmp_path):
    folder = teacher(tmp_path / "teacher")
    with pytest.raises(ValueError, match="no teacher lineage"):
        LearningTasks(manager).playback(model(tmp_path / "orphan"), policy="teacher")
    with pytest.raises(ValueError, match="policy.pt"):
        LearningTasks(manager).playback(folder, policy="teacher")          # a teacher directory is not a model
    saved = model(tmp_path / "model", folder)
    atomic_json(folder / "teacher_experiment.json", {"parameters": {**EXPORTED, "radial_gain_per_s": .5}})
    with pytest.raises(ValueError, match="changed after submission"):
        LearningTasks(manager).playback(saved, policy="teacher")
    historical = teacher(tmp_path / "historical", {**EXPORTED, "safety_speed_fraction": .9})
    with pytest.raises(ValueError, match="safety_speed_fraction"):
        teacher_flight_config(historical)
    assert teacher_flight_config(historical, exact=False)["scripted"]["safety_speed_fraction"] == 1.0
    assert not submitted(manager)


def test_bc_learning_refuses_the_flight_only_stop_on_the_coverage_target(tmp_path):
    """Every BC path flies the full budget: teacher studies, teacher and model check flights, and stage flight runners."""
    from autonomous.behavior_cloning.p1_automl_search import validate_settings
    from interface.isaac.native_flight_runner import NativeFlightRunner, live_check_flight_config

    refused = "stop_on_coverage_target is a flight option; BC learning flies the full step budget"
    study = optimization_settings(validate_learning_settings({"scene": "simple"}))
    assert validate_settings(study)["base_config"]["stop_on_coverage_target"] is False
    with pytest.raises(ValueError, match=refused):
        validate_settings({**study, "base_config": {**study["base_config"], "stop_on_coverage_target": True}})
    folder = teacher(tmp_path / "teacher")
    saved = model(tmp_path / "model", folder)
    flight = {"directory": str(tmp_path / "check"), "policy": "bc", "seed": 5, "steps": 300, "region_history": False}
    assert live_check_flight_config({**flight, "model": str(saved)})["stop_on_coverage_target"] is False
    NativeFlightRunner({"base_config": teacher_flight_config(folder)})
    stop = {"stop_on_coverage_target": True}
    atomic_json(saved / "bc_run_config.json", {**json.loads((saved / "bc_run_config.json").read_text()), **stop})
    atomic_json(folder / "teacher_run_config.json", {**json.loads((folder / "teacher_run_config.json").read_text()), **stop})
    for exact in (True, False):
        with pytest.raises(ValueError, match=refused):
            teacher_flight_config(folder, exact=exact)
    for check in ({**flight, "model": str(saved)}, {**flight, "teacher": str(folder), "policy": "teacher"}):
        with pytest.raises(ValueError, match=refused):
            live_check_flight_config(check)
    with pytest.raises(ValueError, match=refused):
        NativeFlightRunner({"base_config": {**defaults(), **stop}})


def test_teacher_lineage_falls_back_to_the_assessment_that_published_the_model(manager, tmp_path):
    folder = teacher(tmp_path / "teacher")
    saved = model(tmp_path / "model")
    comparison = tmp_path / "task/validate/comparison.json"
    atomic_json(comparison, {"model": {"path": str(saved.resolve())}, "teacher": artifact_reference("teacher", folder)})
    atomic_json(saved / "model_info.json", {"validation_comparison": str(comparison)})
    assert live_flight_config(saved, policy="teacher")["controller"] == "scripted"
    atomic_json(comparison, {"model": {"path": str(tmp_path / "another")},
                             "teacher": artifact_reference("teacher", folder)})
    with pytest.raises(ValueError, match="no teacher lineage"):
        live_flight_config(saved, policy="teacher")


def test_cli_playback_submits_the_dashboard_config(manager, tmp_path, monkeypatch, capsys):
    folder = teacher(tmp_path / "teacher")
    saved = model(tmp_path / "model", folder)
    expected = live_flight_config(saved, policy="teacher", seed=20760964, steps=6000)
    monkeypatch.setattr(cli_runtime, "FlightTasks", lambda root, layout: manager)
    monkeypatch.setattr(manager.backend, "enable_existing_allocation", lambda: None, raising=False)
    code = cli_runtime.execute_cli(["--playback", str(saved), "--playback-policy", "teacher", "--seed", "20760964",
                                    "--max-steps", "6000", "--output", str(tmp_path / "out")])
    assert code == 0 and submitted(manager) == [expected]
    assert json.loads(capsys.readouterr().out)["config"] == expected
    with pytest.raises(SystemExit):
        cli_runtime.execute_cli(["--playback", str(saved), "--playback-policy", "original_bc"])
    for mistake in (["--playback-policy", "teacher"], ["--playback", str(saved), "--steps", "8000"],
                    ["--playback", str(saved), "--episodes", "2"]):
        with pytest.raises(ValueError):
            cli_runtime.execute_cli([*mistake, "--dry-run"])


def test_bc_live_flight_uses_the_recorded_case_budget_and_needs_no_readable_teacher(manager, tmp_path, monkeypatch):
    from interface import learning_requests
    folder = teacher(tmp_path / "teacher")
    saved = model(tmp_path / "model", folder)
    comparison = tmp_path / "task/validate/comparison.json"
    atomic_json(comparison, {"model": {"path": str(saved.resolve())}, "episode_budget": {"steps": 9000}})
    atomic_json(saved / "model_info.json", {"validation_comparison": str(comparison)})
    assert live_flight_config(saved)["episode_length_steps"] == 9000          # Stage 5 recorded this budget
    original = learning_requests.read_json

    def unreadable(path, default=None):
        if str(folder) in str(path) or str(comparison) == str(path):
            raise PermissionError(13, "Permission denied", str(path))
        return original(path, default)

    monkeypatch.setattr(learning_requests, "read_json", unreadable)
    config = live_flight_config(saved)
    assert config["controller"] == "bc" and config["episode_length_steps"] == json.loads(
        (saved / "bc_run_config.json").read_text())["episode_length_steps"]
    with pytest.raises(PermissionError):
        live_flight_config(saved, policy="teacher")


def test_live_flights_record_region_history_by_default_where_the_scene_has_regions(manager, tmp_path, monkeypatch):
    # The scene rule stays with run_config, which FlightTasks applies before anything is submitted.
    simple = model(tmp_path / "simple", teacher(tmp_path / "simple_teacher"))
    with pytest.raises(ValueError, match="JWST or Solar"):
        LearningTasks(manager).playback(simple, policy="teacher", region_history=True)
    assert submitted(manager) == []
    # The default follows the flown scene: a Simple teacher or BC model records nothing, a JWST flight records.
    assert live_flight_config(simple, policy="teacher")["region_history_enabled"] is False
    simple_bc = json.loads((simple / "bc_run_config.json").read_text())
    atomic_json(simple / "bc_run_config.json", {**simple_bc, "scene": "simple"})
    assert live_flight_config(simple)["region_history_enabled"] is False
    saved = model(tmp_path / "model", teacher(tmp_path / "teacher", parameters={}, scene="jwst"))
    for policy in ("bc", "teacher"):
        assert live_flight_config(saved, policy=policy)["region_history_enabled"] is True
        assert live_flight_config(saved, policy=policy, region_history=False)["region_history_enabled"] is False
    # A value saved with the model never decides a live flight; the live choice or the scene default does.
    config = json.loads((saved / "bc_run_config.json").read_text())
    atomic_json(saved / "bc_run_config.json", {**config, "region_history_enabled": False})
    assert live_flight_config(saved)["region_history_enabled"] is True
    with pytest.raises(ValueError, match="boolean"):
        live_flight_config(saved, region_history="yes")
    # The CLI --playback has the same default; --no-region-history turns it off.
    monkeypatch.setattr(cli_runtime, "FlightTasks", lambda root, layout: manager)
    monkeypatch.setattr(manager.backend, "enable_existing_allocation", lambda: None, raising=False)
    assert cli_runtime.execute_cli(["--playback", str(saved), "--output", str(tmp_path / "out")]) == 0
    assert submitted(manager) == [live_flight_config(saved)]
    run, calls = manager.list()[0], []
    monkeypatch.setattr(LearningTasks, "playback", lambda self, path, **options: calls.append(options) or run)
    assert cli_runtime.execute_cli(["--playback", str(saved), "--no-region-history",
                                    "--output", str(tmp_path / "out")]) == 0
    assert calls[-1]["region_history"] is False


def test_component_live_flight_opens_to_every_model_and_fixes_its_settings(manager, tmp_path, monkeypatch,
                                                                           fresh_support):
    folder = teacher(tmp_path / "teacher", parameters={}, scene="jwst")
    segment = {"inspection_mode": "segment_total_nbv", "segment_regions": ["mirror", "bus"]}
    saved = model(tmp_path / "unchecked", folder)          # no viewpoint goals or region check passed
    config = live_flight_config(saved, **segment)
    assert config["inspection_mode"] == "segment_total_nbv" and config["segment_regions"] == ["mirror", "bus"]
    assert config["region_history_enabled"] is True and config["continuous"] is True
    assert config["segment_coverage_target"] == .95 and config["close_up"]["trigger_step"] == -1
    # The teacher's component flight is composed by the same rule.
    assert live_flight_config(saved, policy="teacher", **segment)["controller"] == "scripted"
    monkeypatch.setattr(cli_runtime, "FlightTasks", lambda root, layout: manager)
    monkeypatch.setattr(manager.backend, "enable_existing_allocation", lambda: None, raising=False)
    assert cli_runtime.execute_cli(["--playback", str(saved), "--inspection-mode", "segment_total_nbv",
                                    "--segment-regions", "mirror", "bus", "--output", str(tmp_path / "out")]) == 0
    assert submitted(manager) == [live_flight_config(saved, **segment)]
    with pytest.raises(ValueError, match="Result operations"):            # the 95% target is fixed, not an option
        cli_runtime.execute_cli(["--playback", str(saved), "--inspection-mode", "segment_total_nbv",
                                 "--segment-regions", "mirror", "--segment-coverage-target", "0.9", "--dry-run"])


def test_bc_live_flights_never_schedule_a_close_up(manager, tmp_path):
    folder = teacher(tmp_path / "teacher")
    saved = model(tmp_path / "model", folder)
    config = json.loads((saved / "bc_run_config.json").read_text())
    atomic_json(saved / "bc_run_config.json", {**config, "close_up": {**config["close_up"], "trigger_step": 300}})
    assert live_flight_config(saved)["close_up"]["trigger_step"] == -1
    assert live_flight_config(saved)["inspection_mode"] == "total_nbv"
    teacher_config = json.loads((folder / "teacher_run_config.json").read_text())
    assert (live_flight_config(saved, policy="teacher")["close_up"]["trigger_step"]
            == teacher_config["close_up"]["trigger_step"])
