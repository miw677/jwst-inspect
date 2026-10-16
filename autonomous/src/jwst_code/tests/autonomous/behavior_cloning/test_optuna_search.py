"""Constrained Optuna searches and study orchestration checks; no Isaac job is submitted."""
import json

import pytest

from autonomous.behavior_cloning.p1_automl_search import ParameterSearch
from autonomous.behavior_cloning.automl_settings import require_optuna
from interface.isaac.native_flight_runner import NativeFlightRunner
from autonomous.behavior_cloning.p1_automl_search import example_settings, run_study, validate_settings
from tests.autonomous.behavior_cloning.fixtures import measured_times


def test_default_actuator_ranges_and_quantized_tpe_proposals_survive_resume(tmp_path):
    from autonomous.environment.parameter_settings import CONTROL_GRIDS, control_space

    settings = example_settings()
    assert settings['base_config']['episode_length_steps'] == 12000
    space = control_space(settings['base_config'])
    assert (space['max_thrust_n']['low'], space['max_thrust_n']['high'], space['max_thrust_n']['value']) == (3, 12, 8)
    assert (space['max_torque_nm']['low'], space['max_torque_nm']['high'], space['max_torque_nm']['value']) == (1.5, 8, 6)
    bounds = {name: [space[name]['low'], space[name]['high']] for name in CONTROL_GRIDS}
    baseline = {name: space[name]['value'] for name in bounds}
    options = dict(bounds=bounds, baseline=baseline, budget=5, seed=13)
    path = tmp_path / 'stepped.json'
    search = ParameterSearch(path, **options)
    methods = []
    while (trial := search.ask()) is not None:
        for name, grid in CONTROL_GRIDS.items():
            value = trial['parameters'][name]
            assert bounds[name][0] <= value <= bounds[name][1]
            assert value * grid['scale'] / grid['step'] == pytest.approx(round(value * grid['scale'] / grid['step']))
        methods.append(trial['method'])
        if trial['index'] == 0:
            assert trial['parameters'] == baseline
        search.tell(trial['index'], {'objective': -trial['parameters']['max_thrust_n'], 'constraints': {'safe': 0.}})
        search = ParameterSearch(path, **options)
    assert methods == ['baseline', 'random', 'optuna_tpe', 'optuna_tpe', 'optuna_tpe']


def test_grid_endpoints_and_off_grid_settings(tmp_path):
    from autonomous.environment.parameter_settings import CONTROL_GRIDS, control_space
    from autonomous.behavior_cloning.automl_settings import suggest_parameters

    settings = example_settings()
    space = control_space(settings['base_config'])
    class UpperEndpoint:
        def suggest_float(self, name, low, high, *, step):
            assert step == CONTROL_GRIDS[name]['step']
            return high
    chosen = suggest_parameters(UpperEndpoint(), {name: space[name] for name in CONTROL_GRIDS})
    assert chosen == {name: space[name]['high'] for name in CONTROL_GRIDS}
    with pytest.raises(ValueError, match='increments of 0.05'):
        control_space(settings['base_config'], {'max_thrust_n': {'value': 6.01}})
    settings['bounds']['max_thrust_n'][0] = 3.01
    with pytest.raises(ValueError, match='increments of 0.05'):
        validate_settings(settings)
    with pytest.raises(ValueError, match='align with the control grid'):
        ParameterSearch(tmp_path / 'bad_grid.json', {'max_thrust_n': [3.01, 12]}, {'max_thrust_n': 6})
    with pytest.raises(ValueError, match='increments of 1.0'):
        control_space(example_settings()['base_config'], {'coverage_half_angle_deg': {'value': 40.5}})


def test_learning_rate_default_search_uses_ten_quantized_values():
    from autonomous.behavior_cloning.automl_settings import suggest_parameters, training_space
    from autonomous.behavior_cloning.p3_train import train_candidate
    import inspect

    rate = training_space()['learning_rate']
    assert (rate['low'], rate['high'], rate['value']) == (.0001, .001, .0003)
    assert inspect.signature(train_candidate).parameters['learning_rate'].default == rate['value']
    class Trial:
        def suggest_float(self, name, low, high, *, step):
            assert name == 'learning_rate' and step == .0001 and high / low == 10
            return .0002
    assert suggest_parameters(Trial(), {'learning_rate': rate}) == {'learning_rate': .0002}
    with pytest.raises(ValueError, match='learning_rate'):
        training_space({'learning_rate': {'high': .01}})
    for field, value in (('low', .00015), ('high', .00095), ('value', .00035)):
        with pytest.raises(ValueError, match='increments'):
            training_space({'learning_rate': {field: value}})


def test_real_training_sampler_stays_on_approved_grids_and_numeric_choices():
    """Actual Optuna distributions enforce all choices, including numeric zero regularization."""
    from autonomous.behavior_cloning.automl_settings import suggest_parameters, training_space

    optuna = require_optuna()
    space = training_space()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=43, n_startup_trials=3))
    for _ in range(24):
        trial = study.ask()
        parameters = suggest_parameters(trial, space)
        index = parameters['learning_rate'] / .0001
        assert index == pytest.approx(round(index)) and 1 <= round(index) <= 10
        for name in ('hidden_width', 'hidden_layers', 'batch_size', 'history_steps', 'weight_decay'):
            assert parameters[name] in space[name]['choices']
        study.tell(trial, abs(parameters['learning_rate'] - .0003))
    with pytest.raises(ValueError, match='weight_decay'):
        training_space({'weight_decay': {'choices': [0, True]}})
    with pytest.raises(ValueError, match='weight_decay'):
        training_space({'weight_decay': {'choices': [0, .0001, .00010]}})


def test_one_set_runs_the_starting_teacher_and_independent_validation(tmp_path):
    """A one-set budget is a measured baseline check, with a separate qualification run."""
    from interface.learning_requests import validate_learning_settings
    from autonomous.behavior_cloning.p1_automl_search import optimization_settings

    settings = validate_settings(optimization_settings(validate_learning_settings({})))
    assert settings['budget'] == settings['startup_trials'] == 1
    assert settings['base_config']['group1_scene_mode'] == 'jwst'
    calls = []
    class Measurements:
        def run(self, directory, parameters, scenarios):
            directory.mkdir()
            calls.append((parameters, scenarios))
            return measured_times(scenarios)
    result = run_study(settings, tmp_path / 'single', runner=Measurements())
    assert result['teacher_exported'] and result['best_trial'] == 0
    assert len(calls) == 2 and len(calls[0][1]) == 4
    assert calls[0][0] == calls[1][0] == settings['initial_parameters']
    assert calls[0][0]['orbit_speed_mps'] == .5
    assert {s['seed'] for s in calls[0][1]}.isdisjoint(s['seed'] for s in calls[1][1])


def test_tpe_budget_resume_and_measured_feasible_winner(tmp_path):
    options = dict(bounds={"gain": [.1, 1.]}, baseline={"gain": .8}, budget=10, startup_trials=4, seed=11)
    search = ParameterSearch(tmp_path / "study.json", **options)
    methods = []
    while (trial := search.ask()) is not None:
        assert search.ask() == trial
        gain = trial["parameters"]["gain"]
        assert .1 <= gain <= 1
        methods.append(trial["method"])
        search.tell(trial["index"], {"objective": -(gain - .4) ** 2, "constraints": {"limit": gain - .7}})
        search = ParameterSearch(tmp_path / "study.json", **options)
    assert "optuna_tpe" in methods
    assert search.best()["result"]["feasible"]
    assert search.best()["parameters"]["gain"] <= .7
    assert len(search.state["trials"]) == 10
    assert search.ask() is None
    with pytest.raises(ValueError, match="configuration changed"):
        ParameterSearch(tmp_path / "study.json", **dict(options, budget=11))


def test_failed_attempt_is_pending_and_unsafe_result_remains_observation(tmp_path):
    search = ParameterSearch(tmp_path / "study.json", {"x": [1, 2]}, {"x": 1.5}, budget=1)
    trial = search.ask()
    search.record_attempt(0, directory="attempt", error="engine crash")
    assert search.ask()["parameters"] == trial["parameters"]
    with pytest.raises(ValueError, match="finite"):
        search.tell(0, {"objective": float("nan"), "constraints": {"safety": 1.0}})
    search.tell(0, {"objective": 1000., "constraints": {"safety": 1.0}})
    assert search.best() is None and search.ask() is None


def test_missing_optional_importance_package_keeps_measured_teacher_selection(tmp_path, monkeypatch):
    """An optional chart dependency must not discard completed AutoML flight evidence."""
    search = ParameterSearch(tmp_path / 'study.json', {'gain': [.1, 1.]}, {'gain': .5}, budget=8)
    while (trial := search.ask()) is not None:
        search.tell(trial['index'], {'objective': float(trial['index']), 'constraints': {'safety': 0.}})

    def unavailable(**kwargs):
        raise ImportError('Optional sklearn package unavailable')

    monkeypatch.setattr(search.optuna.importance, 'FanovaImportanceEvaluator', unavailable)
    winner = search.best()
    assert winner['index'] == 7 and winner['result']['feasible']
    recorded = json.loads(search.path.read_text())
    assert recorded['importance'] == {}
    assert 'sklearn' in recorded['importance_error']
    assert len(recorded['trials']) == 8


def test_teacher_recovers_committed_measurement_without_another_flight(tmp_path):
    path = tmp_path / 'study.json'
    options = dict(bounds={'gain': [.1, 1.]}, baseline={'gain': .5}, budget=1)
    search = ParameterSearch(path, **options)
    search.ask()
    pending = path.read_bytes()
    search.tell(0, {'objective': 1., 'constraints': {'safe': 0.}})
    path.write_bytes(pending)
    recovered = ParameterSearch(path, **options)
    assert recovered.ask() is None
    assert recovered.best()['result']['objective'] == 1.


@pytest.mark.parametrize("scene", ["simple", "group1"])
def test_settings_validate_contract_without_rebuilding_defaults(scene, monkeypatch):
    from copy import deepcopy
    from autonomous.behavior_cloning import p1_automl_search as search

    settings = example_settings(scene=scene)
    before = deepcopy(settings)
    monkeypatch.setattr(search, "example_settings", lambda **kwargs: pytest.fail("Validation must not rebuild defaults"))
    assert validate_settings(settings) == before and settings == before
    invalid = [dict(settings, extra=1), dict(settings, schema="old"), dict(settings, physical_profile="stale")]
    missing = dict(settings)
    del missing["limits"]
    for raw in [None, missing, *invalid]:
        with pytest.raises(ValueError):
            validate_settings(raw)


def test_settings_keep_safety_out_of_search_and_validation_seeds_disjoint():
    settings = example_settings(scene="simple")
    validate_settings(settings)
    settings["bounds"]["keepout_m"] = [1, 30]
    with pytest.raises(ValueError, match="only registered"):
        validate_settings(settings)
    settings = example_settings(scene="simple")
    settings["validation_scenarios"][0]["seed"] = settings["scenarios"][0]["seed"]
    with pytest.raises(ValueError, match="disjoint"):
        validate_settings(settings)


def test_study_exports_only_a_validated_teacher_and_resumes_without_more_flights(tmp_path):
    settings = example_settings(scene="simple")
    settings.update(budget=3, startup_trials=3)
    settings["bounds"]["velocity_gain_per_s"] = [.4, 1.2]
    calls = []
    class MeasuredFixture:
        def run(self, directory, parameters, scenarios):
            directory.mkdir(parents=True)
            calls.append((parameters.copy(), scenarios))
            return measured_times(scenarios, scale=1 + abs(parameters["velocity_gain_per_s"] - .7))
    result = run_study(settings, tmp_path / "study", runner=MeasuredFixture())
    assert result["teacher_exported"]
    assert (tmp_path / "study/teacher_experiment.json").is_file()
    previous = len(calls)
    assert run_study(settings, tmp_path / "study", runner=MeasuredFixture()) == result
    assert len(calls) == previous
    assert {case["seed"] for case in calls[-1][1]}.isdisjoint({case["seed"] for case in calls[0][1]})


def test_native_runner_uses_existing_launcher_and_verifies_experiment_receipt(tmp_path):
    settings = validate_settings(example_settings(scene="simple"))
    def execute(command, **kwargs):
        assert command[:3] == ["native-python", "-m", "launchers.run_autonomous"]
        assert "--headless" not in command and "--livestream" not in command and kwargs["check"] is True
        assert "shell" not in kwargs
        from pathlib import Path
        directory = Path(command[command.index("--out-dir") + 1])
        directory.mkdir()
        plan = json.loads(Path(command[command.index("--flight-experiment") + 1]).read_text())
        report = {"schema": "jwst-flight-assessment-v1", "plan": plan, "limits": settings["limits"],
                  "mission": {"max_thrust_n": .6}, "controller_parameters": {"velocity_gain_per_s": .9},
                  "episodes": [{"objective": 1., "constraints": {"safety": 0.}} for _ in plan["scenarios"]]}
        (directory / "flight_assessment.json").write_text(json.dumps(report))
    runner = NativeFlightRunner(settings, python="native-python", execute=execute)
    result = runner.run(tmp_path / "trial", {"max_thrust_n": .6, "velocity_gain_per_s": .9}, settings["scenarios"])
    assert result["feasible"] and result["episode_count"] == 4
    with pytest.raises(ValueError, match="velocity_gain_per_s"):
        runner.run(tmp_path / "bad_gain", {"velocity_gain_per_s": 1.2}, settings["scenarios"])


def test_unqualified_baseline_stops_search_and_recovers_missing_final_receipt(tmp_path):
    """Insufficient coverage is recorded separately from instability and never exports a teacher."""
    settings = example_settings(scene="simple")
    settings["budget"] = 3
    calls = []
    class IncompleteCoverage:
        def run(self, directory, parameters, scenarios):
            calls.append(directory)
            measured = measured_times(scenarios)
            for episode in measured["episodes"]:
                episode["constraints"]["coverage"] = .2
                episode["summary"]["unique_coverage_fraction"] = .75
                episode["timings"]["coverage_seconds"] = None
                episode["feasible"] = False
            measured["constraints"]["coverage"] = .2
            measured["feasible"] = False
            return measured
    directory = tmp_path / "incomplete"
    result = run_study(settings, directory, runner=IncompleteCoverage())
    assert result["status"] == "baseline_unqualified" and not result["teacher_exported"]
    assert len(calls) == 1 and not (directory / "teacher_experiment.json").exists()
    assert result["search_result"]["evaluation_value"] is None
    rows = result["search_result"]["time_comparison"]
    assert all(row["quality_pass"] and row["coverage"] == .75 for row in rows)
    (directory / "result.json").unlink()
    assert run_study(settings, directory, runner=IncompleteCoverage()) == result
    assert len(calls) == 1 and (directory / "result.json").is_file()


def test_teacher_selection_uses_time_ratios_even_when_reward_prefers_baseline(tmp_path):
    """Both optimization and held-out qualification retain reward only as auxiliary evidence."""
    settings = example_settings(scene="simple")
    settings["budget"] = 2
    calls = []
    initial = {}
    class TimedMeasurements:
        def run(self, directory, parameters, scenarios):
            calls.append((parameters.copy(), scenarios))
            if not initial:
                initial.update(parameters)
            baseline = parameters == initial
            return measured_times(scenarios, scale=1 if baseline else .9,
                                  reward=100000 if baseline else -100000)
    result = run_study(settings, tmp_path / "timed", runner=TimedMeasurements())
    assert result["teacher_exported"] and result["best_trial"] == 1
    assert result["search_result"]["evaluation_value"] == pytest.approx(.9)
    assert result["search_result"]["policy_reward"] == -100000
    assert len(calls) == 4
    assert calls[-2][1] == calls[-1][1]


@pytest.mark.parametrize("scene", ["group1", "simple"])
def test_variable_teacher_speeds_respect_sampled_ceiling_and_scene_grid_after_resume(tmp_path, scene):
    """Actual TPE proposals search all three speeds and preserve conditional limits across restarts."""
    from autonomous.behavior_cloning.p1_automl_search import (
        TEACHER_SPEED_DEPENDENCIES, teacher_control_space,
    )
    from autonomous.environment.parameter_settings import control_grid

    settings = validate_settings(example_settings(scene=scene))
    space = teacher_control_space(settings["base_config"])
    baseline = {name: item["value"] for name, item in space.items()}
    assert baseline["orbit_speed_mps"] == .5
    assert settings["schema"] == "jwst-scripted-tuning-v8"
    assert settings["base_config"]["schema"] == "jwst-run-config-v11"
    assert "fixed_parameters" not in settings
    options = dict(bounds=settings["bounds"], baseline=baseline, budget=16, seed=19,
                   dependencies=TEACHER_SPEED_DEPENDENCIES, scene=scene)
    path = tmp_path / "conditional.json"
    search = ParameterSearch(path, **options)
    ceilings, orbit_speeds = set(), set()
    while (trial := search.ask()) is not None:
        parameters = trial["parameters"]
        if trial["index"] == 0:
            assert parameters == baseline
        ceilings.add(parameters["velocity_limit_mps"])
        orbit_speeds.add(parameters["orbit_speed_mps"])
        frozen = next(item for item in search.study.trials if item.number == trial["number"])
        assert frozen.params["orbit_speed_mps"] == pytest.approx(parameters["orbit_speed_mps"])
        for name in ("approach_speed_mps", "orbit_speed_mps", "abort_speed_mps"):
            grid = control_grid(name, scene=scene)
            assert parameters[name] <= parameters["velocity_limit_mps"]
            assert parameters[name] / grid["step"] == pytest.approx(round(parameters[name] / grid["step"]))
            if scene == "group1":
                assert grid["step"] == .1
        search.tell(trial["index"], {"objective": -parameters["max_thrust_n"], "constraints": {"safe": 0.0}})
        search = ParameterSearch(path, **options)
    assert len(ceilings) > 1 and .5 in orbit_speeds and len(orbit_speeds) > 1
    assert "fixed_parameters" not in search.state["settings"]
    assert search.state["settings"]["dependencies"]["orbit_speed_mps"] == "velocity_limit_mps"
    changed = {**options, "dependencies": {name: parent for name, parent in TEACHER_SPEED_DEPENDENCIES.items()
                                           if name != "orbit_speed_mps"}}
    with pytest.raises(ValueError, match="configuration changed"):
        ParameterSearch(path, **changed)


@pytest.mark.parametrize("speed", [.4, .5, .6])
def test_teacher_inspection_speed_is_an_editable_search_start(speed):
    from autonomous.behavior_cloning.p1_automl_search import optimization_settings
    from interface.learning_requests import validate_learning_settings

    options = validate_learning_settings({"parameter_space": {
        "orbit_speed_mps": {"value": speed, "low": .4, "high": .7},
    }})
    settings = validate_settings(optimization_settings(options))
    assert settings["initial_parameters"]["orbit_speed_mps"] == speed
    assert settings["bounds"]["orbit_speed_mps"] == [.4, .7]
    assert "fixed_parameters" not in settings


@pytest.mark.parametrize("override", [
    {"orbit_speed_mps": {"value": .45}},
    {"orbit_speed_mps": {"value": .5, "low": .5, "high": .5}},
    {"orbit_speed_mps": {"value": .6, "low": .6}, "velocity_limit_mps": {"low": .4}},
    {"velocity_limit_mps": {"value": .5}},
])
def test_teacher_rejects_off_grid_speed_and_inconsistent_search_bounds(override):
    from interface.learning_requests import validate_learning_settings

    with pytest.raises(ValueError):
        validate_learning_settings({"parameter_space": override})


def test_old_search_schema_requires_a_new_study_without_rewriting_settings():
    settings = example_settings()
    settings["schema"] = "jwst-scripted-tuning-v7"
    before = json.dumps(settings, sort_keys=True)
    with pytest.raises(ValueError, match="new study"):
        validate_settings(settings)
    assert json.dumps(settings, sort_keys=True) == before


def test_natural_minimum_ceiling_uses_real_singleton_optuna_distributions(tmp_path):
    """A selected Group 1 ceiling of .4 naturally collapses the orbit and ceiling search intervals."""
    from autonomous.behavior_cloning.p1_automl_search import teacher_control_space

    settings = example_settings(scene="group1")
    config = settings["base_config"]
    config["mission"]["velocity_limit_mps"] = .4
    config["scripted"].update(approach_speed_mps=.4, orbit_speed_mps=.4, abort_speed_mps=.4)
    space = teacher_control_space(config)
    settings["bounds"] = {name: [item["low"], item["high"]] for name, item in space.items()}
    assert settings["bounds"]["orbit_speed_mps"] == settings["bounds"]["velocity_limit_mps"] == [.4, .4]
    calls = []
    class Measurements:
        def run(self, directory, parameters, scenarios):
            calls.append(parameters)
            assert parameters["orbit_speed_mps"] == parameters["velocity_limit_mps"] == .4
            assert parameters["approach_speed_mps"] <= .4 and parameters["abort_speed_mps"] <= .4
            return measured_times(scenarios)
    settings["budget"] = 2
    directory = tmp_path / "minimum_ceiling"
    result = run_study(settings, directory, runner=Measurements())
    assert result["teacher_exported"] and len(calls) >= 3
    recorded = json.loads((directory / "search.json").read_text())
    assert recorded["settings"]["bounds"]["orbit_speed_mps"] == [.4, .4]
    exported = json.loads((directory / "teacher_experiment.json").read_text())
    assert exported["parameters"]["orbit_speed_mps"] == exported["parameters"]["velocity_limit_mps"] == .4
    study = require_optuna().load_study(study_name="teacher", storage="sqlite:///" + (directory / "search.sqlite3").as_posix())
    for trial in study.trials:
        for name in ("orbit_speed_mps", "velocity_limit_mps"):
            assert trial.params[name] == trial.distributions[name].low == trial.distributions[name].high == .4


def test_sampled_ceiling_between_scene_grid_points_floors_all_speed_distributions(tmp_path):
    from autonomous.behavior_cloning.p1_automl_search import TEACHER_SPEED_DEPENDENCIES

    bounds = {"velocity_limit_mps": [.51, .59], "approach_speed_mps": [.1, .7],
              "orbit_speed_mps": [.4, .7], "abort_speed_mps": [.1, .7]}
    baseline = {name: .5 for name in TEACHER_SPEED_DEPENDENCIES} | {"velocity_limit_mps": .55}
    search = ParameterSearch(tmp_path / "floor.json", bounds, baseline, budget=5, scene="group1",
                             dependencies=TEACHER_SPEED_DEPENDENCIES)
    while (trial := search.ask()) is not None:
        frozen = next(item for item in search.study.trials if item.number == trial["number"])
        assert .51 <= trial["parameters"]["velocity_limit_mps"] <= .59
        for name in TEACHER_SPEED_DEPENDENCIES:
            assert frozen.distributions[name].high == .5
            assert trial["parameters"][name] <= .5
        search.tell(trial["index"], {"objective": 1., "constraints": {"safe": 0.}})


def test_batch_proposals_recover_out_of_order_results_and_keep_baseline_alone(tmp_path):
    options = dict(bounds={"gain": [0., 1.]}, baseline={"gain": .5}, budget=6, batch_size=3)
    path = tmp_path / "batch.json"
    search = ParameterSearch(path, **options)
    baseline = search.ask_batch(3)
    assert [t["index"] for t in baseline] == [0]
    assert search.ask_batch(3) == baseline
    search.tell(0, {"objective": 0., "constraints": {"safe": 0.}})
    batch = search.ask_batch(3)
    assert [t["index"] for t in batch] == [1, 2, 3]
    assert len({t["number"] for t in batch}) == 3
    search.tell(2, {"objective": 2., "constraints": {"safe": 0.}})
    resumed = ParameterSearch(path, **options)
    assert resumed.ask_batch(3) == [batch[0], batch[2]]
    resumed.tell(3, {"objective": 3., "constraints": {"safe": 0.}})
    resumed.tell(1, {"objective": 1., "constraints": {"safe": 0.}})
    tail = resumed.ask_batch(3)
    assert [t["index"] for t in tail] == [4, 5]
    for t in tail:
        resumed.tell(t["index"], {"objective": 1., "constraints": {"safe": 0.}})
    assert resumed.ask_batch(3) == []
    assert resumed.best()["index"] == 3


def test_batch_study_uses_measured_baseline_before_batched_candidates(tmp_path):
    settings = example_settings(scene="simple")
    settings.update(budget=6, search_batch_size=3)
    calls = []
    class Runner:
        def run(self, directory, parameters, scenarios):
            calls.append(("single", len(scenarios)))
            return measured_times(scenarios)
        def run_batch(self, trials, scenarios):
            calls.append(("batch", len(trials)))
            return [measured_times(scenarios, scale=.9) for _ in trials]
    result = run_study(settings, tmp_path / "study", runner=Runner())
    assert result["teacher_exported"]
    assert calls[:3] == [("single", 4), ("batch", 3), ("batch", 2)]
    assert calls[3:] == [("single", 8), ("single", 8)]


def test_gpu_search_qualifies_teacher_on_independent_gpu_cases(tmp_path):
    calls = []

    class Runner:
        def __init__(self, backend):
            self.settings = {'flight_backend': backend}

        def run(self, directory, parameters, scenarios):
            calls.append((self.settings['flight_backend'], {case['seed'] for case in scenarios}))
            return measured_times(scenarios)

    settings = example_settings(scene='simple')
    settings['budget'] = 1
    result = run_study(settings, tmp_path / 'study', runner=Runner('gpu_batch'))
    assert result['teacher_exported']
    assert [backend for backend, _ in calls] == ['gpu_batch', 'gpu_batch']
    assert [len(seeds) for _, seeds in calls] == [4, 8]
    assert calls[0][1].isdisjoint(calls[1][1])
    assert result['validation']['execution'] == {'search_backend': 'gpu_batch', 'validation_backend': 'gpu_batch'}
