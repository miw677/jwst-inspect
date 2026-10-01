"""Constrained Optuna searches and study orchestration checks; no Isaac job is submitted."""
import json

import pytest

from autonomous.behavior_cloning.p1_automl_search import ParameterSearch
from autonomous.behavior_cloning.automl_settings import require_optuna
from autonomous.behavior_cloning.workflow import NativeFlightRunner
from autonomous.behavior_cloning.p1_automl_search import example_settings, run_study, validate_settings
from tests.autonomous.evaluation.test_flight_experiments import measured_times


def test_default_actuator_ranges_and_quantized_tpe_proposals_survive_resume(tmp_path):
    from autonomous.environment.parameter_settings import CONTROL_GRIDS, control_space

    settings = example_settings()
    assert settings['base_config']['episode_length_steps'] == 12000
    space = control_space(settings['base_config'])
    assert (space['max_thrust_n']['low'], space['max_thrust_n']['high'], space['max_thrust_n']['value']) == (3, 12, 6)
    assert (space['max_torque_nm']['low'], space['max_torque_nm']['high'], space['max_torque_nm']['value']) == (1.5, 6, 3)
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
    from interface.dashboard.dashboard_learning import validate_learning_settings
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
