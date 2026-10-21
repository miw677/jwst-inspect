"""CLI parity, SSH argument safety, artifact inheritance and scheduler integration without GPU execution."""
from argparse import Namespace
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.environment.parameter_settings import CONTROL_PARAMETERS, control_space
from autonomous.behavior_cloning.p1_automl_search import optimization_settings, validate_settings
from autonomous.behavior_cloning.p5_region_checks import REGION_CHECK_STEPS
from interface import cli_runtime as cli
from interface.run_config import REWARD_RANGES, defaults, validate_config
from interface.learning_tasks import LearningTasks
from interface.learning_requests import validate_learning_settings
from launchers import run_cli


def flight(*argv, saved=None):
    """Resolve actual public flags without starting a worker."""
    return cli.flight_config(vars(cli.build_parser().parse_args(argv)), {} if saved is None else saved)


def same_request(preview, expected):
    """A CLI preview holds the shared prepared request; its dry-run adds only the partition check fields."""
    checked = {key: value for key, value in preview["time_budget"].items() if not key.startswith("partition_")}
    return checked == expected["time_budget"] and all(
        preview[key] == value for key, value in expected.items() if key != "time_budget")


@pytest.fixture(autouse=True)
def isolated_learning_history(monkeypatch):
    """CLI requests read only the test's output root, never the account's real history or GPU allocation."""
    monkeypatch.setattr("interface.learning_tasks.learning_history_roots", lambda: [])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


@pytest.mark.parametrize('mode', ['headless', 'webrtc'])
@pytest.mark.parametrize('option,expected', [('A', 'optionA'), ('B', 'optionB'), ('both', 'both')])
def test_cli_capture_option_matches_dashboard_and_overrides_saved_selection(mode, option, expected):
    config = flight('--mode', mode, '--group2-option', option, saved={'capture': {'option': 'both'}})
    assert config['capture']['option'] == expected
    assert config['capture']['semantic_gt'] is (expected != 'optionA')
    assert flight('--mode', mode, saved={'capture': {'option': option}})['capture']['option'] == expected
    with pytest.raises(ValueError, match='U2 handoff requires Option A'):
        flight('--mode', mode, '--group2-option', 'B', '--u2-handoff')


@pytest.mark.parametrize('scene', ['roman', 'simple'])
@pytest.mark.parametrize('selector', [['--group2-option', 'A'], ['--set', 'capture.option="A"']])
def test_real_cli_saved_b_changes_scene_and_capture_before_final_validation(tmp_path, scene, selector):
    """Exercise the executable dry-run path; no task manager, worker or GPU job is created."""
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    saved = tmp_path / 'saved.json'
    saved.write_text(json.dumps({'capture': {'option': 'B'}}), encoding='utf-8')
    output = tmp_path / 'must-not-be-created'
    result = subprocess.run([sys.executable, '-B', str(Path(run_cli.__file__).resolve()), '--local',
                             '--config', str(saved), '--scene', scene, *selector,
                             '--output', str(output), '--dry-run'], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    actual = json.loads(result.stdout)['config']
    expected = validate_config({'scene': 'simple' if scene == 'simple' else 'group1',
                                'group1_scene_mode': 'jwst' if scene == 'simple' else scene,
                                'capture': {'option': 'A'}})
    native_args = build_parser().parse_args([
        '--scene-source', expected['scene'], '--group1-scene-mode', expected['group1_scene_mode'],
        '--group2-option', 'A'])
    native_args.livestream = 2
    assert actual == expected == apply_to_args(native_args)
    assert not output.exists()
    assert json.loads(saved.read_text()) == {'capture': {'option': 'B'}}


@pytest.mark.parametrize('scene_flags', [['--scene', 'roman'], ['--group1-scene-mode', 'roman']])
def test_scene_capture_edits_keep_migration_and_last_set_precedence(scene_flags):
    legacy = {'schema': 'jwst-run-config-v10', 'capture': {'semantic_gt': True}}
    assert flight(*scene_flags, '--group2-option', 'A', saved=legacy)['capture']['option'] == 'optionA'
    for capture in ({'option': 'B'}, {'option': 'both'}, {'semantic_gt': True}):
        with pytest.raises(ValueError, match='Semantic GT'):
            flight(*scene_flags, saved={'capture': capture})
    final = flight(*scene_flags, '--group2-option', 'A', '--set', 'capture.option="B"',
                   '--set', 'group1_scene_mode="jwst"', saved=legacy)
    assert final['group1_scene_mode'] == 'jwst' and final['capture']['option'] == 'optionB'
    with pytest.raises(ValueError, match='Semantic GT'):
        flight(*scene_flags, '--group2-option', 'A', '--set', 'capture.option="B"', saved=legacy)
    with pytest.raises(ValueError, match='Semantic GT'):
        flight('--scene', 'jwst', '--group2-option', 'A',
               saved={'group1_scene_mode': 'roman', 'capture': {'option': 'B'}})


def test_scene_switch_preserves_explicit_saved_physics_and_rejects_regional_roman():
    saved = validate_config({'capture': {'option': 'B'}})
    before = deepcopy(saved)
    with pytest.raises(ValueError, match=r'mission.max_thrust_n'):
        flight('--scene', 'simple', '--group2-option', 'A', saved=saved)
    assert saved == before
    with pytest.raises(ValueError, match='Segment NBV requires'):
        flight('--scene', 'roman', '--group2-option', 'A', '--inspection-mode', 'segment_total_nbv',
               '--segment-regions', 'mirror', saved=saved)


@pytest.mark.parametrize('mode', ['headless', 'webrtc'])
def test_optional_history_flags_preserve_saved_choice_and_match_shared_config(mode):
    assert flight('--mode', mode)['region_history_enabled'] is False
    assert flight('--mode', mode, '--region-history')['region_history_enabled'] is True
    assert flight('--mode', mode, saved={'region_history_enabled': True})['region_history_enabled'] is True
    assert flight('--mode', mode, '--no-region-history', saved={'region_history_enabled': True})['region_history_enabled'] is False
    assert flight('--mode', mode, '--set', 'region_history_enabled=true')['region_history_enabled'] is True
    active = flight('--mode', mode, '--inspection-mode', 'segment_total_nbv', '--segment-regions', 'mirror')
    assert active['region_history_enabled'] is False and active['inspection_mode'] == 'segment_total_nbv'
    inactive = flight('--mode', mode, '--segment-regions', 'invalid-unused-draft')
    assert inactive['inspection_mode'] == 'total_nbv' and inactive['region_history_enabled'] is False


@pytest.mark.parametrize('mode', ['headless', 'webrtc'])
def test_segment_flags_reach_the_same_worker_config_as_dashboard(mode):
    actual = flight('--mode', mode, '--scene', 'jwst', '--inspection-mode', 'segment_total_nbv',
                    '--segment-regions', 'bus', 'solar_array', '--segment-coverage-target', '0.95',
                    '--capture-semantic-gt')
    expected = validate_config({'inspection_mode': 'segment_total_nbv', 'segment_regions': ['bus', 'solar_array'],
                               'segment_coverage_target': .95, 'capture': {'semantic_gt': True}})
    for name in ('inspection_mode', 'segment_regions', 'segment_planning_mode',
                 'segment_completion_rule', 'segment_coverage_target', 'inspection_task_semantics'):
        assert actual[name] == expected[name]
    assert actual['capture']['semantic_gt'] is True


@pytest.mark.parametrize('flag,value', [('--segment-planning-mode', 'global'),
                                        ('--segment-completion-rule', 'aggregate')])
def test_cli_rejects_retired_component_workflows(flag, value):
    with pytest.raises(ValueError, match='retired'):
        flight('--inspection-mode', 'segment_total_nbv', flag, value)


def test_live_cli_switches_modes_through_shared_control_without_launching(monkeypatch, tmp_path, capsys):
    from interface.flight_control import FlightControl

    identity = '20261015_1200_scripted_headless_1234'
    metrics = tmp_path / 'metrics'
    latest = {'episode_id': 7, 'phase': 'inspect', 'inspection_mode': 'total_nbv',
              'region_inspection_available': True, 'control_mode': 'automatic',
              'close_up_active': False, 'propellant_reserve_active': False}
    atomic_json(metrics / 'status.json', {'state': 'running', 'latest': latest})
    def control(run_id, command, **parameters):
        assert run_id == identity
        return {'request_id': FlightControl.request(metrics, command, **parameters)}
    monkeypatch.setattr(cli, 'FlightTasks', lambda *args, **kwargs: SimpleNamespace(control=control))
    previous = None
    for mode in ('segment_total_nbv', 'total_nbv', 'segment_total_nbv', 'total_nbv'):
        arguments = ['--output', str(tmp_path), '--command', 'inspection_task', '--run-id', identity,
                     '--command-arg', 'mode=' + mode]
        if mode == 'segment_total_nbv':
            arguments += ['--command-arg', 'regions=mirror,bus', '--command-arg', 'coverage_target=0.95']
        assert cli.execute_cli(arguments) == 0
        request = json.loads((metrics / 'control.json').read_text())['flight_request']
        assert request['parameters']['mode'] == mode and request['episode_id'] == 7
        assert request['id'] != previous
        assert json.loads(capsys.readouterr().out)['request_id'] == request['id']
        previous = request['id']
        latest['inspection_mode'] = mode
        atomic_json(metrics / 'status.json', {'state': 'running', 'latest': latest})


def test_live_cli_history_toggle_uses_boolean_and_shared_worker_command(monkeypatch, tmp_path, capsys):
    from interface.flight_control import FlightControl

    metrics = tmp_path / 'metrics'
    identity = '20261015_1200_scripted_headless_5678'
    latest = {'episode_id': 2, 'phase': 'inspect', 'inspection_mode': 'total_nbv',
              'region_inspection_available': True, 'region_history_enabled': False, 'control_mode': 'automatic',
              'close_up_active': False, 'propellant_reserve_active': False}
    atomic_json(metrics / 'status.json', {'state': 'running', 'latest': latest})
    def control(run_id, command, **parameters):
        assert run_id == identity
        return {'request_id': FlightControl.request(metrics, command, **parameters)}
    monkeypatch.setattr(cli, 'FlightTasks', lambda *args, **kwargs: SimpleNamespace(control=control))
    for enabled in (True, False):
        assert cli.execute_cli(['--output', str(tmp_path), '--command', 'region_history',
            '--run-id', identity, '--command-arg', 'enabled=' + str(enabled).lower()]) == 0
        request = json.loads((metrics / 'control.json').read_text())['flight_request']
        assert request['command'] == 'region_history' and request['parameters'] == {'enabled': enabled}
        assert request['episode_id'] == 2
        assert json.loads(capsys.readouterr().out)['request_id'] == request['id']


@pytest.mark.parametrize('mode, keep, closes', [('webrtc', False, True), ('webrtc', True, False), ('headless', False, False)])
def test_waited_streamed_flights_close_their_session_unless_kept(monkeypatch, tmp_path, capsys, mode, keep, closes):
    """A streamed worker holds its GPU slices for another flight until the session is closed; an unattended
    capture flight has nobody to close it, so --wait closes it when the flight ends unless --keep-session."""
    calls = []

    class Manager:
        backend = SimpleNamespace(enable_existing_allocation=lambda: None)
        # After the close request the worker is still finalizing the flight's deliverables, then it leaves.
        session_states = iter(['running', 'running', 'closed'])

        def poll(self):
            pass

        def start(self, config):
            return {'id': 'run-1', 'children': [{'state': 'queued', 'status': {'state': 'queued'}}]}

        def get(self, run_id):
            assert run_id == 'run-1'
            item = {'children': [{'state': 'completed', 'status': {'state': 'completed'}, 'stream_host': None, 'signal_port': None}]}
            if ('run-1', 'close_session') in calls:
                item['session'] = {'state': next(self.session_states, 'closed')}
            return item

        def control(self, run_id, command, **parameters):
            calls.append((run_id, command))
            return {'request_id': 'close-1'}

    monkeypatch.setattr(cli, 'FlightTasks', lambda *args, **kwargs: Manager())
    monkeypatch.setattr(cli, 'LearningTasks', lambda manager: SimpleNamespace())
    monkeypatch.setattr(cli.time, 'sleep', lambda _: None)
    argv = ['--output', str(tmp_path), '--controller', 'scripted', '--mode', mode, '--wait'] + (['--keep-session'] if keep else [])
    assert cli.execute_cli(argv) == 0
    assert (('run-1', 'close_session') in calls) is closes
    out = capsys.readouterr().out
    assert ('"close_session"' in out) is closes
    # --wait returns only once the worker has left: the session is polled until it reads closed.
    assert ('"session": "closed"' in out) is closes


def test_waiting_on_a_reused_live_session_watches_and_closes_the_flight_it_started(monkeypatch, tmp_path, capsys):
    """A reused session flies the request as a new run; its previous run is already finished and must not be closed."""
    calls = []

    class Manager:
        backend = SimpleNamespace(enable_existing_allocation=lambda: None)
        # The worker takes the pending start, then the new run becomes the session's current run.
        sessions = iter([{'state': 'starting', 'start_pending': True, 'current_run_id': 'run-1'},
                         {'state': 'running', 'current_run_id': 'run-2'}])

        def poll(self):
            pass

        def start(self, config):
            return {'id': 'run-1', 'session': {'state': 'starting', 'start_pending': True, 'current_run_id': 'run-1'},
                    'children': [{'state': 'completed', 'status': {'state': 'completed'}}]}

        def get(self, run_id):
            if run_id == 'run-1':
                return {'session': next(self.sessions)}
            closed = (run_id, 'close_session') in calls
            return {'session': {'state': 'closed' if closed else 'running'},
                    'children': [{'state': 'completed', 'status': {'state': 'completed'}, 'stream_host': None,
                                  'signal_port': None}]}

        def control(self, run_id, command, **parameters):
            calls.append((run_id, command))
            return {'request_id': 'close-1'}

    monkeypatch.setattr(cli, 'FlightTasks', lambda *args, **kwargs: Manager())
    monkeypatch.setattr(cli, 'LearningTasks', lambda manager: SimpleNamespace())
    monkeypatch.setattr(cli.time, 'sleep', lambda _: None)
    assert cli.execute_cli(['--output', str(tmp_path), '--controller', 'scripted', '--mode', 'webrtc', '--wait']) == 0
    assert calls == [('run-2', 'close_session')]


def test_ctrl_c_while_waiting_leaves_the_flight_and_its_session_alone(monkeypatch, tmp_path, capsys):
    calls = []
    manager = SimpleNamespace(backend=SimpleNamespace(enable_existing_allocation=lambda: None), poll=lambda: None,
                              start=lambda config: {'id': 'run-1', 'children': [{'state': 'queued'}]},
                              control=lambda run_id, command, **parameters: calls.append((run_id, command)))
    monkeypatch.setattr(cli, 'FlightTasks', lambda *args, **kwargs: manager)
    monkeypatch.setattr(cli, 'LearningTasks', lambda manager: SimpleNamespace())
    monkeypatch.setattr(cli, '_watch', lambda *args, **kwargs: None)        # Ctrl+C stopped watching
    assert cli.execute_cli(['--output', str(tmp_path), '--controller', 'scripted', '--mode', 'webrtc', '--wait']) == 0
    assert calls == []


@pytest.mark.parametrize('mode', ['headless', 'webrtc'])
def test_u2_flags_and_generic_edits_share_saved_configuration(mode):
    assert flight('--mode', mode)['u2_handoff'] is False
    assert flight('--mode', mode, saved={'u2_handoff': True})['u2_handoff'] is True
    assert flight('--mode', mode, '--no-u2-handoff')['u2_handoff'] is False
    assert flight('--mode', mode, '--u2-handoff', saved={'u2_handoff': False})['u2_handoff'] is True
    assert flight('--mode', mode, '--set', 'u2_handoff=false')['u2_handoff'] is False
    assert flight('--mode', mode, '--set', 'u2_handoff=true')['u2_handoff'] is True
    assert flight('--mode', mode, '--no-u2-handoff', saved={'u2_handoff': True})['u2_handoff'] is False
    assert flight('--mode', mode, '--u2-handoff', '--set', 'u2_handoff=false')['u2_handoff'] is False


@pytest.mark.parametrize('stage', ['all', 'dagger', 'validate'])
@pytest.mark.parametrize('flags,expected', [([], False), (['--u2-handoff'], True),
    (['--no-u2-handoff'], False), (['--set', 'u2_handoff=true'], True),
    (['--u2-handoff', '--set', 'u2_handoff=false'], False)])
def test_learning_u2_choice_reaches_shared_settings(stage, flags, expected):
    args = vars(cli.build_parser().parse_args(['--stage', stage, *flags]))
    body = cli.learning_body(args, {})
    if expected:
        with pytest.raises(ValueError, match='GPU batch.*U2'):
            validate_learning_settings(body['settings'])
    else:
        assert validate_learning_settings(body['settings'])['u2_handoff'] is False
    assert not body['inputs']


def test_live_manual_command_forwards_json_without_launching(monkeypatch, tmp_path, capsys):
    calls = []
    task_id = "20261002_1200_scripted_headless_1234"
    manager = SimpleNamespace(control=lambda *args, **kwargs: calls.append((args, kwargs)) or {"ok": True})
    monkeypatch.setattr(cli, "FlightTasks", lambda *args, **kwargs: manager)
    assert cli.execute_cli(["--output", str(tmp_path), "--command", "manual_input", "--run-id", task_id,
                            "--command-params", '{"move":[0,1,0],"duration_s":0.5}']) == 0
    assert calls == [((task_id, "manual_input"), {"move": [0, 1, 0], "duration_s": .5})]
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert cli.execute_cli(["--output", str(tmp_path), "--command", "manual_input", "--run-id", task_id,
                            "--command-arg", "move=0,1,0", "--command-arg", "duration_s=0.5"]) == 0
    assert calls[-1] == ((task_id, "manual_input"), {"move": [0., 1., 0.], "duration_s": .5})
    with pytest.raises(ValueError, match="requires --command"):
        cli.execute_cli(["--stage", "train", "--command-params", "{}", "--dry-run"])
    with pytest.raises(ValueError, match="JSON object"):
        cli.execute_cli(["--command", "manual", "--run-id", task_id, "--command-params", "[]", "--dry-run"])


@pytest.mark.parametrize("flags,expected", [
    (["fill_brightness=1.75"], {"fill_brightness": 1.75}),
    (["fill_negative_x_brightness=0.5"], {"fill_negative_x_brightness": .5}),
    (["fill_brightness=1", "fill_positive_z_brightness=1.5"],
     {"fill_brightness": 1., "fill_positive_z_brightness": 1.5}),
])
def test_live_lighting_cli_preserves_group_and_direction_arguments(monkeypatch, tmp_path, flags, expected):
    calls = []
    task_id = "20261002_1200_scripted_headless_1234"
    manager = SimpleNamespace(control=lambda *args, **kwargs: calls.append((args, kwargs)) or {"ok": True})
    monkeypatch.setattr(cli, "FlightTasks", lambda *args, **kwargs: manager)
    arguments = ["--output", str(tmp_path), "--command", "lighting", "--run-id", task_id]
    for flag in flags:
        arguments += ["--command-arg", flag]
    assert cli.execute_cli(arguments) == 0
    assert calls == [((task_id, "lighting"), expected)]


def teacher(directory, *, continuous=False, scenarios=None, scene="simple"):
    """Qualified metadata fixture, with no claim of measured native physics (viewpoint needs the JWST scene)."""
    options = {"scene": scene, "continuous": continuous}
    if scenarios is not None:
        options["scenarios"] = scenarios
        options["validation_episodes"] = 2 * len(scenarios)
    settings = optimization_settings(validate_learning_settings(options))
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
    assert actual["survey_mode"] == "directional" and actual["inspection_mode"] == "total_nbv"


def test_region_mode_uses_shared_config_and_old_run_retains_directional_navigation():
    assert flight('--set', 'survey_mode="directional"')['survey_mode'] == 'directional'
    old = defaults()
    old.pop('survey_mode')
    assert flight(saved=old)['survey_mode'] == 'directional'
    args = vars(cli.build_parser().parse_args(['--stage', 'optimize', '--learning-set', 'survey_mode="directional"']))
    body = cli.learning_body(args, {})
    settings = optimization_settings(validate_learning_settings(body['settings']))
    assert settings['base_config']['survey_mode'] == 'directional'


@pytest.mark.parametrize('target', ['whole', 'mirror', 'sunshield'])
@pytest.mark.parametrize('scene', ['jwst', 'roman', 'solar'])
@pytest.mark.parametrize('mode', ['headless', 'webrtc'])
def test_inspection_target_is_identical_in_cli_dashboard_and_worker(target, scene, mode):
    from interface.run_config import apply_to_args, mission_config
    from launchers.run_autonomous import build_parser
    from autonomous.environment.definitions import FreeFlyerConfig
    if scene == 'roman' and target != 'whole':
        with pytest.raises(ValueError, match='JWST or Solar'):
            flight('--scene', scene, '--mode', mode, '--inspection-target', target)
        return
    config = flight('--scene', scene, '--mode', mode, '--inspection-target', target)
    expected = validate_config({'scene': 'group1', 'group1_scene_mode': scene,
                                'stream': mode == 'webrtc', 'inspection_target': target})
    assert config == expected
    native = build_parser().parse_args([])
    worker_config = apply_to_args(native, raw_config=config)
    mission = mission_config(FreeFlyerConfig(), worker_config)
    assert mission.inspection_target == 'whole' and native.inspection_target == 'whole'
    if target != 'whole':
        assert mission.inspection_mode == 'segment_total_nbv' and mission.segment_regions == (target,)
    assert flight(saved=config)['inspection_mode'] == config['inspection_mode']
    assert flight('--inspection-target', 'whole', saved=config)['inspection_target'] == 'whole'


def test_regional_cli_rejects_unsupported_tasks_instead_of_ignoring_the_target():
    for extra, message in [(['--scene', 'simple'], 'JWST or Solar'),
                           (['--controller', 'ppo'], 'Scripted or BC'),
                           (['--require-green'], 'require_green')]:
        with pytest.raises(ValueError, match=message):
            saved = {'controller': 'ppo', 'checkpoint': '/fixture/model.pt'} if 'ppo' in extra else None
            flight('--inspection-target', 'mirror', *extra, saved=saved)
    # BC is structurally allowed; the model's component capability is checked when the flight launches.
    bc = flight('--inspection-target', 'mirror', saved={'controller': 'bc', 'checkpoint': '/fixture/policy.pt'})
    assert bc['controller'] == 'bc' and bc['inspection_mode'] == 'segment_total_nbv'
    args = vars(cli.build_parser().parse_args(['--stage', 'all', '--inspection-target', 'mirror']))
    with pytest.raises(ValueError, match='inspection_target'):
        cli.learning_body(args, {})
    old = defaults()
    old.pop('inspection_target')
    assert flight(saved=old)['inspection_target'] == 'whole'
    old['survey_mode'] = 'directional'
    restored = flight('--inspection-target', 'mirror', saved=old)
    assert restored['segment_regions'] == ['mirror'] and restored['inspection_mode'] == 'segment_total_nbv'
    from launchers.run_autonomous import build_parser
    from interface.run_config import apply_to_args
    native = build_parser().parse_args(['--inspection-target', 'mirror', '--require-green'])
    with pytest.raises(ValueError, match='require-green'):
        apply_to_args(native)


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


@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_saved_segment_can_switch_to_noncontinuous_total_with_shared_config(mode):
    """Resolve both explicit flags together before checking the new inspection mode's constraints."""
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    saved = validate_config({"inspection_mode": "segment_total_nbv", "segment_regions": ["mirror"]})
    original = deepcopy(saved)
    flags = ["--inspection-mode", "total_nbv", "--no-continuous"]
    actual = flight("--mode", mode, *flags, saved=saved)
    native_args = build_parser().parse_args(flags)
    native_args.livestream = 2 if mode == "webrtc" else 0
    native = apply_to_args(native_args, raw_config=saved)
    dashboard = validate_config({**saved, "inspection_mode": "total_nbv", "continuous": False,
                                 "stream": mode == "webrtc"})
    assert actual == native == dashboard
    assert saved == original
    with pytest.raises(ValueError, match="Segment NBV requires continuous inspection"):
        flight("--mode", mode, "--no-continuous", saved=saved)


@pytest.mark.parametrize("name", list(CONTROL_PARAMETERS))
def test_every_registered_control_has_an_effective_cli_option(name):
    expected = defaults()
    value = control_space(expected)[name]["low"]
    expected = validate_config({CONTROL_PARAMETERS[name][0]: {name: value}})
    assert flight("--" + name.replace("_", "-"), str(value)) == expected


@pytest.mark.parametrize('name', ['approach-speed', 'inspection-speed', 'abort-speed'])
def test_unified_cli_rejects_explicit_speed_above_selected_ceiling(name):
    with pytest.raises(ValueError, match='must not exceed mission.velocity_limit_mps'):
        flight('--speed-limit', '.5', '--' + name, '.6')
    assert flight('--speed-limit', '.55')['scripted']['abort_speed_mps'] == .5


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
    assert item["stages"] == ["optimize", "collect", "train", "dagger", "validate"]     # DAgger is on by default
    assert item["settings"] == validate_learning_settings({})
    assert item["settings"]["flight_backend"] == "gpu_batch" and item["purpose"] == "training"
    assert item["time_budget"]["source"] == "automatic"
    assert item["effective_flight_config"]["continuous"] is True and not root.exists()
    # The CLI's default pipeline is the request the shared preparation builds, with the same per-stage times.
    shared = cli.prepare_learning_request({"stage": "optimize", "run_all": True})
    assert item["settings"] == shared["settings"] and item["episode_plans"] == shared["episode_plans"]
    assert item["time_budget"]["stages"] == shared["time_budget"]["stages"]
    assert item["resources"]["stage_minutes"] == {stage: plan["wall_minutes"]
                                                  for stage, plan in shared["time_budget"]["stages"].items()}
    assert "partition_limit_checked" in item["time_budget"] and item["latest_inputs"] == {}


def test_bc_optional_stages_and_plain_training_match_shared_requests(tmp_path, capsys):
    """CLI switches select the same five-stage request that the dashboard sends."""
    output = tmp_path / "not-created"
    assert cli.execute_cli(["--stage", "all", "--output", str(output), "--dry-run", "--dagger",
                            "--dagger-rounds", "2", "--dagger-episodes", "9", "--dagger-epochs", "77",
                            "--epochs", "31", "--no-training-automl"]) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["stages"] == ["optimize", "collect", "train", "dagger", "validate"]
    settings = item["settings"]
    assert settings["training_automl"] is False and settings["dagger_enabled"] is True
    assert (settings["dagger_rounds"], settings["dagger_episodes"]) == (2, 9)
    assert (settings["epochs"], settings["dagger_epochs"]) == (31, 77)
    assert not output.exists()
    assert cli.execute_cli(["--stage", "all", "--output", str(output), "--dry-run", "--no-dagger",
                            "--training-automl"]) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["stages"] == ["optimize", "collect", "train", "validate"]
    assert item["settings"]["training_automl"] is True
    for flag in ("--dagger", "--no-training-automl", "--dagger-rounds", "--dagger-episodes", "--dagger-epochs"):
        args = (flag, "2") if flag.endswith(("rounds", "episodes", "epochs")) else (flag,)
        with pytest.raises(ValueError, match="learning"):
            flight(*args)


@pytest.mark.parametrize("families", [
    ["nominal"], ["nominal", "maneuvers"], ["maneuvers", "viewpoint"], ["nominal", "maneuvers", "viewpoint"],
])
def test_cli_omitted_counts_adapt_to_effective_scenarios(families, tmp_path, capsys):
    """An omitted value remains absent until the common request planner knows the selected families."""
    from interface.learning_requests import learning_episode_plan

    args = ["--stage", "all", "--dagger", "--output", str(tmp_path / "unused"), "--dry-run",
            "--scenarios", *families]
    raw = cli.learning_body(vars(cli.build_parser().parse_args(args)), {})
    assert not {"episodes", "dagger_episodes", "validation_episodes"}.intersection(raw["settings"])
    assert cli.execute_cli(args) == 0
    captured = capsys.readouterr()
    preview = json.loads(captured.out)
    for stage, field in (("collect", "episodes"), ("dagger", "dagger_episodes"), ("validate", "validation_episodes")):
        expected = learning_episode_plan(families, stage)
        plan = preview["episode_plans"][stage]
        assert preview["settings"][field] == plan["count"] == expected["default"]
        assert plan["families"] == families and plan["step"] == expected["step"]
        assert plan["allocation"] == expected["allocations"][str(plan["count"])]
        assert "per_scene_count" not in plan
    count = preview["settings"]["dagger_episodes"]
    assert f"DAgger per round: {count} flights = " in captured.err
    assert "Stage 3 --epochs is independent" in captured.err
    assert not (tmp_path / "unused").exists()


def test_cli_default_counts_follow_the_weighted_family_plan(tmp_path, capsys):
    assert cli.execute_cli(["--stage", "collect", "--teacher", str(teacher(tmp_path / "teacher",
                            scenarios=["nominal", "maneuvers", "viewpoint"], scene="jwst")), "--output", str(tmp_path / "unused"),
                            "--dry-run"]) == 0
    captured = capsys.readouterr()
    preview = json.loads(captured.out)
    assert preview["settings"]["episodes"] == 192
    assert preview["episode_plans"]["collect"]["allocation"] == {"nominal": 48, "maneuvers": 48, "viewpoint": 96}
    assert "Collection: 192 flights = 48 nominal / 48 maneuvers / 96 viewpoint (viewpoint: 24 mixed)" in captured.err
    assert f"Estimated GPU time (minutes, planned x1.5): collect {preview['resources']['stage_minutes']['collect']}" \
        in captured.err


def test_cli_later_stage_defaults_use_saved_teacher_and_model_scenarios(tmp_path, capsys):
    """Unrelated Stage 1 flags never change collection/refinement/evaluation artifact lineage."""
    from autonomous.behavior_cloning.workflow import artifact_reference
    from interface.learning_requests import learning_episode_plan

    families = ["nominal", "maneuvers"]
    path = teacher(tmp_path / "teacher", scenarios=families)
    root = tmp_path / "unused"
    assert cli.execute_cli(["--stage", "collect", "--teacher", str(path), "--scenarios", "nominal",
                            "--output", str(root), "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["settings"]["episodes"] == learning_episode_plan(families, "collect")["default"]
    assert preview["episode_plans"]["collect"]["families"] == families
    model = tmp_path / "model"
    atomic_json(model / "bc_run_config.json", validate_config({"controller": "bc", "checkpoint": "policy.pt",
                                                              "stream": False, "capture": {"enabled": False}}))
    atomic_json(model / "training_report.json", {})
    atomic_json(model / "learning_context.json", {"teacher": artifact_reference("teacher", path)})
    (model / "policy.pt").write_bytes(b"metadata-only CLI fixture")
    assert cli.execute_cli(["--stage", "dagger", "--model", str(model), "--run-remaining",
                            "--scenarios", "nominal", "--output", str(root), "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["settings"]["dagger_episodes"] == learning_episode_plan(families, "dagger")["default"]
    assert preview["settings"]["validation_episodes"] == learning_episode_plan(families, "validate")["default"]
    assert preview["episode_plans"]["dagger"]["families"] == families
    assert preview["episode_plans"]["validate"]["families"] == families
    assert not root.exists()


@pytest.mark.parametrize("flag,step", [("--episodes", 4), ("--dagger-episodes", 3), ("--validation-episodes", 3)])
def test_cli_explicit_nonmultiple_is_actionable_and_never_rounded(flag, step, tmp_path, capsys):
    assert run_cli.main(["--local", "--stage", "all", "--dagger", "--scenarios", "nominal", "maneuvers", "viewpoint",
                         flag, "130", "--output", str(tmp_path / "unused"), "--dry-run"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert f"in steps of {step}" in captured.err and "received 130" in captured.err
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("flag", ["--epochs", "--dagger-epochs"])
def test_cli_training_epoch_limits_are_independent_of_scenario_count(flag, tmp_path, capsys):
    args = ["--stage", "all", "--dagger", "--output", str(tmp_path / "unused"), "--dry-run",
            "--scenarios", "nominal", "maneuvers", "viewpoint"]
    assert cli.execute_cli([*args, flag, "500"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["settings"][flag[2:].replace("-", "_")] == 500
    for invalid in ("0", "501"):
        with pytest.raises(ValueError, match="between 1 and 500"):
            cli.execute_cli([*args, flag, invalid])


def test_cli_count_and_dagger_help_explains_defaults_lineage_and_ranges():
    help_text = " ".join(cli.build_parser().format_help().split())
    for phrase in ("default 192 = 48 nominal / 48 maneuvers / 96 viewpoint", "--dagger-epochs", "1..500",
                   "families (nominal, maneuvers, viewpoint); default: the families the scene can fly",
                   "with all three families, scaled to the families the scene (or saved teacher) flies",
                   "saved teacher/model scenarios", "once the model passed viewpoint, hover, abort_return, "
                   "region_static",
                   "default 96 = 32 nominal / 32 maneuvers / 32 viewpoint",
                   "default 48 = 16 nominal / 16 maneuvers / 16 viewpoint", "--dry-run prints the allowed counts",
                   "4..256 in steps of 4 with all three families", "3..255 in steps of 3 with all three families",
                   "at least 3 and at most 256", "Stage 1 parameter sets: 1..500, default 200",
                   "1..8, default 8", "1000..24000, default 12000", "Stage 3 AutoML training configurations: 1..100",
                   "seed 0..2000000000", "Requested Slurm slices, 1..32; flight default 4, BC default 6",
                   "only for --cpu-compatibility", "the newest saved teacher", "The server fixes startup_trials",
                   "--region-check", "--region-dynamic-check", "--inspection-mode, --segment-regions"):
        assert phrase in help_text
    for retired in ("default 10 per scenario", "3, 6, 9, ... 99", "nominal (Inspection) is always included",
                    "; Dashboard default"):
        assert retired not in help_text
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--stage", "all", "--scenarios", "hover"])


def test_cli_help_defaults_follow_the_shared_settings(monkeypatch):
    """Changing a SETTINGS default changes the help; nothing in the help is a second copy of it."""
    from interface import learning_requests

    for key, value in (("epochs", 77), ("dagger_epochs", 66), ("training_automl", False), ("gpu_slices", 5)):
        monkeypatch.setitem(learning_requests.SETTINGS, key, value)
    help_text = " ".join(cli.build_parser().format_help().split())
    assert "configuration: 1..500, default 77" in help_text and "per round: 1..500, default 66" in help_text
    assert "Search training configurations (default off)" in help_text and "BC default 5" in help_text
    assert "Training AutoML is off" in help_text


def test_cli_submission_preserves_dagger_settings_and_resolved_allocation(monkeypatch, tmp_path, capsys):
    """The submitted manager receives the same resolved counts shown by the dry-run contract."""
    submissions = []
    manager = SimpleNamespace(poll=lambda: None, backend=SimpleNamespace(enable_existing_allocation=lambda: None))
    def start(body, *, prepared):
        submissions.append((body, prepared))
        return {"id": "fixture", "state": "queued"}
    monkeypatch.setattr(cli, "FlightTasks", lambda *args, **kwargs: manager)
    monkeypatch.setattr(cli, "LearningTasks", lambda _: SimpleNamespace(start=start))
    assert cli.execute_cli(["--stage", "all", "--dagger", "--scenarios", "nominal", "maneuvers", "viewpoint",
                            "--dagger-rounds", "3", "--dagger-episodes", "6", "--dagger-epochs", "49",
                            "--epochs", "17", "--output", str(tmp_path / "unused")]) == 0
    body, request = submissions[0]
    assert "episodes" not in body["settings"]
    assert request["settings"]["episodes"] == 192
    assert (request["settings"]["dagger_rounds"], request["settings"]["dagger_episodes"],
            request["settings"]["dagger_epochs"], request["settings"]["epochs"]) == (3, 6, 49, 17)
    assert "DAgger per round: 6 flights = 2 nominal / 2 maneuvers / 2 viewpoint" in capsys.readouterr().err


def test_bc_overrides_and_teacher_lineage(tmp_path, capsys):
    path = teacher(tmp_path / "teacher")
    atomic_json(path / "teacher_experiment.json", {"parameters": {"radial_gain_per_s": .45}})
    args = ["--stage", "collect", "--teacher", str(path), "--episodes", "8", "--gpu-time-limit", "60",
            "--output", str(tmp_path / "results"), "--dry-run", "--run-remaining"]
    assert cli.execute_cli(args) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["stages"] == ["collect", "train", "dagger", "validate"] and item["settings"]["episodes"] == 8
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
    assert preview["resume"] is True
    # Two search sets fly alone (the baseline, then the one proposal); the baseline and both candidates each fly
    # the held-out cases. Every batch is as long as its maneuvers case: 3x the 1000 base steps at most.
    assert len(created["validation_scenarios"]) <= 32
    optimize = preview["time_budget"]["stages"]["optimize"]
    assert (optimize["launches"], optimize["work_units"]) == (2 + 3, (2 + 3) * 3 * 1000)
    assert preview["effective_flight_config"]["continuous"] is False
    with pytest.raises(ValueError, match="authored study"):
        cli.execute_cli(["--resume-study", str(path), "--trials", "10", "--dry-run"])
    with pytest.raises(ValueError, match="authored study"):
        cli.execute_cli(["--resume-study", str(path), "--dagger-epochs", "50", "--dry-run"])


def test_frozen_unequal_study_resume_reports_actual_cases_without_repartitioning(tmp_path, capsys):
    """Reading a historical authored study preserves its frozen cases and reports their true counts."""
    settings = optimization_settings(validate_learning_settings({
        "scene": "simple", "scenarios": ["nominal", "maneuvers"], "validation_episodes": 6}))
    settings["validation_scenarios"].pop()
    path = tmp_path / "saved-study"
    atomic_json(path / "settings.json", settings)
    original = (path / "settings.json").read_bytes()
    assert cli.execute_cli(["--resume-study", str(path), "--dry-run", "--output", str(tmp_path / "unused")]) == 0
    captured = capsys.readouterr()
    preview = json.loads(captured.out)
    assert preview["study_settings"] == settings and preview["episode_plans"] == {}
    assert preview["authored_validation_allocations"] == {"nominal": 3, "maneuvers": 2}
    assert "Teacher validation (saved study): 5 flights; nominal: 3, maneuvers: 2." in captured.err
    assert (path / "settings.json").read_bytes() == original
    assert not (tmp_path / "unused").exists()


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


@pytest.mark.parametrize("environment,explicit,expected", [
    (None, None, "/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code"),
    ("/other/deployed/package", None, "/other/deployed/package"),
    ("/other/deployed/package", "/chosen/package", "/chosen/package"),
])
def test_remote_project_uses_team_default_and_preserves_overrides(monkeypatch, environment, explicit, expected):
    """An account without a personal clone uses team source; explicit project settings remain authoritative."""
    monkeypatch.delenv("JWST_CLI_PROJECT", raising=False)
    if environment:
        monkeypatch.setenv("JWST_CLI_PROJECT", environment)
    selected = []
    def forward(options, payload):
        selected.append((options.project, payload["argv"]))
        return 0
    monkeypatch.setattr(run_cli, "forward_request", forward)
    argv = ["--host", "configured-workstation", "--controller", "scripted", "--dry-run"]
    if explicit:
        argv.extend(["--project", explicit])
    assert run_cli.main(argv) == 0
    assert selected == [(expected, ["--controller", "scripted", "--dry-run"])]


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


@pytest.mark.parametrize("mode", ["headless", "webrtc"])
def test_generic_flight_edits_match_dashboard_configuration(mode):
    """The common JSON controls remain reachable through CLI --set without a second schema."""
    config = {"group1_scene_mode": "solar", "solar_dynamics": True, "continuous": False,
              "episode_length_steps": 9300, "episodes": 2, "seed": 71, "display_speed": 3,
              "capture": {"archive": False, "cadence_steps": 50, "resolution": [640, 480],
                          "pt_spp": 64, "keep_by_cadence": {"50": 4}}}
    edits = ["--mode", mode]
    for key, value in config.items():
        if isinstance(value, dict):
            for field, item in value.items():
                edits.extend(["--set", f"{key}.{field}={json.dumps(item)}"])
        else:
            edits.extend(["--set", f"{key}={json.dumps(value)}"])
    assert flight(*edits) == validate_config({**config, "stream": mode == "webrtc"})


def test_learning_extra_controls_match_dashboard_request():
    """CLI generic learning edits preserve AutoML spaces and dynamics in the shared request contract."""
    from interface.learning_requests import prepare_learning_request
    settings = {"scene": "solar", "solar_dynamics": False, "survey_mode": "directional",
                "parameter_space": {"radial_gain_per_s": {"value": .35, "low": .2, "high": .5}},
                "training_space": {"batch_size": {"value": 128, "choices": [64, 128]},
                                   "learning_rate": {"value": .0004, "low": .0002, "high": .0008}}}
    argv = ["--stage", "all"]
    for key, value in settings.items():
        argv.extend(["--learning-set", f"{key}={json.dumps(value)}"])
    args = vars(cli.build_parser().parse_args(argv))
    actual = prepare_learning_request(cli.learning_body(args, {}))
    expected = prepare_learning_request({"stage": "optimize", "run_all": True, "settings": settings})
    assert actual == expected
    with pytest.raises(ValueError, match='GPU batch.*Solar'):
        prepare_learning_request({"stage": "optimize", "settings": {**settings, "solar_dynamics": True}})


def test_cpu_compatibility_cli_is_separate_and_uses_the_same_prepared_request(tmp_path, capsys):
    """A fixed-model check cannot silently start selection, training or a new GPU qualification."""
    from autonomous.behavior_cloning.workflow import artifact_reference
    from interface.learning_requests import prepare_learning_request

    source = teacher(tmp_path / 'teacher')
    model = tmp_path / 'model'
    atomic_json(model / 'bc_run_config.json', validate_config({'controller': 'bc', 'checkpoint': 'policy.pt',
                                                              'capture': {'enabled': False}, 'stream': False}))
    atomic_json(model / 'training_report.json', {})
    atomic_json(model / 'learning_context.json', {'teacher': artifact_reference('teacher', source)})
    (model / 'policy.pt').write_bytes(b'metadata-only compatibility fixture')
    root = tmp_path / 'not-created'
    assert cli.execute_cli(['--cpu-compatibility', str(model), '--output', str(root), '--dry-run']) == 0
    preview = json.loads(capsys.readouterr().out)
    expected = prepare_learning_request({'stage': 'validate', 'purpose': 'cpu_compatibility',
                                         'inputs': {'model': str(model)}})
    assert same_request(preview, expected)
    assert preview['settings']['flight_backend'] == 'process'
    assert preview['stages'] == ['validate'] and not root.exists()
    with pytest.raises(ValueError, match='separate CPU compatibility'):
        cli.execute_cli(['--stage', 'all', '--flight-backend', 'process', '--dry-run'])
    with pytest.raises(ValueError, match='one frozen model'):
        cli.execute_cli(['--cpu-compatibility', str(model), '--stage', 'train', '--dry-run'])


@pytest.mark.parametrize("flag,purpose", [("--region-check", "region_static"),
                                          ("--region-dynamic-check", "region_dynamic")])
def test_region_check_cli_uses_the_same_prepared_request(tmp_path, capsys, flag, purpose):
    """A region check flies one frozen model on CPU physics after the capabilities it builds on passed."""
    from interface import learning_results
    from interface.learning_requests import prepare_learning_request

    learning_results._maneuver_support.cache_clear()
    model = tmp_path / 'model'
    atomic_json(model / 'bc_run_config.json', validate_config({'controller': 'bc', 'checkpoint': 'policy.pt',
                                                              'capture': {'enabled': False}, 'stream': False}))
    atomic_json(model / 'training_report.json', {'capabilities': {'nominal': True, 'hover': True,
                                                                  'abort_return': True, 'viewpoint': True}})
    atomic_json(model / 'model_info.json', {'validations': {'region_static': {'process': {'status': 'qualified'}}}})
    (model / 'policy.pt').write_bytes(b'metadata-only region check fixture')
    root = tmp_path / 'not-created'
    assert cli.execute_cli([flag, str(model), '--output', str(root), '--dry-run']) == 0
    captured = capsys.readouterr()
    preview = json.loads(captured.out)
    expected = prepare_learning_request({'stage': 'validate', 'purpose': purpose, 'inputs': {'model': str(model)}})
    assert same_request(preview, expected)
    assert preview['purpose'] == purpose and preview['stages'] == ['validate'] and preview['episode_plans'] == {}
    assert preview['settings']['flight_backend'] == 'process' and not root.exists()
    assert f'BC task: {purpose}' in captured.err
    # The preview shows a check flight as the model flies it, not the teacher's Total configuration.
    flown = preview['effective_flight_config']
    assert (flown['controller'], flown['inspection_mode'], flown['episode_length_steps']) == (
        'bc', 'segment_total_nbv', REGION_CHECK_STEPS)
    assert flown['continuous'] is True and flown['region_history_enabled'] is True
    assert flown['segment_coverage_target'] == .95 and flown['close_up']['trigger_step'] == -1
    assert flown['stream'] is False and flown['capture']['enabled'] is False
    with pytest.raises(ValueError, match='one frozen model'):
        cli.execute_cli([flag, str(model), '--stage', 'train', '--dry-run'])


def test_cli_recovery_check_delegates_without_submitting(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr(cli, 'FlightTasks', lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, 'LearningTasks', lambda manager: SimpleNamespace(
        recovery=lambda identity, **kwargs: calls.append((identity, kwargs)) or
            {'available': True, 'verified': True, 'training': [{'saved_epoch': 7}]}))
    identity = '20261014_1200_bc_train_1234'
    assert cli.execute_cli(['--check-recovery', identity, '--output', str(tmp_path)]) == 0
    assert calls == [(identity, {'verify': True})]
    assert json.loads(capsys.readouterr().out)['training'][0]['saved_epoch'] == 7
    with pytest.raises(ValueError, match='do not accept new'):
        cli.execute_cli(['--resume-learning', identity, '--epochs', '5', '--output', str(tmp_path)])


def test_every_shared_live_command_is_available_to_cli():
    """A new Dashboard/Isaac command cannot silently disappear from the public CLI choices."""
    from interface.flight_control import CONTROL_COMMANDS
    action = next(item for item in cli.build_parser()._actions if item.dest == "command")
    assert set(action.choices) == CONTROL_COMMANDS
    for command in CONTROL_COMMANDS:
        assert cli.build_parser().parse_args(["--command", command]).command == command


@pytest.mark.parametrize('overrides,option,u2', [
    (['--no-u2-handoff'], 'optionB', False),
    (['--set', 'u2_handoff=false'], 'optionB', False),
    (['--set', 'capture.option="A"'], 'optionA', True),
])
def test_capture_selector_overrides_apply_before_final_u2_validation(overrides, option, u2):
    from interface.run_config import apply_to_args
    from launchers.run_autonomous import build_parser

    saved = validate_config({'capture': {'option': 'A'}, 'u2_handoff': True})
    flags = ['--group2-option', 'B', *overrides]
    actual = flight(*flags, saved=saved)
    native = apply_to_args(build_parser().parse_args(flags), raw_config=saved)
    for config in (actual, native):
        assert config['capture']['option'] == option
        assert config['capture']['semantic_gt'] is (option == 'optionB')
        assert config['u2_handoff'] is u2


def saved_task(root, created, artifacts):
    """A finished CLI learning task whose progress records its output artifacts."""
    from interface.task_storage import TaskStorage

    task_id, folder = TaskStorage(root, layout="cli").create("learning", "bc_optimize")
    atomic_json(folder / "request.json", {"id": task_id, "created_at": created, "settings": {},
                                          "stages": ["optimize"], "state": "completed", "job_id": None})
    atomic_json(folder / "progress.json", {"state": "completed", "completed_stages": ["optimize"],
                                           "artifacts": artifacts})


def test_cli_omitted_input_uses_the_newest_saved_result_as_the_dashboard_does(tmp_path, capsys):
    from autonomous.behavior_cloning.workflow import artifact_reference
    from interface.flight_tasks import FlightTasks

    root = tmp_path / "out"
    for stage, kind in (("collect", "teacher"), ("train", "dataset"), ("dagger", "model"), ("validate", "model")):
        with pytest.raises(ValueError, match=f"No saved {kind} yet for --stage {stage}: pass --{kind}"):
            cli.execute_cli(["--stage", stage, "--output", str(root), "--dry-run"])
    assert not root.exists()
    older, newer = teacher(tmp_path / "older"), teacher(tmp_path / "newer")
    saved_task(root, 1, {"teacher": artifact_reference("teacher", older)})
    saved_task(root, 2, {"teacher": artifact_reference("teacher", newer)})
    assert cli.execute_cli(["--stage", "collect", "--output", str(root), "--dry-run"]) == 0
    captured = capsys.readouterr()
    preview = json.loads(captured.out)
    assert preview["latest_inputs"] == {"teacher": str(newer.resolve())}
    assert preview["inputs"]["teacher"]["path"] == str(newer.resolve())
    assert f"Using the newest saved teacher: {newer.resolve()} (pass --teacher to choose another)." in captured.err
    # The Dashboard's "Use latest" picks the first teacher of the same overview order.
    shown = LearningTasks(FlightTasks(root, layout="cli")).overview()["artifacts"]
    assert next(ref for ref in shown if ref["kind"] == "teacher")["path"] == str(newer.resolve())
    # An explicit directory wins and nothing is chosen for it.
    assert cli.execute_cli(["--stage", "collect", "--teacher", str(older), "--output", str(root), "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["latest_inputs"] == {} and preview["inputs"]["teacher"]["path"] == str(older.resolve())


@pytest.mark.parametrize("edit", ["patience=50", "startup_trials=5", "collection_rounds=4"])
def test_cli_rejects_learning_settings_the_server_would_replace(edit):
    args = vars(cli.build_parser().parse_args(["--stage", "optimize", "--learning-set", edit]))
    with pytest.raises(ValueError, match="would be replaced: the server fixes"):
        cli.learning_body(args, {})
    for same in (["--learning-set", "patience=15", "--learning-set", "collection_rounds=3"],
                 ["--trials", "24", "--learning-set", "startup_trials=8"]):
        body = cli.learning_body(vars(cli.build_parser().parse_args(["--stage", "optimize", *same])), {})
        assert cli.prepare_learning_request(body)["settings"]["startup_trials"] == (8 if "--trials" in same else 16)


def test_cli_accepts_only_the_directional_survey_and_bounds_unscheduled_counts(tmp_path):
    with pytest.raises(ValueError, match="survey_mode must be directional"):
        cli.execute_cli(["--stage", "all", "--learning-set", 'survey_mode="regions"', "--dry-run"])
    path = teacher(tmp_path / "teacher")
    with pytest.raises(ValueError, match="validation_episodes must be an integer between 1 and 256"):
        cli.execute_cli(["--stage", "collect", "--teacher", str(path), "--validation-episodes", "999", "--dry-run",
                         "--output", str(tmp_path / "unused")])


def test_cli_dry_run_runs_the_submission_resource_check(tmp_path, monkeypatch, capsys):
    from interface.workstation_backend import WorkstationBackend

    root = tmp_path / "not-created"
    monkeypatch.setattr(WorkstationBackend, "partition_time_limit", lambda self, partition: 30)
    # With a GPU plan tool every stage is its own batch job and is checked by its estimate; without one the whole
    # task is one job.
    for needs_plan, message in ((True, "Stage optimize is estimated at [0-9]+ minutes"),
                                (False, "Job requests [0-9]+ minutes")):
        monkeypatch.setattr(WorkstationBackend, "needs_plan", lambda self, value=needs_plan: value)
        with pytest.raises(ValueError, match=message + ", but batch allows 30"):
            cli.execute_cli(["--stage", "all", "--output", str(root), "--dry-run"])
    monkeypatch.setattr(WorkstationBackend, "partition_time_limit", lambda self, partition: 4320)
    assert cli.execute_cli(["--stage", "all", "--output", str(root), "--dry-run"]) == 0
    budget = json.loads(capsys.readouterr().out)["time_budget"]
    assert (budget["partition_max_minutes"], budget["partition_limit_checked"]) == (4320, True)
    assert not root.exists()
