"""Execute BC search, collection, DAgger and validation in one bounded native GPU scene.

The existing filename is retained. Stable case plans and verified receipts survive process failure;
the process interface owns launch/merge, while BC hooks and shared task modules own learning/flight rules.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path

from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, validate_experiment
from autonomous.behavior_cloning.flight_evaluation import aggregate_assessments
from autonomous.behavior_cloning.workflow_checkpoint import CaseCheckpoint, file_hash
from autonomous.environment.parameter_settings import MISSION_PARAMETER_NAMES
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface.isaac.native_flight_runner import NativeFlightRunner, PROJECT_ROOT


# BC resource profiles (stage 1 search; stage 2, 4 and 5 flight batches) fly shortened copies of the real plans
# without their scheduled commands. The site measurement must finish one capacity batch within 30 minutes even on a
# saturated shared card (0.7–1 control step/s per row was measured on 2026-10-16). Maneuvers and viewpoint goals add
# physical durations independent of the base budget, so they are left out; 500 base steps still reach INSPECT at
# about step 380. Viewpoint-family copies keep their table, so the batch still carries the goal machinery.
PROFILE_BASE_STEPS = 500


def measure_flight_batch(workload, output):
    """Measure the requested batch with shortened real plans and optional encoded demonstration writes."""
    output = Path(output)
    config = deepcopy(workload['config'])
    families = {}
    for case in workload['scenarios']:
        families.setdefault(case['name'].rsplit('_', 1)[0], []).append(case)
    if not families:
        raise ValueError('GPU BC resource sampling requires representative flight cases')
    groups = sorted(families.values(), key=lambda cases: max(len(case['commands']) for case in cases), reverse=True)
    for group in groups:
        group.sort(key=lambda case: bool(case.get('recovery_perturbation', {}).get('enabled')), reverse=True)
    representative = [group[index] for index in range(max(map(len, groups))) for group in groups if index < len(group)]
    profile_steps = min(PROFILE_BASE_STEPS, workload['full_steps'])
    scenarios = [_profile_scenario(case, profile_steps) for case in representative[:workload['batch_environments']]]
    if not scenarios:
        raise ValueError('GPU BC resource sampling requires representative flight cases')
    settings = {'base_config': config, 'limits': workload['limits'], 'flight_backend': 'gpu_batch',
                'batch_environments': len(scenarios), 'timeout_seconds': workload.get('timeout_seconds', 86400),
                'startup_timeout_seconds': workload.get('startup_timeout_seconds', 240)}
    arguments = []
    if workload.get('recording'):
        arguments = ['--bc-dataset-dir', str(output / 'dataset')]
        if workload.get('dagger_teacher_config'):
            arguments += ['--bc-dagger-teacher-config', workload['dagger_teacher_config']]
    BatchSearchRunner(settings, runtime_args=arguments).run(output / 'flights', workload['parameters'], scenarios)
    samples = []
    for path in sorted((output / 'flights/workers').rglob('metrics/status.json')):
        status = read_json(path)
        if status.get('state') != 'completed' or status.get('error') or status.get('saved_rows', 0) <= 0:
            raise ValueError('GPU BC sample did not complete a recorded case')
        samples.append({'status_path': str(path), 'actual_steps': status['saved_rows'],
                        'requested_steps': profile_steps, 'full_steps': workload['full_steps']})
    if len(samples) != len(scenarios):
        raise ValueError('GPU BC sample did not exercise every planned environment')
    return workload['unit_factor'] * _profile_scale(samples, profile_steps, workload['full_steps']), samples


def measure_search_batch(workload, output):
    """Exercise the actual GPU scene capacity and recording path without updating an optimizer study."""
    from autonomous.behavior_cloning.p1_automl_search import teacher_control_space

    settings = deepcopy(workload['bc_search_settings'])
    settings['timeout_seconds'] = workload.get('timeout_seconds', 86400)
    steps = workload['full_steps']
    capacity = workload['batch_environments']
    original = settings['scenarios']
    profile_steps = min(PROFILE_BASE_STEPS, steps)
    # The profile has no Optuna proposals. Measure the exact native capacity with the real scenario seeds and
    # configuration, shortened to the profile budget; proposal count only changes production chunk scheduling.
    settings['scenarios'] = [{**_profile_scenario(original[index % len(original)], profile_steps),
        'name': f'profile_{index:05d}', 'seed': (settings['seed'] + index) % 2147483648}
        for index in range(capacity)]
    settings['search_batch_size'] = 1
    settings['batch_environments'] = capacity
    parameters = {name: item['value'] for name, item in teacher_control_space(settings['base_config']).items()}
    parameters.update(settings['initial_parameters'])
    directories = [Path(output) / 'profile']
    BatchSearchRunner(settings).run_batch([(directory, parameters) for directory in directories], settings['scenarios'])
    samples = []
    for directory in directories:
        for path in sorted((directory / 'workers').rglob('metrics/status.json')):
            status = read_json(path)
            if status.get('state') != 'completed' or status.get('error') or status.get('saved_rows', 0) <= 0:
                raise ValueError('GPU batch resource sample did not complete a recorded episode')
            samples.append({'status_path': str(path), 'actual_steps': status['saved_rows'],
                            'requested_steps': profile_steps, 'full_steps': steps})
    if len(samples) != workload['batch_environments']:
        raise ValueError('GPU sample did not measure the requested environment capacity')
    return workload['unit_factor'] * _profile_scale(samples, profile_steps, steps), samples


def _profile_scenario(scenario, base_steps):
    """Shorten one base-budget plan to a fixed-length profile flight with no scheduled commands.

    Without its goals a pure viewpoint case would be complete at once, so it flies as a Total cruise instead.
    """
    scenario = deepcopy(scenario)
    full = scenario.get('base_steps')
    if full is None or full <= base_steps:
        return scenario  # Historical fixed-budget plans are rejected by the runner with its own message.
    scenario.update(commands=[], base_steps=base_steps)
    scenario.pop('coverage_required', None)
    return scenario


def _profile_scale(samples, profile_steps, full_steps):
    """Scale a measured batch to the full base budget; a batch lasts as long as its longest row.

    Shortened profiles have no maneuvers, so they scale by the base budgets. An unshortened plan's maneuver steps are
    physical durations and are not scaled, so a complete-plan profile keeps a factor of one.
    """
    longest = max(sample['actual_steps'] for sample in samples)
    return (full_steps + max(0, longest - profile_steps)) / longest


class BatchSearchRunner(NativeFlightRunner):
    """Run compatible numerical BC cases in GPU batches, preserving the native runner's public contract."""

    def run(self, directory, parameters, scenarios):
        """Use the same executor for Scripted collection/search and learned BC/DAgger playback."""
        return self.run_batch([(directory, parameters)], scenarios)[0]

    def run_batch(self, trials, scenarios):
        """Submit a bounded parameter/scenario product; completed case receipts are reusable after interruption."""
        if not trials or len(trials) > self.settings.get('search_batch_size', 1):
            raise ValueError('Invalid Stage 1 parameter batch size')
        from autonomous.evaluation.recorder import merge_episode_recordings
        from autonomous.behavior_cloning.p2_dataset import merge_demonstration_batches

        config = deepcopy(self.settings['base_config'])
        config.update(episodes=1)
        enabled = config.get('u2_handoff', False) if self.u2_handoff is None else self.u2_handoff
        config['u2_handoff'] = bool(enabled and config.get('controller') == 'bc')
        validate_batch_capabilities(config, self.runtime_args)
        recording = '--bc-dataset-dir' in self.runtime_args
        if recording and len(trials) != 1:
            raise ValueError('A recording batch belongs to one fixed teacher/model and dataset')
        model_files = {}
        if config.get('controller') == 'bc':
            model_files[str(config['checkpoint'])] = file_hash(config['checkpoint'])
        if '--bc-dagger-teacher-config' in self.runtime_args:
            teacher = Path(self.runtime_args[self.runtime_args.index('--bc-dagger-teacher-config') + 1])
            for path in (teacher, teacher.with_name('teacher_experiment.json')):
                model_files[str(path)] = file_hash(path)
        # Viewpoint cases need their scene's table: checked before Isaac starts, against the loaded scene once it has.
        from interface.isaac.isaac_bc_search import batch_viewpoint_table

        table = batch_viewpoint_table(config, [{'scenarios': scenarios}])
        cases, plans, directories, stores = [], [], [], []
        for directory, parameters in trials:
            directory = Path(directory).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            directories.append(directory)
            plan = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': parameters, 'scenarios': scenarios})
            if any('base_steps' not in scenario for scenario in plan['scenarios']):
                raise ValueError('GPU BC batches require base-budget cases; choose process for historical fixed budgets')
            plans.append(plan)
            batch_identity = {'backend': 'gpu_tensor_batch_v2',
                'config': config, 'runtime_args': self.runtime_args, 'limits': self.settings['limits'],
                'native_runtime': self.native_runtime_identity(), 'model_files': model_files,
                'cases': [{'parameters': parameters, 'scenario': scenario}
                                                    for scenario in scenarios]}
            if table is not None:   # only viewpoint batches, so earlier identities are unchanged
                batch_identity['viewpoint_table'] = table['table_sha256']
            store = CaseCheckpoint(directory / 'workers', batch_identity, resume=self.settings.get('resume', False))
            stores.append(store)
            atomic_json(directory / 'experiment.json', plan)
            for index, scenario in enumerate(scenarios):
                if store.load(index) is not None:
                    continue
                case_config = {**config, 'episode_length_steps': scenario.get('base_steps',
                               scenario.get('episode_steps', config['episode_length_steps']))}
                identity = {'config': case_config, 'parameters': parameters, 'scenario': scenario,
                            'runtime_args': self.runtime_args}
                case_root = store.store.folder / ('case_' + store.ids[index])
                for attempt in sorted(case_root.glob('attempt_*'), reverse=True):
                    if self._commit_completed_case(store, index, attempt, identity):
                        break
                if store.load(index) is None:
                    attempt = store.attempt_directory(index)
                    atomic_json(attempt / 'case_identity.json', identity)
                    cases.append({'directory': str(attempt), **identity, '_store': store, '_index': index})
        batch_size = self.settings.get('search_batch_size', 1)
        capacity = self.settings.get('batch_environments',
            batch_size * min(len(self.settings.get('scenarios', scenarios)), 64 // batch_size))
        if type(capacity) is not int or not 1 <= capacity <= 256:
            raise ValueError('GPU batch capacity must be a measured integer in [1, 256]')
        # Short cases wait only for comparable budgets/families. Identity and aggregate order remain original.
        cases.sort(key=lambda case: (case['config']['controller'], case['config'].get('checkpoint', ''),
            case['config']['episode_length_steps'], case['scenario']['name'].rsplit('_', 1)[0],
            len(case['scenario']['commands']), bool(case['scenario'].get('recovery_perturbation', {}).get('enabled'))))
        for offset in range(0, len(cases), capacity):
            request = directories[0] / f'batch_request_{offset:04d}.json'
            chunk = cases[offset:offset + capacity]
            serialized = [{key: value for key, value in case.items() if not key.startswith('_')} for case in chunk]
            atomic_json(request, {'schema': 'jwst-bc-search-batch-v2', 'cases': serialized,
                                 'limits': self.settings['limits']})
            command = [self.python, '-u', '-B', '-m', 'interface.isaac.isaac_bc_search', '--request', str(request)]
            atomic_json(directories[0] / f'command_{offset:04d}.json', {'argv': command, 'cwd': str(PROJECT_ROOT)})
            try:
                with (directories[0] / f'worker_{offset:04d}.log').open('w', encoding='utf-8') as log:
                    self._execute_native(command, log, {**os.environ, 'JWST_GPU_WORKERS': '1'},
                                         startup_status=Path(chunk[0]['directory']) / 'metrics/status.json')
            finally:
                # Earlier finished rows survive failure of another row or of the remaining native batch.
                for case in chunk:
                    self._commit_completed_case(case['_store'], case['_index'], Path(case['directory']),
                        {key: case[key] for key in ('config', 'parameters', 'scenario', 'runtime_args')})
        results = []
        for directory, plan, store in zip(directories, plans, stores):
            receipts = [store.load(index) for index in range(len(scenarios))]
            if not all(receipts):
                raise ValueError('Native GPU batch did not publish every completed case receipt')
            paths = [Path(receipt['directory']) / 'metrics' for receipt in receipts]
            reports = [read_json(path / 'flight_assessment.json') for path in paths]
            episodes = [report['episodes'][0] for report in reports]
            aggregate = aggregate_assessments(episodes)
            merge_episode_recordings(paths, directory / 'metrics', run_id=directory.name,
                                     allow_variable_budget=True)
            atomic_json(directory / 'metrics/flight_assessment.json', {
                **reports[0], 'plan': plan, 'episodes': episodes, 'aggregate': aggregate,
                'scenarios': [case for report in reports for case in report['scenarios']],
            })
            if recording:
                target = Path(self.runtime_args[self.runtime_args.index('--bc-dataset-dir') + 1])
                merge_demonstration_batches([path.parent / 'dataset' for path in paths], target,
                                           resume=self.settings.get('resume', False))
            results.append({**aggregate, 'episodes': episodes})
        return results

    def _commit_completed_case(self, store, index, directory, identity):
        """Adopt only a complete, matching native attempt; unsafe completed flights are still valid results."""
        if read_json(directory / 'case_identity.json') != identity:
            return False
        status = read_json(directory / 'metrics/status.json', {})
        report = read_json(directory / 'metrics/flight_assessment.json')
        if status.get('state') != 'completed' or status.get('error') or report is None:
            return False
        expected = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': identity['parameters'],
                                        'scenarios': [identity['scenario']]})
        if (report.get('schema') != 'jwst-flight-assessment-v1' or report.get('plan') != expected
                or report.get('limits') != self.settings['limits'] or len(report.get('episodes', [])) != 1):
            raise ValueError('Batch receipt does not match its requested case')
        for name, value in identity['parameters'].items():
            applied = report['mission' if name in MISSION_PARAMETER_NAMES else 'controller_parameters']
            if not applied or not math.isclose(applied[name], value, rel_tol=1e-9):
                raise ValueError(f'Batch environment did not apply requested {name}')
        artifacts = [directory / 'metrics', directory / 'case_identity.json']
        if '--bc-dataset-dir' in identity['runtime_args']:
            dataset = read_json(directory / 'dataset/manifest.json', {})
            if dataset.get('status') != 'completed':
                return False
            artifacts.append(directory / 'dataset')
        store.commit(index, {'directory': str(directory)}, artifact_paths=artifacts)
        return True


def validate_batch_capabilities(config, arguments=(), *, mission=None):
    """Refuse unsupported combinations before Isaac starts, without silently disabling requested features."""
    if config.get('controller') not in ('scripted', 'bc'):
        raise ValueError('GPU BC batches support only Scripted and BC policies')
    if config.get('stream') or config.get('capture', {}).get('enabled') or config.get('solar_dynamics'):
        raise ValueError('GPU BC batches require headless flights without capture or solar dynamics')
    if config.get('u2_handoff'):
        raise ValueError('GPU BC batches do not support U2 handoff; choose the process flight backend')
    if config.get('region_history_enabled'):
        raise ValueError('GPU BC batches do not record eight-region history; choose the process flight backend')
    if config.get('inspection_mode') == 'segment_total_nbv':
        raise ValueError('GPU BC batches use exported viewpoint goals; component checks use the process backend')
    for source in (config, config.get('mission', {}), mission):
        if source is None:
            continue
        value = source.get if isinstance(source, dict) else lambda key, default=None: getattr(source, key, default)
        if (value('thruster_model') or value('relative_motion_model', 'none') != 'none'
                or value('relative_motion', 'none') != 'none' or value('sensor_noise_std', 0)
                or value('command_delay_steps', 0) or value('observation_delay_steps', 0)
                or value('external_dynamics')):
            raise ValueError('GPU BC batches require ideal actuation without orbital dynamics, noise or delays')
    allowed = {'--bc-dataset-dir', '--bc-dagger-teacher-config'}
    if len(arguments) % 2 or any(arguments[index] not in allowed for index in range(0, len(arguments), 2)):
        raise ValueError('Unsupported GPU batch runtime arguments')
