"""Run BC experiment flights through the shared native launcher and verify measured receipts.

This interface owns subprocesses, Kit caches, startup/flight deadlines and process cleanup.
The BC workflow owns stage ordering and injects this runner through WorkflowServices.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Lock
import time

from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA, validate_experiment
from autonomous.behavior_cloning.flight_evaluation import aggregate_assessments
from autonomous.environment.parameter_settings import MISSION_PARAMETER_NAMES
from autonomous.evaluation.artifact_io import atomic_json, read_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# One ordinary Live check flight (run_live_flights): its own directory and the Live composition inputs.
LIVE_FLIGHT_FIELDS = frozenset({'directory', 'model', 'teacher', 'policy', 'seed', 'steps', 'region_history',
                                'inspection_mode', 'segment_regions', 'flow'})


def live_check_flight_config(flight):
    """One check flight's validated Live configuration: headless, no images or U2, no timed close-up.

    run_live_flights flies it; the CLI dry run of a region check prints one. The inspection fields come from
    learning_requests.live_inspection_fields for model and teacher flights alike.
    """
    from autonomous.behavior_cloning.workflow import artifact_reference
    from interface.learning_requests import live_flight_config, live_inspection_fields, teacher_flight_config
    from interface.run_config import validate_config

    if (not isinstance(flight, dict) or set(flight) - LIVE_FLIGHT_FIELDS
            or (flight.get('model') is None) == (flight.get('teacher') is None)
            or not isinstance(flight.get('flow', {}), (dict, type(None)))):
        raise ValueError('A live check flight names its directory, one model or teacher, policy, seed, steps, '
                         'inspection mode, component regions and an optional flow')
    mode, regions = flight.get('inspection_mode', 'total_nbv'), flight.get('segment_regions')
    history = flight.get('region_history', True)
    if flight.get('model') is not None:
        config = live_flight_config(flight['model'], policy=flight['policy'], seed=flight['seed'],
                                    steps=flight['steps'], region_history=history, inspection_mode=mode,
                                    segment_regions=regions)
    else:
        # Stage S flies an exported teacher before any model exists, with the same Live inspection fields.
        if flight['policy'] != 'teacher':
            raise ValueError('A flight without a model flies its teacher')
        config = teacher_flight_config(artifact_reference('teacher', flight['teacher'])['path'])
        config.update(episodes=1, seed=flight['seed'], episode_length_steps=flight['steps'],
                      **live_inspection_fields(mode, regions, history))
    # Teacher and BC fly the same task: neither runs a timed close-up (BC never learned one).
    config.update(stream=False, u2_handoff=False, close_up={**config['close_up'], 'trigger_step': -1},
                  capture={**config['capture'], 'enabled': False})
    return validate_config(config)


class NativeFlightRunner:
    """Translate one trial into existing launcher files, run it synchronously and verify its assessment receipt."""

    def __init__(self, settings, *, python=sys.executable, runtime_args=(), execute=subprocess.run,
                 handoff_root=None, task_directory=None, u2_handoff=None):
        """Keep the native interpreter/arguments separate from the CPU optimizer environment."""
        self.settings = settings
        self.python = str(python)
        self.runtime_args = list(runtime_args)
        self.execute = execute
        self.u2_handoff = u2_handoff
        self.handoff_root = Path(handoff_root).resolve() if handoff_root is not None else None
        self.task_directory = Path(task_directory).resolve() if task_directory is not None else None
        if (self.handoff_root is None) != (self.task_directory is None):
            raise ValueError('Managed U2 output requires both its root and learning task directory')
        self._processes = set()
        self._process_lock = Lock()
        self._stopping = Event()
        self._native_runtime = None

    def native_runtime_identity(self):
        """Pin the actual native interpreter/packages once, without importing Isaac or acquiring a GPU."""
        if self._native_runtime is None:
            from autonomous.behavior_cloning.workflow_checkpoint import runtime_identity

            if os.path.abspath(self.python) == os.path.abspath(sys.executable):
                self._native_runtime = {'executable': os.path.abspath(sys.executable), 'runtime': runtime_identity()}
            else:
                code = ('import json, os, sys; '
                        'from autonomous.behavior_cloning.workflow_checkpoint import runtime_identity; '
                        'print(json.dumps({"executable": os.path.abspath(sys.executable), '
                        '"runtime": runtime_identity()}))')
                probe = self.execute([self.python, '-B', '-c', code], cwd=PROJECT_ROOT, check=True,
                                     capture_output=True, text=True, timeout=30)
                self._native_runtime = json.loads(probe.stdout)
                if set(self._native_runtime) != {'executable', 'runtime'}:
                    raise ValueError('Native Python did not return its interpreter/package identity')
        return deepcopy(self._native_runtime)

    def run(self, directory: Path, parameters: dict, scenarios: list[dict]) -> dict:
        """Run independent cases with measured concurrency, isolated processes and stable output order."""
        if any(case.get('end_on_completion') for case in scenarios):
            raise ValueError('Cases that end on task completion run only in GPU BC batches (flight_backend=gpu_batch)')
        # Only viewpoint-family cases name a viewpoint table; their exported goals exist only in tensor batches.
        if any('viewpoint_table' in case for case in scenarios):
            raise ValueError('Viewpoint-goal cases run only in GPU BC batches (flight_backend=gpu_batch)')
        if self.settings.get('case_checkpoints') or self.settings.get('resume'):
            return self._run_checkpointed(Path(directory), parameters, scenarios)
        workers = min(int(os.environ.get('JWST_GPU_WORKERS', '1')), len(scenarios))
        variable_budgets = len({case.get('base_steps', case.get('episode_steps')) for case in scenarios}) > 1
        if workers <= 1 and not variable_budgets:
            return self._run_serial(directory, parameters, scenarios)
        if workers < 1:
            raise ValueError('Native flight worker count must be positive')
        from autonomous.evaluation.recorder import merge_episode_recordings
        from autonomous.behavior_cloning.p2_dataset import merge_demonstration_batches

        directory.mkdir(parents=True, exist_ok=False)
        plan = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': parameters, 'scenarios': scenarios})
        atomic_json(directory / 'experiment.json', plan)
        paths = [directory / 'workers' / f'case_{index:05d}' for index in range(len(scenarios))]
        (directory / 'workers').mkdir()
        recording = '--bc-dataset-dir' in self.runtime_args
        slots = Queue()
        for index in range(workers):
            slots.put(index)

        def run_case(index):
            """Give each native case a separate output and optional demonstration destination."""
            arguments = list(self.runtime_args)
            if recording:
                arguments[arguments.index('--bc-dataset-dir') + 1] = str(paths[index] / 'dataset')
            slot = slots.get()
            try:
                cache = Path(os.environ.get('KIT_PORTABLE_ROOT', Path.home() / '.cache/jwst_inspect')) / f'worker_{slot}'
                return self._run_serial(paths[index], parameters, [scenarios[index]], cache_root=cache,
                                        runtime_args=arguments)
            finally:
                slots.put(slot)

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            results = list(pool.map(run_case, range(len(scenarios))))
        except BaseException:
            self._stop_native_workers()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        reports = [read_json(path / 'metrics/flight_assessment.json') for path in paths]
        episodes = [episode for result in results for episode in result['episodes']]
        merge_episode_recordings([path / 'metrics' for path in paths], directory / 'metrics', run_id=directory.name,
                                  allow_variable_budget=variable_budgets)
        atomic_json(directory / 'metrics/flight_assessment.json', {**reports[0], 'plan': plan, 'episodes': episodes,
            'aggregate': aggregate_assessments(episodes),
            'scenarios': [case for report in reports for case in report.get('scenarios', [])]})
        if recording:
            target = Path(self.runtime_args[self.runtime_args.index('--bc-dataset-dir') + 1])
            merge_demonstration_batches([path / 'dataset' for path in paths], target)
        return {**aggregate_assessments(episodes), 'episodes': episodes}

    def run_live_flights(self, flights, *, on_finished=None):
        """Fly ordinary Live configurations (no --flight-experiment, no scheduler), one native process per flight.

        Each flight is {directory (new), model (a published BC model) or teacher (an exported teacher; Stage S),
        policy 'bc'|'teacher', seed, steps, region_history (default True), inspection_mode, segment_regions,
        flow (a region flow definition or None)}.
        live_check_flight_config composes each configuration, so these are the same flights as a Step 6 Live
        flight, headless and without image delivery. A flow flight runs region_flow_driver (JWST_REGION_FLOW); a BC
        flow flight also opens region_dynamic check mode for exactly its model. JWST_GPU_WORKERS flights fly at once.
        Resume belongs to the caller: on_finished(index) runs, one at a time, after each flight completed.
        Returns {"directory", "metrics"} per flight, in input order; a failed native process raises.
        """
        from autonomous.behavior_cloning.p5_validate_flight import REGION_DYNAMIC_CHECK_ENV
        from interface.isaac.region_flow_driver import FLOW_ENV, FLOW_FILE

        configs = [live_check_flight_config(flight) for flight in flights]   # refuse every bad flight before any starts
        workers = min(int(os.environ.get('JWST_GPU_WORKERS', '1')), len(flights))
        if workers < 1:
            raise ValueError('Native flight worker count must be positive')
        slots, callback = Queue(), Lock()
        for slot in range(workers):
            slots.put(slot)

        def run_flight(index):
            flight, config = flights[index], configs[index]
            directory = Path(flight['directory']).resolve()
            directory.mkdir(parents=True, exist_ok=False)
            atomic_json(directory / 'run_config.json', config)
            environment = {**os.environ, 'JWST_GPU_WORKERS': '1'}
            for name in ('JWST_BC_CASE_REQUEST', FLOW_ENV, REGION_DYNAMIC_CHECK_ENV):
                environment.pop(name, None)
            if flight.get('flow') is not None:
                atomic_json(directory / FLOW_FILE, flight['flow'])
                environment[FLOW_ENV] = str(directory / FLOW_FILE)
                if config['controller'] == 'bc':
                    environment[REGION_DYNAMIC_CHECK_ENV] = str(Path(config['checkpoint']).parent)
            metrics = directory / 'metrics'
            command = [self.python, '-m', 'launchers.run_autonomous', *self.runtime_args,
                       '--run-config', str(directory / 'run_config.json'), '--run-id', directory.name,
                       '--out-dir', str(metrics), '--no-u2-handoff']
            atomic_json(directory / 'command.json', {'argv': command, 'cwd': str(PROJECT_ROOT)})
            slot = slots.get()
            try:
                if workers > 1:
                    root = Path(os.environ.get('KIT_PORTABLE_ROOT', Path.home() / '.cache/jwst_inspect'))
                    environment['KIT_PORTABLE_ROOT'] = str(root / f'worker_{slot}')
                with (directory / 'worker.log').open('w', encoding='utf-8') as log:
                    self._execute_native(command, log, environment, startup_status=metrics / 'status.json')
            finally:
                slots.put(slot)
            if on_finished is not None:
                with callback:
                    on_finished(index)
            return {'directory': str(directory), 'metrics': str(metrics)}

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            return list(pool.map(run_flight, range(len(flights))))
        except BaseException:
            self._stop_native_workers()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _run_checkpointed(self, directory, parameters, scenarios):
        """Attach case receipts to the original process grouping and shared environment reset lifecycle."""
        from autonomous.behavior_cloning.workflow_checkpoint import CaseCheckpoint, artifact_hashes
        from autonomous.behavior_cloning.p2_dataset import merge_demonstration_batches
        from autonomous.evaluation.recorder import merge_episode_recordings

        directory.mkdir(parents=True, exist_ok=True)
        plan = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': parameters, 'scenarios': scenarios})
        model_files = []
        for flag in ('--checkpoint', '--bc-dagger-teacher-config'):
            if flag in self.runtime_args:
                path = Path(self.runtime_args[self.runtime_args.index(flag) + 1])
                model_files.append(path)
                if flag == '--bc-dagger-teacher-config':
                    model_files.append(path.with_name('teacher_experiment.json'))
        if self.settings['base_config'].get('checkpoint'):
            model_files.append(self.settings['base_config']['checkpoint'])
        identity = {'cases': scenarios, 'parameters': parameters, 'config': self.settings['base_config'],
                    'limits': self.settings['limits'], 'arguments': self.runtime_args,
                    'models': artifact_hashes(model_files), 'backend': 'process', 'u2_handoff': self.u2_handoff,
                    'native_runtime': self.native_runtime_identity()}
        store = CaseCheckpoint(directory, identity, resume=self.settings.get('resume', False))
        atomic_json(directory / 'experiment.json', plan)
        recording = '--bc-dataset-dir' in self.runtime_args
        workers = min(int(os.environ.get('JWST_GPU_WORKERS', '1')), len(scenarios))
        if workers < 1:
            raise ValueError('Native flight worker count must be positive')
        slots = Queue()
        for slot in range(workers):
            slots.put(slot)

        pending = []
        for index in store.pending():
            parent = store.store.folder / ('case_' + store.ids[index])
            for attempt in sorted(parent.glob('attempt_*'), reverse=True):
                if self._commit_case_attempt(store, index, attempt, parameters, scenarios[index]):
                    break
            if store.load(index) is None:
                pending.append(index)
        variable = len({case.get('base_steps', case.get('episode_steps')) for case in scenarios}) > 1
        groups = ([pending] if pending else []) if workers == 1 and not variable else [[index] for index in pending]

        def run_group(group):
            """Use the ordinary launcher; each completed episode is frozen without rebuilding its stage."""
            cases = []
            for index in group:
                attempt = store.attempt_directory(index)
                atomic_json(attempt / 'case_identity.json', {'fingerprint': store.store.fingerprint, 'index': index})
                cases.append({'index': index, 'attempt': str(attempt)})
            request = Path(cases[0]['attempt']) / 'process_cases.json'
            group_scenarios = [scenarios[index] for index in group]
            group_plan = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': parameters,
                                              'scenarios': group_scenarios})
            atomic_json(request, {'schema': 'jwst-bc-process-cases-v2', 'plan': group_plan,
                                  'fingerprint': store.store.fingerprint, 'cases': cases,
                                  'native_runtime': identity['native_runtime']})
            group_directory = request.parent / 'process_flight'
            arguments = list(self.runtime_args)
            if recording:
                arguments[arguments.index('--bc-dataset-dir') + 1] = str(request.parent / 'process_dataset')
            slot = slots.get()
            committed = set()

            def commit_finished_cases():
                for case in cases:
                    if case['index'] not in committed and self._commit_case_attempt(
                            store, case['index'], Path(case['attempt']), parameters, scenarios[case['index']]):
                        committed.add(case['index'])

            try:
                cache = (None if workers == 1 and not variable else
                         Path(os.environ.get('KIT_PORTABLE_ROOT', Path.home() / '.cache/jwst_inspect')) / f'worker_{slot}')
                self._run_serial(group_directory, parameters, group_scenarios, cache_root=cache,
                                 runtime_args=arguments, case_request=request, on_progress=commit_finished_cases)
            finally:
                try:
                    commit_finished_cases()
                finally:
                    slots.put(slot)

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            list(pool.map(run_group, groups))
        except BaseException:
            self._stop_native_workers()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        saved = [store.load(index) for index in range(len(scenarios))]
        if not all(saved):
            raise ValueError('Native case group did not publish every completed case receipt')
        reports = [read_json(Path(item['metrics']) / 'flight_assessment.json') for item in saved]
        episodes = [episode for item in saved for episode in item['episodes']]
        merge_episode_recordings([Path(item['metrics']) for item in saved], directory / 'metrics',
                                  run_id=directory.name, allow_variable_budget=variable)
        atomic_json(directory / 'metrics/flight_assessment.json', {**reports[0], 'plan': plan,
                    'episodes': episodes, 'aggregate': aggregate_assessments(episodes),
                    'scenarios': [case for report in reports for case in report.get('scenarios', [])]})
        if recording:
            target = Path(self.runtime_args[self.runtime_args.index('--bc-dataset-dir') + 1])
            merge_demonstration_batches([Path(item['dataset']) for item in saved], target, resume=True)
        return {**aggregate_assessments(episodes), 'episodes': episodes}

    def _commit_case_attempt(self, store, index, attempt, parameters, scenario):
        """Adopt a physically complete matching attempt, including the child-complete/receipt-write crash gap."""
        if read_json(attempt / 'case_identity.json') != {'fingerprint': store.store.fingerprint, 'index': index}:
            return False
        if read_json(attempt / 'case_completed.json') != read_json(attempt / 'case_identity.json'):
            return False
        metrics = attempt / 'flight/metrics'
        status = read_json(metrics / 'status.json', {})
        if status.get('state') != 'completed' or status.get('error'):
            return False
        if not (metrics / 'flight_assessment.json').is_file():
            return False
        recording = '--bc-dataset-dir' in self.runtime_args
        if recording and read_json(attempt / 'dataset/manifest.json', {}).get('status') != 'completed':
            return False
        plan = validate_experiment({'schema': EXPERIMENT_SCHEMA, 'parameters': parameters, 'scenarios': [scenario]})
        result = self._read_assessment(attempt / 'flight', parameters, plan)
        paths = [metrics, attempt / 'case_identity.json', attempt / 'case_completed.json']
        paths += [attempt / 'dataset'] if recording else []
        store.commit(index, {**result, 'metrics': str(metrics),
                     'dataset': str(attempt / 'dataset') if recording else None}, artifact_paths=paths)
        return True

    def _run_serial(self, directory: Path, parameters: dict, scenarios: list[dict], *, cache_root=None,
                    runtime_args=None, case_request=None, on_progress=None) -> dict:
        """Run real PhysX through run_autonomous; a crash/missing receipt is an infrastructure failure."""
        command, plan = self._prepare_serial_command(directory, parameters, scenarios, runtime_args=runtime_args)
        environment = {**os.environ, 'JWST_GPU_WORKERS': '1',
                       **({'KIT_PORTABLE_ROOT': str(cache_root)} if cache_root is not None else {})}
        environment.pop('JWST_BC_CASE_REQUEST', None)
        if case_request is not None:
            environment['JWST_BC_CASE_REQUEST'] = str(case_request)
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            self._execute_native(command, log, environment, startup_status=directory / 'metrics/status.json',
                                 on_progress=on_progress)
        return self._read_assessment(directory, parameters, plan)

    def _prepare_serial_command(self, directory, parameters, scenarios, *, runtime_args=None):
        """Write one existing native flight's inputs; application reuse does not alter its parsed arguments."""
        directory.mkdir(parents=True, exist_ok=False)
        config = deepcopy(self.settings["base_config"])
        # Numerical experiments do not inherit image delivery choices from the teacher/model.
        config["capture"].update(option="optionA", semantic_gt=False, enabled=False)
        config["episodes"] = len(scenarios)
        # Scripted runs here are internal teachers. Only actual BC sampling flights are handed off.
        enabled = config.get('u2_handoff', False) if self.u2_handoff is None else self.u2_handoff
        config['u2_handoff'] = enabled and config.get('controller') == 'bc'
        if len(scenarios) == 1:
            case = scenarios[0]
            config['episode_length_steps'] = case.get('base_steps', case.get('episode_steps',
                                                                           config['episode_length_steps']))
        plan = validate_experiment({"schema": EXPERIMENT_SCHEMA, "parameters": parameters, "scenarios": scenarios})
        config_path, plan_path, limits_path = (
            directory / name for name in ("run_config.json", "experiment.json", "limits.json")
        )
        atomic_json(config_path, config)
        atomic_json(plan_path, plan)
        atomic_json(limits_path, self.settings["limits"])
        metrics = directory / "metrics"
        # The selected workstation Isaac Lab runtime is headless unless visualization is requested.
        arguments = self.runtime_args if runtime_args is None else runtime_args
        command = [self.python, "-m", "launchers.run_autonomous", *arguments,
                   "--run-config", str(config_path), "--flight-experiment", str(plan_path),
                   "--acceptance-limits", str(limits_path), "--run-id", directory.name, "--out-dir", str(metrics)]
        if config['u2_handoff']:
            relative = directory.resolve().relative_to(self.task_directory) if self.task_directory else Path('.')
            destination = self.handoff_root / relative if self.handoff_root else directory / 'u2_handoff'
            context = ('dagger_sampling' if '--bc-dagger-teacher-config' in arguments else
                       'bc_model_selection' if any(part.startswith('candidate_') for part in directory.parts) else
                       'bc_validation')
            command += ['--u2-handoff', '--u2-handoff-root', str(destination), '--u2-context', context]
        else:
            command += ['--no-u2-handoff']
        atomic_json(directory / "command.json", {"argv": command, "cwd": str(PROJECT_ROOT)})
        return command, plan

    def _read_assessment(self, directory, parameters, plan):
        """Verify the existing native receipt before either scalar or application-reuse callers score it."""
        report_path = directory / 'metrics/flight_assessment.json'
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("schema") != "jwst-flight-assessment-v1" or report.get("plan") != plan
                or report.get("limits") != self.settings["limits"]
                or len(report.get("episodes", [])) != len(plan['scenarios'])):
            raise ValueError("Flight assessment does not match the requested experiment")
        for name, value in parameters.items():
            applied = report["mission" if name in MISSION_PARAMETER_NAMES else "controller_parameters"]
            if not math.isclose(applied[name], value, rel_tol=1e-9):
                raise ValueError(f"Native run did not apply requested {name}")
        return {**aggregate_assessments(report["episodes"]), "episodes": report["episodes"]}

    def _execute_native(self, command, log, environment, *, startup_status=None, on_progress=None):
        """Bound startup separately from flight time and stop owned children on interruption or failure."""
        from autonomous.behavior_cloning.workflow_checkpoint import stop_requested

        with self._process_lock:
            if self._stopping.is_set():
                raise InterruptedError('Native flight batch is stopping')
            if self.execute is not subprocess.run:
                process = None
            else:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env=environment)
                self._processes.add(process)
        if process is None:
            return self.execute(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                                timeout=self.settings['timeout_seconds'], env=environment)
        try:
            started = time.monotonic()
            deadline = started + self.settings['timeout_seconds']
            startup_deadline = started + self.settings.get('startup_timeout_seconds', 180)
            ready = startup_status is None
            while True:
                if on_progress is not None:
                    on_progress()
                if stop_requested():
                    raise InterruptedError('BC flight stop requested; completed case receipts are retained')
                now = time.monotonic()
                ready = ready or startup_status.is_file()
                if now >= deadline:
                    raise subprocess.TimeoutExpired(command, self.settings['timeout_seconds'])
                if not ready and now >= startup_deadline:
                    raise TimeoutError('Isaac startup did not publish flight status within '
                                       f'{startup_deadline - started:g} seconds; inspect worker.log. '
                                       'Existing flight outputs are retained.')
                try:
                    code = process.wait(timeout=min(1.0, deadline - now))
                    break
                except subprocess.TimeoutExpired:
                    pass
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            self._stop_native_workers()
            raise
        finally:
            with self._process_lock:
                self._processes.discard(process)

    def _stop_native_workers(self):
        """Prevent later cases from starting and close this runner's active native processes only."""
        with self._process_lock:
            self._stopping.set()
            processes = list(self._processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
