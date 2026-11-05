"""Measure native capture and observation stages without changing their execution order."""
from contextlib import contextmanager
import functools
import inspect
import json
import os
from pathlib import Path
import resource
import threading
import time

from handoff import digest, install, load_json
from native_healthy import HealthyCallbacks


class StageTrace:
    """Retain nested wall and CPU intervals, including suspended renderer generators."""

    def __init__(self, root):
        self.root = Path(root)/'stage-timing'
        self.root.mkdir()
        self.stream = (self.root/'spans.jsonl').open('x')
        self.stack, self.restores, self.bindings = [], [], []
        self.sequence, self.step, self.owner = 0, None, threading.get_ident()
        self.closed = False
        self.nvtx = None
        if os.environ.get('G2_NATIVE_TIMELINE', '0') == '1':
            from torch.cuda import nvtx
            self.nvtx = nvtx

    @contextmanager
    def span(self, stage, detail=None):
        if self.step is None or threading.get_ident() != self.owner:
            yield {}
            return
        number = self.sequence
        self.sequence += 1
        parent = self.stack[-1] if self.stack else None
        self.stack.append(number)
        cpu = resource.getrusage(resource.RUSAGE_SELF)
        cpu_start, thread_start = cpu.ru_utime+cpu.ru_stime, time.thread_time_ns()
        start, status, error, metrics = time.monotonic_ns(), 'completed', None, {}
        if self.nvtx:
            self.nvtx.range_push(f'g2:{self.root.parent.name}:{self.step}:{number}:{stage}:{detail}')
        try:
            yield metrics
        except BaseException as failure:
            status, error = 'interrupted', type(failure).__name__
            raise
        finally:
            if self.nvtx:
                self.nvtx.range_pop()
            end, thread_end = time.monotonic_ns(), time.thread_time_ns()
            cpu = resource.getrusage(resource.RUSAGE_SELF)
            if self.stack.pop() != number:
                raise ValueError('Native timing spans lost their nested ordering')
            self.stream.write(json.dumps({'sequence': number, 'parent': parent, 'stage': stage, 'detail': detail,
                'step': self.step, 'start_ns': start, 'end_ns': end, 'wall_ns': end-start,
                'thread_cpu_ns': thread_end-thread_start, 'process_cpu_s': cpu.ru_utime+cpu.ru_stime-cpu_start,
                'status': status, 'error': error, 'metrics': metrics}, allow_nan=False)+'\n')
            if parent is None:
                self.stream.flush()
                print(f'Native stage timing role={self.root.parent.name} step={self.step} wall_s={(end-start)/1e9} spans={self.sequence} status={status}', flush=True)

    def wrap(self, owner, method, stage, *, detail_parameter=None, result_metrics=False):
        original = getattr(owner, method)
        signature = inspect.signature(original)
        source = Path(inspect.getsourcefile(inspect.unwrap(original))).resolve()
        self.bindings.append({'stage': stage, 'method': method, 'source': str(source), 'sha256': digest(source),
                              'generator': inspect.isgeneratorfunction(original), 'signature': str(signature)})
        def detail(args, kwargs):
            return signature.bind(*args, **kwargs).arguments.get(detail_parameter) if detail_parameter else None
        if inspect.isgeneratorfunction(original):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                with self.span(stage, detail(args, kwargs)):
                    return (yield from original(*args, **kwargs))
        else:
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                with self.span(stage, detail(args, kwargs)) as metrics:
                    result = original(*args, **kwargs)
                    if result_metrics:
                        metrics.update(result)
                    return result
        setattr(owner, method, wrapped)
        self.restores.append((owner, method, original))

    def wrap_driver(self, module):
        """Measure the existing generator driver's updates without changing its protocol."""
        original = module.drive_updates
        source = Path(inspect.getsourcefile(original)).resolve()
        self.bindings.append({'stage': 'capture_app_update', 'method': 'drive_updates',
                              'source': str(source), 'sha256': digest(source), 'generator': False})
        @functools.wraps(original)
        def wrapped(steps, update):
            def timed_update():
                with self.span('capture_app_update'):
                    return update()
            return original(steps, timed_update)
        module.drive_updates = wrapped
        self.restores.append((module, 'drive_updates', original))

    def close(self):
        if self.closed:
            return
        self.closed = True
        for owner, method, original in reversed(self.restores):
            setattr(owner, method, original)
        self.stream.close()
        install(self.root/'receipt.json', {'schema': 'g2_native_stage_timing_v1', 'spans': self.sequence,
                'open_spans': len(self.stack), 'trace_sha256': digest(self.root/'spans.jsonl'),
                'implementation_sha256': digest(__file__), 'bindings': self.bindings,
                'nvtx_enabled': self.nvtx is not None,
                'qualification': 'Host wall intervals include native generator update waits; CPU counters are measured separately; no CUDA synchronization or kernel-time attribution'})


class TimedHealthyCallbacks(HealthyCallbacks):
    """Instrument the existing healthy path while retaining every callback and output."""

    def __init__(self, hook, session, controller):
        super().__init__(hook, session, controller)
        self.trace = StageTrace(self.root)
        owner = hook.capture_owner
        try:
            if os.environ.get('G2_TARGET_SCENE_EDIT_PROOF', '0') == '1':
                from native_scene_edit_proof import run as prove_edits
                prove_edits(hook, self.root/'scene-edit-proof')
            for target, method, name in (
                (hook, 'capture', 'capture'), (owner, 'capture', 'native_capture'),
                (owner, '_prepare_sensor_frame', 'sensor_pose_preparation'),
                (owner.storage, 'commit_pair', 'native_pair_persistence'),
                (hook.target_readback, 'read', 'target_readback'),
                (hook.target_readback, '_read_mount', 'target_mount_transform'),
                (hook.target_readback, 'record', 'target_validation'),
                (self, '_prepare', 'observation_preparation'), (self.proxy, 'acquire', 'rgb_proxy_acquisition'),
                (self, '_decide', 'decision'), (session, 'infer', 'model_inference')):
                self.trace.wrap(target, method, name)
            self.trace.wrap(hook.target_readback, '_check_static_scene', 'target_scene_scan', result_metrics=True)
            module = inspect.getmodule(type(owner))
            self.trace.wrap_driver(module)
            self.trace.wrap(module, 'wait_for_viewport_frames_steps', 'viewport_wait')
            from native_capture_phases import install_phases
            install_phases(owner, module, self.trace)
            import group3_capture
            self.trace.wrap(group3_capture, 'retain_pair', 'benchmark_pair_retention')
            install(self.trace.root/'identity.json', {'schema': 'g2_native_stage_timing_identity_v1',
                'role': self.root.name, 'clock': controller.clock, 'bindings': self.trace.bindings,
                'implementation_sha256': digest(__file__), 'thread_id': self.trace.owner})
        except BaseException:
            self.trace.close()
            super().close()
            raise

    def before_step(self, **kwargs):
        self.trace.step = kwargs['step']
        profile = self.trace.nvtx and self.trace.step == int(os.environ['G2_TIMELINE_STEP'])
        if profile:
            self.trace.nvtx.range_push('g2_capture_profile')
        try:
            with self.trace.span('before_step') as metrics:
                from native_process_activity import check_active
                check_active('callback_start')
                from native_threading import pacing_readback
                metrics['loop_limits_before'] = pacing_readback()
                result = super().before_step(**kwargs)
                check_active('callback_end')
                metrics['loop_limits_after'] = pacing_readback()
                return result
        finally:
            if profile:
                self.trace.nvtx.range_pop()
            self.trace.step = None

    def close(self):
        try:
            super().close()
        finally:
            self.trace.close()


def audit(native, output):
    """Account for every timed step with nonoverlapping exclusive stage durations."""
    import csv
    from collections import defaultdict
    native, output = Path(native), Path(output)
    groups, all_rows, sources, readiness, scans, phases = defaultdict(list), [], {}, [], [], []
    for role in load_json(native/'result.json')['arms']:
        root = native/role/'stage-timing'
        receipt = load_json(root/'receipt.json')
        path = root/'spans.jsonl'
        if receipt['trace_sha256'] != digest(path) or receipt['implementation_sha256'] != digest(__file__) or receipt['open_spans']:
            raise ValueError('Native timing trace is incomplete or changed')
        identity = load_json(root/'identity.json')
        phase_receipt = load_json(root/'capture-phases.json')
        from native_capture_phases import __file__ as phase_source
        if phase_receipt['implementation_sha256'] != digest(phase_source) or not phase_receipt['original_statements_preserved']:
            raise ValueError('Native capture phase implementation changed')
        native_api = phase_receipt['native_api']
        if native_api and digest(native_api['path']) != native_api['sha256']:
            raise ValueError('Native capture completion API changed')
        if receipt['bindings'] != identity['bindings'] or identity['role'] != role:
            raise ValueError('Native timing binding identity changed')
        for binding in receipt['bindings']:
            if digest(binding['source']) != binding['sha256']:
                raise ValueError('Timed native method source changed')
            if 'adapter_source' in binding and digest(binding['adapter_source']) != binding['adapter_sha256']:
                raise ValueError('Deferred native PNG adapter changed')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        by_id = {row['sequence']: row for row in rows}
        if len(rows) != receipt['spans'] or set(by_id) != set(range(len(rows))):
            raise ValueError('Native timing span census is incomplete')
        children = defaultdict(list)
        for row in rows:
            recovered_png_attempt = row['stage'] == 'png_decode_validation' and row['status'] == 'interrupted'
            if (row['status'] != 'completed' and not recovered_png_attempt) or row['wall_ns'] != row['end_ns']-row['start_ns'] or row['wall_ns'] < 0:
                raise ValueError('Native timing contains an interrupted or invalid interval')
            if row['parent'] is not None:
                parent = by_id[row['parent']]
                if parent['step'] != row['step'] or not parent['start_ns'] <= row['start_ns'] <= row['end_ns'] <= parent['end_ns']:
                    raise ValueError('Native timing child lies outside its parent')
                children[row['parent']].append(row)
        roots = [row for row in rows if row['parent'] is None]
        decisions = load_json(native/role/'healthy/result.json')['decisions']
        if len(roots) != decisions or {row['step'] for row in roots} != set(range(decisions)) or any(row['stage'] != 'before_step' for row in roots):
            raise ValueError('Native timing omitted a recorded decision')
        for row in rows:
            ordered = sorted(children[row['sequence']], key=lambda item: item['start_ns'])
            if any(left['end_ns'] > right['start_ns'] for left, right in zip(ordered, ordered[1:])):
                raise ValueError('Native timing siblings overlap')
            exclusive = row['wall_ns']-sum(child['wall_ns'] for child in ordered)
            item = {**row, 'role': role, 'exclusive_wall_ns': exclusive}
            all_rows.append(item)
            groups[(role, row['stage'], row['detail'])].append(item)
            if row['stage'] == 'renderer_capture':
                if [child['stage'] for child in ordered] != ['renderer_settings', 'viewport_configuration', 'viewport_wait', 'render_product_validation', 'png_readback_write_decode']:
                    raise ValueError('Capture phase instrumentation omitted or reordered native stages')
                png = ordered[-1]
                parts = sorted(children[png['sequence']], key=lambda child: child['start_ns'])
                expected_parts = ['capture_request', 'capture_future_wait']
                deferred = phase_receipt['completion_mode'] == 'pair_drain'
                if phase_receipt['completion_mode'] == 'drain':
                    expected_parts.append('native_capture_drain')
                elif phase_receipt['completion_mode'] not in ('updates', 'pair_drain'):
                    raise ValueError('Unknown capture completion mode')
                if [child['stage'] for child in parts] != [*expected_parts, 'png_deferred' if deferred else 'png_persistence_completion']:
                    raise ValueError('Capture completion phases are incomplete')
                completion = parts[-1]
                if deferred:
                    tails = [item for item in rows if item['stage'] == 'deferred_png_validation' and item['step'] == row['step'] and item['detail'] == row['detail']]
                    if len(tails) != 1 or tails[0]['start_ns'] < row['end_ns']:
                        raise ValueError('Deferred PNG validation is missing or out of order')
                    tail = tails[0]
                    if any(tail['metrics'].get(key) != completion['metrics'].get(key) for key in ('path', 'frame_number')) or tail['metrics'].get('bytes', 0) <= 0:
                        raise ValueError('Deferred PNG validation lost its captured frame identity')
                    tail_parts = children[tail['sequence']]
                    if len(tail_parts) != 1 or tail_parts[0]['stage'] != 'png_persistence_completion':
                        raise ValueError('Deferred PNG validation omitted the native completion tail')
                    completion = tail_parts[0]
                decode = sorted((child for child in children[completion['sequence']] if child['stage'] == 'png_decode_validation'), key=lambda child: child['start_ns'])
                if not decode or decode[-1]['status'] != 'completed' or any(child['status'] != 'interrupted' for child in decode[:-1]):
                    raise ValueError('PNG phase lacks complete decode and dimension validation')
                phases.append({'role': role, 'step': row['step'], 'renderer': row['detail'], 'completion_mode': phase_receipt['completion_mode'],
                    **{child['stage']+'_s': child['wall_ns']/1e9 for child in [*ordered, *parts]},
                    'png_persistence_completion_s': completion['wall_ns']/1e9,
                    'png_decode_s': sum(child['wall_ns'] for child in decode)/1e9, 'png_decode_attempts': len(decode),
                    'recovered_png_errors': [child['error'] for child in decode[:-1]],
                    'future_updates': sum(child['stage'] == 'capture_app_update' for child in children[parts[1]['sequence']]),
                    'png_pending_updates': sum(child['stage'] == 'capture_app_update' for child in children[completion['sequence']])})
            if row['stage'] == 'pair_png_completion':
                if [child['stage'] for child in ordered] != ['native_capture_drain', 'deferred_png_validation', 'deferred_png_validation']:
                    raise ValueError('Pair completion omitted its drain or image validations')
                if by_id[row['parent']]['stage'] != 'native_capture':
                    raise ValueError('Pair completion escaped the guarded native capture')
                published = [item for item in rows if item['stage'] == 'native_pair_persistence' and item['step'] == row['step']]
                if len(published) != 1 or published[0]['start_ns'] < row['end_ns']:
                    raise ValueError('Native pair was published before image validation')
            if row['stage'] == 'viewport_wait':
                renderer = by_id[row['parent']]
                updates = [child for child in ordered if child['stage'] == 'capture_app_update']
                if renderer['stage'] != 'renderer_capture' or len(updates) != len(ordered):
                    raise ValueError('Viewport readiness timing has an unexpected caller or update path')
                readiness.append({'role': role, 'step': row['step'], 'renderer': renderer['detail'],
                                  'wall_s': row['wall_ns']/1e9, 'driver_updates': len(updates),
                                  'app_update_s': sum(child['wall_ns'] for child in updates)/1e9,
                                  'poll_and_trace_s': exclusive/1e9})
            if row['stage'] == 'target_readback':
                if sorted(child['stage'] for child in ordered) != ['target_mount_transform', 'target_scene_scan']:
                    raise ValueError('Target timing omitted its full scene scan or uncached mount read')
            if row['stage'] == 'target_scene_scan':
                metrics = row['metrics']
                if (by_id[row['parent']]['stage'] != 'target_readback' or metrics.get('mode') not in ('full', 'changed', 'reuse')
                        or not metrics.get('notices_active') or any(metrics['initial_census'][key] <= 0 or metrics[key] < 0 for key in ('prims', 'attributes'))
                        or (metrics['mode'] == 'full' and metrics['prims'] <= 0)):
                    raise ValueError('Target validation omitted its scene census or active invalidation listener')
                scans.append({'role': role, 'step': row['step'], 'wall_s': row['wall_ns']/1e9,
                              'thread_cpu_s': row['thread_cpu_ns']/1e9, **row['metrics']})
        if sum(row['wall_ns'] for row in roots) != sum(row['exclusive_wall_ns'] for row in all_rows if row['role'] == role):
            raise ValueError('Native timing partition does not conserve wall time')
        sources[role] = {'trace_sha256': digest(path), 'receipt_sha256': digest(root/'receipt.json'), 'capture_phases_sha256': digest(root/'capture-phases.json')}
    output.mkdir(parents=True, exist_ok=True)
    temporary = output/'stages.csv.tmp'
    with temporary.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    temporary.replace(output/'stages.csv')
    summary = []
    for (role, stage, detail), rows in groups.items():
        summary.append({'role': role, 'stage': stage, 'detail': detail, 'calls': len(rows),
                        'inclusive_s': sum(row['wall_ns'] for row in rows)/1e9,
                        'exclusive_s': sum(row['exclusive_wall_ns'] for row in rows)/1e9,
                        'thread_cpu_s': sum(row['thread_cpu_ns'] for row in rows)/1e9,
                        'process_cpu_s': sum(row['process_cpu_s'] for row in rows)})
    report = {'schema': 'g2_native_stage_timing_audit_v1', 'passed': True, 'sources': sources,
              'stages_sha256': digest(output/'stages.csv'), 'summary': summary,
              'readiness': readiness, 'target_scans': scans, 'capture_phases': phases,
              'full_mission_accepted': False, 'long_run_preflight_passed': False,
              'qualification': 'Nested inclusive durations must not be added; exclusive wall times partition the measured before-step interval; CPU time is not GPU kernel time'}
    install(output/'receipt.json', report)
    print(f'Native stage audit spans={len(all_rows)} groups={len(summary)} output={output}', flush=True)
    return report
