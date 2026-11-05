"""Retain actual viewport readiness while physics remains paused."""
import inspect
import json
import math
import os
from pathlib import Path
import threading
import time

from handoff import digest, install


def cache_inventory(root):
    """Record cache metadata without reading or modifying live compiler buffers."""
    files, errors = [], []
    try:
        for p in sorted(root.rglob('*')):
            try:
                if p.is_file():
                    stat = p.stat()
                    files.append({'path':str(p.relative_to(root)), 'bytes':stat.st_size, 'mtime_ns':stat.st_mtime_ns})
            except OSError as error:
                errors.append({'path':str(p), 'error':str(error)})
    except OSError as error:
        errors.append({'path':str(root), 'error':str(error)})
    return {'path':str(root), 'exists':root.exists(), 'files':files, 'metadata_errors':errors}


def warmup(viewport, environment, recorder, control, output):
    """Require native frame notifications and retain the original physical-state guard."""
    import carb.settings
    import omni.kit.app
    import omni.timeline
    from interface.isaac.isaac_camera_display import pause_physics_for_rendering, wait_for_viewport_frames_steps
    if viewport is None:
        raise ValueError('Native warm-up requires a viewport')
    baseline = inspect.signature(wait_for_viewport_frames_steps).parameters
    frames = int(os.environ.get('G2_NATIVE_WARMUP_FRAMES', '3'))
    stall = float(os.environ.get('G2_NATIVE_WARMUP_STALL_S', '600'))
    cadence = float(os.environ.get('G2_NATIVE_WARMUP_HEARTBEAT_S', '5'))
    if frames < baseline['frames'].default or not all(math.isfinite(v) and v > 0 for v in (stall, cadence)) or cadence >= stall:
        raise ValueError('Warm-up must preserve the native frame floor and positive stall cadence')
    output = Path(output)
    output.mkdir()
    cache_setting = '/rtx/shaderDb/driverShaderCachePath'
    cache_value = carb.settings.get_settings().get(cache_setting)
    if not isinstance(cache_value, str) or not cache_value or not Path(cache_value).is_absolute() or '${' in cache_value:
        raise ValueError(f'Native driver shader cache setting is not an absolute resolved path: {cache_setting}={cache_value!r}')
    cache = Path(cache_value)
    native_source = Path(inspect.getsourcefile(wait_for_viewport_frames_steps))
    requirement = {'path':str(native_source), 'sha256':digest(native_source), 'notifications':baseline['frames'].default}
    initial_cache = cache_inventory(cache)
    started = time.monotonic_ns()
    lock, stop = threading.RLock(), threading.Event()
    state = {'notifications':0, 'delivered_frames':0, 'last_frame_ns':started, 'update_started_ns':None, 'updates':0}
    failure, ready, subscription, callback_error = None, False, None, None
    subscribing = True
    recorder.update_runtime(viewport_ready=False, viewport_state='warming_up')
    with (output/'events.jsonl').open('x') as stream:
        def event(kind, **fields):
            with lock:
                row = {'event':kind, 'monotonic_ns':time.monotonic_ns(), **state, **fields}
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                stream.flush()
                print(f'Native warm-up {json.dumps(row)}', flush=True)
        def on_frame(*args):
            nonlocal callback_error
            try:
                with lock:
                    state['notifications'] += 1
                    if not subscribing:
                        gap = (time.monotonic_ns()-state['last_frame_ns'])/1e9
                        if gap >= stall:
                            callback_error = TimeoutError(f'Viewport delivered frame after stall detected={gap} configured={stall}')
                            event('late_frame', frame_age_s=gap)
                        state['delivered_frames'] += 1
                        state['last_frame_ns'] = time.monotonic_ns()
                    event('initial_notification' if subscribing else 'delivered_frame')
            except BaseException as error:
                callback_error = error
        def heartbeat():
            nonlocal callback_error
            try:
                while not stop.wait(cadence):
                    with lock:
                        age = (time.monotonic_ns()-state['last_frame_ns'])/1e9
                        if age >= stall:
                            event('stall_failure', frame_age_s=age)
                            callback_error = TimeoutError(f'Viewport frame stall detected={age} configured={stall}')
                            return
                        event('heartbeat')
            except BaseException as error:
                callback_error = error
        worker = threading.Thread(target=heartbeat, name='viewport-readiness', daemon=True)
        event('start', required_notifications=frames, stall_s=stall, heartbeat_s=cadence, cache=initial_cache,
              cache_setting=cache_setting, native_requirement=requirement)
        worker.start()
        try:
            with pause_physics_for_rendering(timeline=omni.timeline.get_timeline_interface(), viewport=viewport,
                    settings=carb.settings.get_settings(), snapshot=environment.get_capture_snapshot, hold_overview=False):
                subscription = viewport.subscribe_to_frame_change(on_frame)
                subscribing = False
                while True:
                    if callback_error is not None:
                        raise RuntimeError('Viewport readiness listener or heartbeat failed') from callback_error
                    with lock:
                        if state['notifications'] >= frames and state['delivered_frames'] >= frames - 1:
                            ready = True
                            break
                        age = (time.monotonic_ns()-state['last_frame_ns'])/1e9
                    if control.command() == 'stop':
                        raise RuntimeError('Native warm-up stopped by control')
                    if age >= stall:
                        event('stall_failure', frame_age_s=age)
                        raise TimeoutError(f'Viewport delivered no new frame for {age} seconds; configured={stall}')
                    with lock:
                        state['update_started_ns'] = time.monotonic_ns()
                    omni.kit.app.get_app().update()
                    with lock:
                        state['updates'] += 1
                        state['update_started_ns'] = None
                subscription = None
                stop.set()
                worker.join()
                if callback_error is not None:
                    raise RuntimeError('Viewport readiness observer failed before physics resume') from callback_error
            recorder.update_runtime(viewport_ready=True, viewport_state='ready')
            event('ready')
        except BaseException as error:
            ready = False
            failure = {'type':type(error).__name__, 'message':str(error)}
            recorder.update_runtime(viewport_ready=False, viewport_state='error', viewport_error=str(error))
            event('failure', failure=failure)
            raise
        finally:
            subscription = None
            stop.set()
            worker.join()
            stream.flush()
            receipt = {'schema':'g2_native_viewport_warmup_v2', 'job':os.environ['SLURM_JOB_ID'], 'pid':os.getpid(),
                'ready':ready, 'failure':failure, 'started_ns':started, 'finished_ns':time.monotonic_ns(), **state,
                'required_notifications':frames, 'stall_s':stall, 'heartbeat_s':cadence,
                'initial_cache':initial_cache, 'final_cache':cache_inventory(cache), 'events_sha256':digest(output/'events.jsonl'),
                'cache_setting':cache_setting, 'native_requirement':requirement,
                'implementation_sha256':digest(__file__), 'physics_guard':'Group3 pause_physics_for_rendering',
                'qualification':'Actual frame events establish readiness; heartbeats, CPU activity and compiler wait messages never reset the frame stall window.'}
            install(output/'receipt.json', receipt)
    return ready
