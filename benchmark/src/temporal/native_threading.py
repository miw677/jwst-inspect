"""Measure supported native task-pool controls within the scheduler CPU grant."""
import os
from pathlib import Path

from handoff import digest, install


PATHS = ('/plugins/carb.tasking.plugin/threadCount', '/plugins/omni.tbb.globalcontrol/maxThreadCount')
LOOPS = ('/app/runLoops/main/rateLimitEnabled', '/app/runLoops/rendering_0/rateLimitEnabled')


def configure(native):
    """Pass explicit task-pool limits through the installed Kit launch contract."""
    requested = int(os.environ.get('G2_NATIVE_TASK_THREADS', '0'))
    available = min(len(os.sched_getaffinity(0)), int(os.environ['SLURM_CPUS_PER_TASK']))
    if requested < 0 or requested > available:
        raise ValueError(f'Native task threads requested={requested} available={available}')
    if requested:
        native.kit_args += ''.join(f' --{path}={requested}' for path in PATHS)
    pacing = os.environ.get('G2_NATIVE_RENDER_PACING', 'default')
    if pacing not in ('default', 'unlimited'):
        raise ValueError('Native render pacing must be default or unlimited')
    if pacing == 'unlimited':
        native.kit_args += ''.join(f' --{path}=false' for path in LOOPS)
    return requested


def pacing_readback():
    """Check that measured loop controls persist at each acquisition boundary."""
    import carb.settings
    held = {path: carb.settings.get_settings().get(path) for path in LOOPS}
    if os.environ.get('G2_NATIVE_RENDER_PACING', 'default') == 'unlimited' and any(value is not False for value in held.values()):
        raise ValueError(f'Native unlimited pacing did not persist: {held}')
    return held


def record(output, requested):
    """Verify the actual task settings before loading the scientific workload."""
    import carb.settings
    settings = carb.settings.get_settings()
    detected = {path: settings.get(path) for path in PATHS}
    if requested and any(value != requested for value in detected.values()):
        raise ValueError(f'Native task settings requested={requested} detected={detected}')
    diagnostic = ('/app/runLoops/main/rateLimitEnabled', '/app/asyncRendering', '/app/gatherRenderResults',
                  '/app/renderer/sleepMsOnFocus', '/app/renderer/sleepMsOutOfFocus', '/exts/omni.kit.renderer.core/present/enabled',
                  '/app/runLoops/main/rateLimitFrequency', '/app/runLoops/rendering_0/rateLimitFrequency')
    install(Path(output)/'threading.json', {'requested': requested, 'detected': detected,
        'pacing_mode': os.environ.get('G2_NATIVE_RENDER_PACING', 'default'), 'loop_limits': pacing_readback(),
        'cpu_affinity': sorted(os.sched_getaffinity(0)), 'slurm_cpus': int(os.environ['SLURM_CPUS_PER_TASK']),
        'pxr_thread_limit': os.environ.get('PXR_WORK_THREAD_LIMIT'), 'render_loop': {p: settings.get(p) for p in diagnostic},
        'implementation_sha256': digest(__file__), 'qualification': 'Task-pool configuration readback, not proof that every worker is busy. Zero preserves installed defaults.'})
    print(f'Native task threads requested={requested} detected={detected}', flush=True)
