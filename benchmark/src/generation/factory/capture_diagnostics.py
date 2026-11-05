"""Opt-in capture experiments with runtime setting receipts."""
import json
import math
from pathlib import Path

SETTING_PATHS = (
    '/rtx/post/tonemap/op', '/rtx/post/tonemap/filmIso',
    '/rtx/post/tonemap/exposureTime', '/rtx/post/tonemap/fNumber',
    '/rtx/post/tonemap/responsivity', '/rtx/post/tonemap/maxWhiteLuminance',
    '/rtx/post/tonemap/whiteScale', '/rtx/post/histogram/enabled',
    # Renderer state that persists between captures. The pinned container enables a
    # spatially jittered light cache blended over 48 frames of temporal reuse in both
    # render modes, which is state a repeated render inherits rather than rebuilds.
    # Exposed here so a diagnostic can turn it off and measure the difference; nothing
    # changes unless a capture experiment asks for it.
    '/rtx/pathtracing/cached/enabled',
    '/rtx/pathtracing/lightcache/cached/enabled',
    '/rtx/pathtracing/lightcache/cached/forceReset',
    '/rtx/pathtracing/lightcache/cached/temporalReuse',
    '/rtx/pathtracing/lightcache/cached/enableSpatialJittering',
    '/rtx/pathtracing/rayguide/forceReset',
    '/rtx/pathtracing/rayguide/temporalReuse',
    '/rtx/pathtracing/preDenoisedResultAOV',
    '/rtx/pathtracing/spp',
    '/rtx/pathtracing/totalSpp',
    '/rtx/raytracing/cached/enabled',
    '/rtx/raytracing/lightcache/spatialCache/forceReset',
    '/rtx/raytracing/lightcache/spatialCache/temporalReuse',
    '/rtx/raytracing/lightcache/spatialCache/enableSpatialJittering',
    '/rtx/rtpt/cached/enabled',
    '/rtx/rtpt/cached/jitterPosition',
    '/rtx/rtpt/lightcache/cached/enabled',
    # Temporal denoising keeps up to 100 frames of history, which is per-frame state the
    # real-time renderer inherits rather than rebuilds.
    '/rtx/indirectDiffuse/denoiser/temporal/enabled',
    '/rtx/indirectDiffuse/denoiser/temporal/maxHistory',
)


def validate_options(options):
    if not isinstance(options, dict):
        raise ValueError('capture_experiment must be a mapping')
    if set(options) - {'enabled', 'warmup_updates', 'settings'}:
        raise ValueError('Unknown capture experiment option')
    count = options.get('warmup_updates', 0)
    if type(count) is not int or count < 0:
        raise ValueError('warmup_updates must be a nonnegative integer')
    for key, value in options.get('settings', {}).items():
        if key not in SETTING_PATHS or not isinstance(value, (int, float, bool)):
            raise ValueError(f'Unsupported capture setting: {key}')
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite capture setting: {key}')
    return options


def snapshot(manager, camera_path):
    stage = __import__('omni.usd', fromlist=['get_context']).get_context().get_stage()
    overrides = {}
    for path in (camera_path, str(manager.render_product_path)):
        prim = stage.GetPrimAtPath(path)
        if prim:
            overrides[path] = {a.GetName(): str(a.Get()) for a in prim.GetAttributes()
                               if a.HasAuthoredValueOpinion() and any(t in a.GetName().lower()
                               for t in ('exposure', 'tonemap', 'histogram'))}
    return {'settings': {key: manager.settings.get(key) for key in SETTING_PATHS},
            'authored_camera_product_settings': overrides,
            'renderer': manager.settings.get('/rtx/rendermode')}


def begin(manager, camera_path):
    options = validate_options(manager.config.get('renderer', {}).get('capture_experiment', {}))
    if not options.get('enabled', False):
        return None
    receipt = {'requested': options, 'before': snapshot(manager, camera_path)}
    for key, value in options.get('settings', {}).items():
        if manager.settings.get(key) is None:
            raise ValueError(f'Renderer setting is unavailable: {key}')
        if manager.settings.get(key) != value:
            manager.settings.set(key, value)
    manager._update(options.get('warmup_updates', 0))
    receipt['before_capture'] = snapshot(manager, camera_path)
    print(f'Capture experiment settings: {json.dumps(receipt)}', flush=True)
    return receipt


def finish(manager, camera_path, output_name, receipt):
    if receipt is None:
        return
    receipt['after_capture'] = snapshot(manager, camera_path)
    requested = receipt['requested'].get('settings', {})
    receipt['settings_retained'] = all(receipt[phase]['settings'][key] == value
                                     for phase in ('before_capture', 'after_capture')
                                     for key, value in requested.items())
    path = Path(manager.output_dir) / f'{output_name}_capture_settings.json'
    path.write_text(json.dumps(receipt, indent=2))
    if not receipt['settings_retained']:
        raise RuntimeError(f'Capture changed requested settings: {path}')
