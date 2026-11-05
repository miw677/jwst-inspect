"""Export a pinned private pilot and apply reviewed live-delivery integration points."""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path

from handoff import digest, install, load_json

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'benchmark/configs/g2_live_delivery_harness.json'


def replace(source, old, new, *, count=1):
    if source.count(old) != count:
        raise ValueError(f'Pinned pilot integration point changed: {old!r}')
    return source.replace(old, new)


def adapt(name, source):
    """Keep native execution and review gates while allowing evidenced delayed images."""
    if name == 'run_group3_pilot.py':
        source = replace(source, '    uuid, budget = allocation()', "    if args.probe_steps is None:\n        raise ValueError('Development delivery settings require a bounded native probe')\n    uuid, budget = allocation()")
        source = replace(source, 'from group3_action import Group3FlightController, Group3PilotCallbacks', 'from group3_action import Group3FlightController\n    from live_sensor_delivery import LiveDeliveryCallbacks as Group3PilotCallbacks')
        source = replace(source, "            camera = CameraRecorder(root / 'camera'", "            source_camera = CameraRecorder(root / 'source_camera', root=root, clock=clock.clock, identity=producer)\n            stack.callback(source_camera.close)\n            camera = CameraRecorder(root / 'camera'")
        source = replace(source, 'Group3CaptureHook(capture, camera,', 'Group3CaptureHook(capture, source_camera,')
        source = replace(source, '            callbacks = Group3PilotCallbacks(hook, session, bound)', '            callbacks = Group3PilotCallbacks(hook, session, bound)\n            stack.callback(callbacks.close)')
        source = replace(source, "'diagnostics': timing['diagnostics'],", "'diagnostics': timing['diagnostics'], 'captured': timing['captured'],")
    elif name == 'group3_pilot_inputs.py':
        source = replace(source, "Path(__file__).resolve().parents[2] / '.native-runtime'", "SOURCE_CONFIG.resolve().parents[1] / '.native-runtime'", count=2)
    elif name == 'group3_pilot_review.py':
        source = replace(source, "frame['control_step'] != before['step']", "frame['control_step'] > before['step']")
        source = replace(source, 'Capture and action belong to different native steps', 'Capture belongs to a future step or another native episode')
        source = replace(source, "captured=row['has_observation']", "captured=evidence.read(arm / 'progress' / f\"event_{row['step'] - 1}.json\")['captured']")
    return source


def prepare(output, *, suite=False, sensor_proxy=False, operating=False, temporal=False, controls=False, guarded=True, target_readback=False, exposure=False, healthy=False, stage_timing=False, factorial_activity=False, separate_arm=False):
    """Verify immutable exported source before use or resume."""
    output = Path(output).resolve()
    timing = os.environ.get('G2_FACTORIAL_STAGE_TIMING', '0')
    if timing not in ('0', '1') or timing == '1' and not factorial_activity:
        raise ValueError('Factorial stage timing requires a factorial activity harness')
    if separate_arm and not factorial_activity:
        raise ValueError('Separate-arm capture requires factorial activity')
    if factorial_activity and (not controls or stage_timing):
        raise ValueError('Factorial activity requires the control adapter without healthy timing')
    if stage_timing and not (healthy and target_readback):
        raise ValueError('Stage timing requires the healthy target-readback path')
    if healthy and (not exposure or controls):
        raise ValueError('Healthy telemetry requires an exposure family without factorial controls')
    if exposure and controls:
        raise ValueError('Exposure probes need their own healthy realization before using factorial controls')
    temporal = temporal or controls or exposure
    operating = operating or temporal
    sensor_proxy = sensor_proxy or operating
    if suite and sensor_proxy:
        raise ValueError('Select one native experiment adapter per exported harness')
    output.relative_to(ROOT / 'benchmark/.native-runtime')
    if any(path.is_symlink() for path in output.rglob('*')):
        raise ValueError('Private pilot source contains a symlink')
    pin = load_json(CONFIG)
    commit = subprocess.check_output(['git', 'rev-parse', pin['commit']+'^{commit}'], cwd=ROOT, text=True).strip()
    if commit != pin['commit']:
        raise ValueError('Pilot source requires its full pinned commit')
    files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', commit, '--', 'benchmark/src/perception', 'benchmark/configs', 'benchmark/interface'], cwd=ROOT, text=True).splitlines()
    originals, generated = {}, {}
    for name in files:
        relative = Path(name).relative_to('benchmark')
        data = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)
        originals[str(relative)] = hashlib.sha256(data).hexdigest()
        if relative.suffix == '.py':
            data = adapt(relative.name, data.decode()).encode()
            if suite:
                from native_timing_suite import adapt_suite
                data = adapt_suite(relative.name, data.decode()).encode()
            if sensor_proxy:
                from native_sensor_proxy import adapt_proxy
                data = adapt_proxy(relative.name, data.decode()).encode()
            if operating:
                from native_operating_profile import adapt_operating
                data = adapt_operating(relative.name, data.decode()).encode()
            if temporal and relative.name == 'run_group3_pilot.py':
                data = replace(data.decode(), '    from native_operating_profile import admit', '    from native_temporal_admission import admit').encode()
            if exposure:
                from native_exposure import adapt_exposure
                data = adapt_exposure(relative.name, data.decode()).encode()
            if controls and relative.name == 'run_group3_pilot.py':
                data = replace(data.decode(), 'from native_operating_profile import OperatingCallbacks as Group3PilotCallbacks',
                               'from native_independent_controls import ControlCallbacks as Group3PilotCallbacks').encode()
            if healthy and relative.name == 'run_group3_pilot.py':
                source = replace(data.decode(), 'from native_operating_profile import OperatingCallbacks as Group3PilotCallbacks',
                                 'from native_healthy import HealthyCallbacks as Group3PilotCallbacks')
                source = replace(source, '    from native_temporal_admission import admit',
                                 '    import native_healthy\n    args.healthy_adapter_sha256 = sha256(native_healthy.__file__)\n    from native_temporal_admission import admit')
                data = source.encode()
            if (stage_timing or factorial_activity) and relative.name == 'run_group3_pilot.py':
                data = replace(data.decode(), "    native.backend = 'isaac_physx'",
                               "    from native_threading import configure as configure_threads, record as record_threads\n    requested_threads = configure_threads(native)\n    native.backend = 'isaac_physx'").encode()
                data = replace(data.decode(), '            application = AppLauncher(native).app',
                               '            application = AppLauncher(native).app\n        record_threads(args.output, requested_threads)').encode()
                if stage_timing:
                    data = replace(data.decode(), 'from native_healthy import HealthyCallbacks as Group3PilotCallbacks',
                                   'from native_stage_timing import TimedHealthyCallbacks as Group3PilotCallbacks').encode()
                else:
                    data = replace(data.decode(), 'from native_independent_controls import ControlCallbacks as Group3PilotCallbacks',
                                   'from native_factorial_activity import ActivityCallbacks as Group3PilotCallbacks').encode()
                    if timing == '1':
                        data = replace(data.decode(), 'from native_factorial_activity import ActivityCallbacks as Group3PilotCallbacks',
                                       'from native_factorial_stage_timing import TimedActivityCallbacks as Group3PilotCallbacks').encode()
                        data = replace(data.decode(), '            stack.callback(callbacks.close)',
                                       '            stack.callback(callbacks.close)\n            callbacks.bind_loop(recorder, control)').encode()
                data = replace(data.decode(), '    from group3_pilot_telemetry import NativeTelemetry',
                               '    from group3_pilot_telemetry import NativeTelemetry\n    from native_process_activity import ProcessActivity').encode()
                data = replace(data.decode(), "        monitor = stack.enter_context(NativeTelemetry(uuid, args.output / 'gpu_samples.jsonl', budget))",
                               "        monitor = stack.enter_context(NativeTelemetry(uuid, args.output / 'gpu_samples.jsonl', budget))\n        stack.enter_context(ProcessActivity(uuid, args.output))").encode()
            if (stage_timing or factorial_activity) and relative.name == 'run_group3_pilot.py':
                data = replace(data.decode(), '    from interface.isaac.isaac_simulation_adapter import _warmup_overview',
                               '    from native_viewport_warmup import warmup as _warmup_overview').encode()
                data = replace(data.decode(), '_warmup_overview(viewport, environment, recorder, control)',
                               "_warmup_overview(viewport, environment, recorder, control, root/'warmup')").encode()
            if guarded:
                from live_inference_guard import adapt_guard
                data = adapt_guard(relative.name, data.decode()).encode()
            if target_readback and relative.name == 'run_group3_pilot.py':
                source = replace(data.decode(), '    from group3_capture import Group3CaptureHook, Group3TimelineClock',
                                 '    from group3_capture import Group3TimelineClock\n    from native_target_readback import NativeTargetReadback, NativeTargetCaptureHook as Group3CaptureHook')
                source = replace(source, "renderer=protocol['renderer'], read_epoch=clock)",
                                 "renderer=protocol['renderer'], read_epoch=clock, target_readback=readback)")
                source = replace(source, '            hook = Group3CaptureHook(', "            readback = NativeTargetReadback(capture.viewport.stage, os.environ['G2_TARGET_BINDING_CONFIG'], root)\n            stack.callback(readback.close)\n            hook = Group3CaptureHook(")
                data = source.encode()
            if separate_arm and relative.name == 'run_group3_pilot.py':
                from native_separate_arm import adapt as adapt_arm
                data = adapt_arm(data.decode()).encode()
            compile(data, str(relative), 'exec')
        path = output / relative
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f'Private pilot source changed: {path}')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
        generated[str(relative)] = digest(path)
    actual = set()
    for path in output.rglob('*'):
        if path.is_symlink():
            raise ValueError('Private pilot source contains a symlink')
        if path.is_file():
            actual.add(str(path.relative_to(output)))
    if actual - {'harness.json'} != set(generated):
        raise ValueError('Private pilot inventory differs from its pinned export')
    receipt = {'schema': 'g2_live_delivery_harness_v1', 'source_commit': commit, 'source_files': originals,
               'files': generated, 'config_sha256': digest(CONFIG), 'exporter_sha256': digest(__file__)}
    if separate_arm:
        receipt['separate_arm_sha256'] = digest(Path(__file__).with_name('native_separate_arm.py'))
    if suite:
        receipt['suite_adapter_sha256'] = digest(Path(__file__).with_name('native_timing_suite.py'))
    if sensor_proxy:
        receipt['sensor_proxy_adapter_sha256'] = digest(Path(__file__).with_name('native_sensor_proxy.py'))
    if operating:
        receipt['operating_adapter_sha256'] = digest(Path(__file__).with_name('native_operating_profile.py'))
    if temporal:
        receipt['temporal_adapter_sha256'] = digest(Path(__file__).with_name('native_temporal_admission.py'))
    if controls:
        receipt['controls_adapter_sha256'] = digest(Path(__file__).with_name('native_independent_controls.py'))
    if exposure:
        receipt['exposure_adapter_sha256'] = digest(Path(__file__).with_name('native_exposure.py'))
    if healthy:
        receipt['healthy_adapter_sha256'] = digest(Path(__file__).with_name('native_healthy.py'))
    if stage_timing:
        receipt['threading_adapter_sha256'] = digest(Path(__file__).with_name('native_threading.py'))
        receipt['stage_timing_adapter_sha256'] = digest(Path(__file__).with_name('native_stage_timing.py'))
        receipt['process_activity_sha256'] = digest(Path(__file__).with_name('native_process_activity.py'))
    if factorial_activity:
        receipt['factorial_activity_sha256'] = digest(Path(__file__).with_name('native_factorial_activity.py'))
        receipt['threading_adapter_sha256'] = digest(Path(__file__).with_name('native_threading.py'))
        receipt['process_activity_sha256'] = digest(Path(__file__).with_name('native_process_activity.py'))
    if stage_timing or factorial_activity:
        receipt['warmup_sha256'] = digest(Path(__file__).with_name('native_viewport_warmup.py'))
    if timing == '1':
        receipt['factorial_stage_timing_sha256'] = digest(Path(__file__).with_name('native_factorial_stage_timing.py'))
        receipt['cycle_timing_sha256'] = digest(Path(__file__).with_name('native_cycle_timing.py'))
    if guarded:
        receipt['guard_adapter_sha256'] = digest(Path(__file__).with_name('live_inference_guard.py'))
        receipt['guard_validator_sha256'] = digest(Path(__file__).with_name('validate_live_delivery.py'))
    if target_readback:
        receipt['target_readback_sha256'] = digest(Path(__file__).with_name('native_target_readback.py'))
        receipt['capture_hook_sha256'] = digest(Path(__file__).with_name('group3_capture.py'))
    install(output / 'harness.json', receipt)
    print(f'Live pilot prepared source={commit} files={len(generated)} output={output}', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', action='store_true', help='Reuse the native scene and model across sourced timing cases')
    parser.add_argument('--sensor-proxy', action='store_true', help='Record source-bound RGB proxy telemetry through native callbacks')
    parser.add_argument('--operating', action='store_true', help='Admit and execute the strict source-bound timing profile')
    parser.add_argument('--temporal', action='store_true', help='Require family enrollment before native capture')
    parser.add_argument('--controls', action='store_true', help='Execute independently enrolled radiation and visual-damage factors')
    parser.add_argument('--exposure', action='store_true', help='Bind registered healthy exposure and seed changes for a bounded native probe')
    parser.add_argument('--healthy', action='store_true', help='Record freshly enrolled healthy background telemetry')
    parser.add_argument('--stage-timing', action='store_true', help='Measure nested native capture and observation stage wall times')
    parser.add_argument('--guarded', action='store_true', default=True, help='Check delivered RGB and native epochs before cache lookup or inference (enabled by default)')
    parser.add_argument('--target-readback', action='store_true', help='Bind each capture to restricted native target-frame evidence')
    args = parser.parse_args()
    prepare(args.output, suite=args.suite, sensor_proxy=args.sensor_proxy, operating=args.operating, temporal=args.temporal, controls=args.controls, guarded=args.guarded, target_readback=args.target_readback, exposure=args.exposure, healthy=args.healthy, stage_timing=args.stage_timing)
