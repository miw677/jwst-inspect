"""Retain Group 3 capture pairs and record native callbacks without exposing truth."""
import argparse
import copy
from decimal import Decimal
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

from camera_events import reference
from handoff import EventJournal, canonical, digest, install, integer, load_json, verify_reference

SOURCE_CONFIG = Path(__file__).resolve().parents[2] / 'configs/g2_group3_interface_source.json'
RGB_FIELDS = {'realtime': 'realtime_rgb', 'pathtraced': 'pathtraced_rgb'}


def audit_source(source_root, config_path=SOURCE_CONFIG):
    """Verify reviewed interface bytes without importing or executing the shared runtime."""
    root, config = Path(source_root).resolve(), load_json(config_path)
    if config['schema'] != 'g2_group3_interface_source_v1':
        raise ValueError('Unsupported Group 3 source contract')
    for name, expected in config['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f'Group 3 interface source changed: {name}')
    return {'schema': 'g2_group3_source_audit_v1', 'source': config, 'config_sha256': digest(config_path),
            'verified_files': len(config['files']), 'runtime_executed': False, 'runtime_qualified': False}


def capture_identity(frame):
    """Validate producer identity while keeping all kinematics in restricted metadata."""
    canonical(frame)
    required = {'schema_version': 'group3-live-capture-v1', 'freeze_check': 'passed',
                'state_source': 'truth', 'coordinate_frame': 'target', 'units': 'm-rad-s',
                'quaternion_order': 'xyzw', 'flight_guides_in_rgb': False,
                'camera_pose_source': 'physx_world_pose_with_fixed_camera_extrinsics'}
    if any(frame.get(key) != value for key, value in required.items()):
        raise ValueError('Group 3 capture lacks the verified paired capture conventions')
    identity = {key: frame[key] for key in ('run_id', 'episode_id', 'seed', 'frame_id', 'control_step')}
    if not isinstance(identity['run_id'], str) or not identity['run_id'].strip():
        raise ValueError('Capture run identity is required')
    for key in ('episode_id', 'seed', 'frame_id', 'control_step'):
        integer(identity[key], key)
    for key in ('sim_time_s', 'dt_s'):
        if type(frame[key]) not in (float, int) or not math.isfinite(frame[key]) or frame[key] < 0:
            raise ValueError('Capture simulation time must be finite and nonnegative')
    if frame['dt_s'] <= 0 or frame['sim_time_s'] != frame['control_step'] * frame['dt_s']:
        raise ValueError('Capture simulation time disagrees with its control step')
    for key in ('camera_prim', 'camera_calibration', 'camera_in_body_transform', 'true_state'):
        if not frame.get(key):
            raise ValueError(f'Capture lacks {key}')
    return identity


def retain_file(source, destination):
    """Copy opaque bytes atomically before the producer recycles its live pair."""
    source, destination = Path(source), Path(destination)
    checksum = digest(source)
    if source.stat().st_size <= 0:
        raise ValueError('Capture image is empty')
    if destination.exists():
        if digest(destination) != checksum:
            raise ValueError('Retained capture bytes changed')
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with source.open('rb') as incoming:
                shutil.copyfileobj(incoming, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if digest(temporary) != checksum or digest(source) != checksum:
            raise ValueError('Producer recycled or changed the capture during retention')
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def retain_pair(frame, *, input_root, output_root, source_audit):
    """Preserve both renderers and restricted provenance with collision-resistant identities."""
    identity = capture_identity(frame)
    if source_audit['config_sha256'] != digest(SOURCE_CONFIG) or source_audit['source'] != load_json(SOURCE_CONFIG):
        raise ValueError('Capture source audit differs from the pinned interface')
    if frame.get('factory_sha256') != source_audit['source']['factory_sha256']:
        raise ValueError('Capture used a different Factory renderer implementation')
    root, output = Path(input_root).resolve(), Path(output_root).resolve()
    key = hashlib.sha256(canonical(identity)).hexdigest()
    directory = output / 'group3_captures' / key
    directory.mkdir(parents=True, exist_ok=True)
    install(directory / 'frame.json', copy.deepcopy(frame))
    install(directory / 'source.json', source_audit)
    images = {}
    for renderer, field in RGB_FIELDS.items():
        path = (root / frame[field]).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Capture image escapes its producer storage root')
        target = directory / f'{renderer}.png'
        retain_file(path, target)
        images[renderer] = reference(target, output)
    receipt = {'schema': 'g2_group3_capture_v1', 'identity': identity, 'images': images,
               'restricted_frame': reference(directory / 'frame.json', output),
               'source': reference(directory / 'source.json', output),
               'arrival_ns': None, 'ready_ns': None, 'timing_measured': False}
    install(directory / 'receipt.json', receipt)
    return reference(directory / 'receipt.json', output)


class Group3TimelineClock:
    """Accumulate actual PhysX post-step durations and retain viewport time separately."""

    def __init__(self, timeline, simulation, *, physics, root, directory, reset_id):
        if not isinstance(reset_id, str) or not reset_id.strip():
            raise ValueError('A unique native episode reset identity is required')
        self.timeline, self.simulation = timeline, simulation
        self.root, self.directory = Path(root).resolve(), Path(directory).resolve()
        self.directory.relative_to(self.root)
        self.initial_step = integer(simulation.get_physics_step_count(), 'native physics step')
        self.timeline_origin = float(timeline.get_current_time())
        self.clock = {'domain': 'simulation', 'epoch': f'Group 3 PhysX post-step origin={self.initial_step}',
                      'reset_id': reset_id}
        identity = {'schema': 'g2_group3_clock_v3', 'clock': self.clock,
                    'initial_physics_step': self.initial_step, 'timeline_origin_s_hex': self.timeline_origin.hex(),
                    'wall_clock': 'process_monotonic_ns; execution latency only, not sensor mission time',
                    'implementation_sha256': digest(__file__)}
        self.journal = EventJournal(self.directory, identity)
        self.pulses = None
        self.subscription = None
        self.error = None
        self.elapsed = Decimal(0)
        self.observed_step = self.initial_step
        self.count, self.last_ns, self.last_step = 0, 0, self.initial_step
        try:
            self.pulses = EventJournal(self.directory / 'physics', identity)
            if any(self.journal.events()) or any(self.pulses.events()):
                raise ValueError('Native clock callbacks cannot resume without the physical episode state')
            order = int(os.environ.get('G2_GROUP3_CLOCK_CALLBACK_ORDER', '0'))
            self.subscription = physics.subscribe_physics_on_step_events(self._tick, False, order)
        except BaseException:
            self.close()
            raise

    def _tick(self, dt_s):
        try:
            seconds = float(dt_s)
            step = integer(self.simulation.get_physics_step_count(), 'native physics step')
            if not math.isfinite(seconds) or seconds <= 0 or step != self.observed_step + 1:
                raise ValueError('Native post-step callback duration or physics counter is invalid')
            self.elapsed += Decimal.from_float(seconds)
            self.pulses.append({'sequence': step - self.initial_step - 1, 'physics_step': step,
                                'dt_s_hex': seconds.hex(), 'elapsed_ns': int(self.elapsed * Decimal(10 ** 9))})
            self.observed_step = step
        except Exception as error:
            self.error = error

    def __call__(self):
        if self.error is not None:
            raise ValueError('Native physics clock callback failed') from self.error
        step = integer(self.simulation.get_physics_step_count(), 'native physics step')
        viewport_seconds = float(self.timeline.get_current_time())
        if step != self.observed_step or not math.isfinite(viewport_seconds):
            raise ValueError('Native physics count has an unobserved step or viewport time is invalid')
        mission_ns = int(self.elapsed * Decimal(10 ** 9))
        if mission_ns < self.last_ns or step < self.last_step:
            raise ValueError('Native physics clock reset without a new identity')
        if (step == self.last_step) != (mission_ns == self.last_ns):
            raise ValueError('Native physics duration and completed step count disagree on advancement')
        pulse = reference(self.directory / 'physics' / f'event_{step - self.initial_step - 1}.json', self.root) if step > self.initial_step else None
        event = {'sequence': self.count, 'clock': self.clock, 'mission_ns': mission_ns,
                 'wall_monotonic_ns': time.monotonic_ns(),
                 'physics_step': step, 'last_physics_pulse': pulse, 'viewport_seconds_hex': viewport_seconds.hex(),
                 'timing_source': 'native_physx_post_step_durations', 'sensor_latency_calibrated': False}
        self.journal.append(event)
        self.count += 1
        self.last_ns, self.last_step = mission_ns, step
        return {'clock': copy.deepcopy(self.clock), 'mission_ns': mission_ns,
                'evidence': reference(self.directory / f'event_{event["sequence"]}.json', self.root)}

    def close(self):
        if self.subscription is not None:
            self.subscription.unsubscribe()
            self.subscription = None
        if self.pulses is not None:
            self.pulses.close()
        self.journal.close()


class Group3CaptureHook:
    """Wrap one native capture owner and reuse our causal camera recorder."""

    def __init__(self, capture, recorder, *, source_root, input_root, renderer, read_epoch):
        if renderer not in RGB_FIELDS:
            raise ValueError('Select one Group 3 renderer for the receiving policy')
        self.source_audit = audit_source(source_root)
        self.capture_owner, self.recorder = capture, recorder
        self.input_root, self.renderer, self.read_epoch = input_root, renderer, read_epoch
        if any(len(events) != 3 for events in recorder.captures.values()):
            raise ValueError('Prior camera callbacks are incomplete; reconcile before native capture')
        self.pending = None

    def _epoch(self):
        sample = copy.deepcopy(self.read_epoch())
        if set(sample) != {'clock', 'mission_ns', 'evidence'} or sample['clock'] != self.recorder.clock:
            raise ValueError('Native epoch callback changed the episode clock')
        integer(sample['mission_ns'], 'mission_ns')
        verify_reference(sample['evidence'], self.recorder.root)
        return sample

    def capture(self, **kwargs):
        """Retain the returned pair before another capture can recycle its images."""
        if self.pending is not None:
            raise ValueError('Prior capture still needs model readiness')
        acquired = self._epoch()
        self.pending = {'outcome': 'unknown'}
        frame = self.capture_owner.capture(**kwargs)
        if any(frame[field] != kwargs[key] for field, key in
               (('episode_id', 'episode'), ('seed', 'seed'), ('control_step', 'step'), ('dt_s', 'dt_s'))):
            raise ValueError('Native capture returned a different requested episode or step')
        retained = retain_pair(frame, input_root=self.input_root, output_root=self.recorder.root,
                               source_audit=self.source_audit)
        arrived = self._epoch()
        if arrived['mission_ns'] < acquired['mission_ns']:
            raise ValueError('Native capture clock regressed')
        receipt = load_json(verify_reference(retained, self.recorder.root))
        identity = {'clock': self.recorder.clock, **receipt['identity'], 'renderer': self.renderer}
        image_id = hashlib.sha256(canonical(identity)).hexdigest()
        asset = receipt['images'][self.renderer]
        for phase, epoch in (('acquisition', acquired), ('arrival', arrived)):
            path = self.recorder.directory / f'group3_{image_id}_{phase}.json'
            install(path, {'schema': 'g2_group3_callback_v1', 'identity': identity, 'phase': phase,
                           'epoch': epoch, 'capture': retained})
            self.recorder.record(phase, image_id, epoch['mission_ns'], reference(path, self.recorder.root),
                                 **({'asset': asset, 'valid': True} if phase == 'acquisition' else {}))
        self.pending = {'image_id': image_id, 'capture': retained, 'frame': copy.deepcopy(frame)}
        return copy.deepcopy(self.pending)

    def ready(self, image_id):
        """Record readiness only after the persistent model has returned."""
        if self.pending is None or image_id != self.pending.get('image_id'):
            raise ValueError('Readiness does not match the pending Group 3 capture')
        epoch = self._epoch()
        path = self.recorder.directory / f'group3_{image_id}_ready.json'
        install(path, {'schema': 'g2_group3_callback_v1', 'image_id': image_id, 'phase': 'ready',
                       'epoch': epoch, 'capture': self.pending['capture']})
        self.recorder.record('ready', image_id, epoch['mission_ns'], reference(path, self.recorder.root))
        result = self.recorder.completed(image_id)
        self.pending = None
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit_source(args.source_root)
    install(args.output, result)
    print(f'Group 3 interface verified_files={result["verified_files"]} runtime_executed={result["runtime_executed"]}', flush=True)
