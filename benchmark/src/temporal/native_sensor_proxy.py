"""Bind camera-derived proxy measurements to real native acquisition and delivery callbacks."""
import argparse
import os
from pathlib import Path
import struct

from camera_events import read_camera_receipt, reference
from dataset import select_telemetry, validator
from handoff import EventJournal, digest, install, load_json, verify_reference
from live_sensor_delivery import LiveDeliveryCallbacks
from mission_events import MissionRecorder
from native_timing_suite import sourced
from sensor_configuration import read_settings
from sensor_effects import apply_effects, effect_settings
from telemetry_events import TelemetryRecorder, read_telemetry_receipt

UNITS = 'normalized_encoded_rgb'


def png_header(path):
    """Read the encoding declaration without interpreting image pixels on the host."""
    with Path(path).open('rb') as stream:
        header = stream.read(33)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError('Proxy source is not a PNG with an IHDR')
    width, height, bits, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', header[16:29])
    if bits != 8 or color not in (2, 6) or compression or filtering or interlace:
        raise ValueError('Proxy requires the declared noninterlaced RGB or RGBA byte encoding')
    return {'width': width, 'height': height, 'bits': bits, 'color_type': color}


def prepare(source_arm, output):
    """Derive explicit diagnostic controls from retained camera encoding and native epochs."""
    source_arm, output = Path(source_arm).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    clock = load_json(source_arm/'source_camera/identity.json')['clock']
    receipts = [read_camera_receipt(reference(p, source_arm), root=source_arm, clock=clock) for p in (source_arm/'source_camera').glob('capture_*.json')]
    receipts.sort(key=lambda row: row['acquisition_ns'])
    if len(receipts) < 2:
        raise ValueError('Proxy profile needs a real native acquisition interval')
    image_path = verify_reference(receipts[0]['asset'], source_arm)
    encoding = png_header(image_path)
    epochs = [row['acquisition_ns'] for row in receipts]
    quantum = 1 / (2**encoding['bits']-1)
    duration_s = (epochs[-1]-epochs[0])/1e9
    if duration_s <= 0:
        raise ValueError('Proxy drift requires a positive native source interval')
    live_identity = load_json(source_arm/'delivery/decisions/identity.json')
    live_spec = Path(live_identity['specification'])
    if digest(live_spec) != live_identity['specification_sha256']:
        raise ValueError('Original delivery specification changed')
    specification = load_json(live_spec)
    timing_path = Path(specification['settings']['path'])
    if digest(timing_path) != specification['settings']['sha256']:
        raise ValueError('Original delivery settings changed')
    timing = {key: row['value'] for key, row in read_settings(timing_path).items()}
    width = len('RGB')
    control = {**timing, 'latency_ns': 0, 'latency_jitter_ns': 0, 'dropout_probability': 0.0,
               **{key: [0.0]*width for key in ('bias', 'drift_per_s', 'noise_std', 'quantization_step')}}
    affected = {**timing, 'bias': [quantum]*width, 'drift_per_s': [quantum/duration_s]*width,
                'noise_std': [0.0]*width, 'quantization_step': [0.0]*width}
    assumptions = {'schema': 'g2_rgb_proxy_assumptions_v1', 'source_image': {'path': str(image_path), 'sha256': digest(image_path)},
                   'source_delivery': {'path': str(live_spec), 'sha256': digest(live_spec)}, 'encoding': encoding,
                   'source_epochs': epochs, 'source_cameras': {str(p): digest(p) for p in (source_arm/'source_camera').glob('capture_*.json')},
                   'quantum': quantum, 'duration_s': duration_s, 'channels': {'rgb_mean_control': control, 'rgb_mean_affected': affected},
                   'max_age_ns': specification['max_age_ns']['value'],
                   'alignment_budget_ns': specification['max_age_ns']['value'],
                   'qualification': 'Explicit diagnostic RGB-mean proxy: one encoded digital-number bias and one digital-number drift over the source interval; not detector calibration',
                   'alignment_qualification': 'Diagnostic selection cap equal to the prior freshness policy; no physical alignment budget is frozen'}
    path = output/'assumptions.json'
    install(path, assumptions)
    units = {key: 'ns' for key in ('sample_period_ns', 'sample_phase_ns', 'latency_ns', 'latency_jitter_ns')}
    units.update(dropout_probability='probability', bias=UNITS, drift_per_s=UNITS+'/s', noise_std=UNITS, quantization_step=UNITS)
    channels = {}
    for name, values in assumptions['channels'].items():
        settings = {key: sourced(path, f'/channels/{name}/{key}', value, units[key], assumptions['qualification']) for key, value in values.items()}
        target = output/f'{name}.json'
        install(target, {'schema': 'g2_resolved_settings_v1', 'settings': settings})
        channels[name] = reference(target, output)
    plan = {'schema': 'g2_native_rgb_proxy_v1', 'assumptions': reference(path, output), 'channels': channels,
            'units': UNITS, 'width': width, 'sensor_calibrated': False, 'alignment_budget_frozen': False}
    install(output/'profile.json', plan)
    print(f'Native RGB proxy prepared source={image_path} channels={list(channels)} qualification={assumptions["qualification"]}', flush=True)
    return plan


def read_profile(path):
    path = Path(path).resolve()
    profile = load_json(path)
    if profile['schema'] != 'g2_native_rgb_proxy_v1' or profile['units'] != UNITS or profile['width'] != len('RGB') or profile['sensor_calibrated'] is not False or profile['alignment_budget_frozen'] is not False:
        raise ValueError('Native proxy cannot claim detector or alignment calibration')
    assumptions = load_json(verify_reference(profile['assumptions'], path.parent))
    if set(profile['channels']) != set(assumptions['channels']):
        raise ValueError('Native proxy omitted a declared channel')
    for row in (assumptions['source_image'], assumptions['source_delivery']):
        if digest(row['path']) != row['sha256']:
            raise ValueError('Native proxy source changed')
    for name, checksum in assumptions['source_cameras'].items():
        if digest(name) != checksum:
            raise ValueError('Native proxy acquisition source changed')
    settings = {}
    for name, ref in profile['channels'].items():
        target = verify_reference(ref, path.parent)
        parameters, _ = effect_settings(target, width=profile['width'], units=profile['units'])
        if parameters != assumptions['channels'][name]:
            raise ValueError('Native proxy differs from its declared effect settings')
        settings[name] = target
    return profile, assumptions, settings


def rgb_mean(path, encoding):
    """Reduce every encoded RGB pixel on CUDA without reading truth or segmentation."""
    import torch
    from PIL import Image
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('RGB proxy requires one scheduled CUDA device')
    if png_header(path) != encoding:
        raise ValueError('Native proxy image encoding changed')
    with Image.open(path) as image:
        if image.mode not in ('RGB', 'RGBA'):
            raise ValueError('Proxy input is not encoded RGB')
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(image.height, image.width, len(image.getbands())).to('cuda')
    rgb = pixels[..., :len('RGB')]
    return rgb.sum(dim=(0, 1), dtype=torch.int64).to(torch.float64).unsqueeze(0)/(rgb.shape[0]*rgb.shape[1]*(2**encoding['bits']-1))


class NativeSensorProxy:
    """Record explicit proxy samples without granting simulator truth to observations."""

    def __init__(self, root, clock, profile_path):
        self.root, self.directory = Path(root), Path(root)/'sensor_proxy'
        self.directory.mkdir()
        self.profile, self.assumptions, self.settings = read_profile(profile_path)
        install(self.directory/'profile.json', {'profile': self.profile, 'assumptions': self.assumptions, 'profile_path': str(profile_path), 'profile_sha256': digest(profile_path)})
        source = reference(self.directory/'profile.json', self.root)
        self.channels = {'version': 'g2_18_channel_registry_v1', 'channels': {name: {
            'scope': 'inspector', 'source_kind': 'synthetic_proxy', 'source': source, 'units': UNITS,
            'frame': 'encoded_RGB_channel_order; no spatial-vector claim', 'width': self.profile['width'],
            'sample_period_ns': values['sample_period_ns'], 'max_age_ns': self.assumptions['max_age_ns'],
            'alignment_budget_ns': self.assumptions['alignment_budget_ns'], 'model_input': True,
            'imperfections': {key: {'status': 'modeled', 'evidence': self.assumptions['qualification']} for key in ('latency', 'dropped_packets', 'bias', 'drift')}}
            for name, values in self.assumptions['channels'].items()}}
        validator('channel_registry').validate(self.channels)
        self.clock = clock
        self.identity = {'profile_sha256': digest(profile_path), 'implementation_sha256': digest(__file__), 'effects_sha256': digest(Path(__file__).with_name('sensor_effects.py'))}
        self.recorder = TelemetryRecorder(self.directory/'telemetry', root=self.root, clock=clock, identity=self.identity, channels=self.channels, target_enabled=False)
        self.mission = MissionRecorder(self.directory/'mission', root=self.root, clock=clock, identity=self.identity, channels=self.channels, target_enabled=False)
        self.decisions = EventJournal(self.directory/'decisions', self.identity)
        self.pending, self.outcomes, self.previous, self.index = [], [], None, {}

    def acquire(self, camera_ref):
        import torch
        source = read_camera_receipt(camera_ref, root=self.root, clock=self.clock)
        baseline = rgb_mean(verify_reference(source['asset'], self.root), self.assumptions['encoding'])
        epochs = torch.tensor([source['acquisition_ns']], device='cuda', dtype=torch.int64)
        for name, settings in self.settings.items():
            effects = apply_effects(epochs, baseline, settings_path=settings, units=UNITS, channel_id=name,
                                    reset_id=self.clock['reset_id'], previous_acquisition_ns=self.previous)
            values = effects['values'][0].tolist() if effects['valid'].item() else None
            sample_id = source['image_id']
            row = {'schema': 'g2_rgb_proxy_acquisition_v1', 'channel': name, 'sample_id': sample_id,
                   'camera': camera_ref, 'image': source['asset'], 'baseline': baseline[0].tolist(), 'values': values,
                   'acquisition_ns': source['acquisition_ns'], 'selected': effects['selected'].item(),
                   'dropped': effects['dropped'].item(), 'scheduled_arrival_ns': effects['scheduled_arrival_ns'].item(),
                   'effects': effects['provenance'], 'sensor_calibrated': False}
            path = self.directory/f'{sample_id}_{name}.json'
            install(path, row)
            row['evidence'] = reference(path, self.root)
            row['status'], row['arrival_ns'] = 'pending' if row['selected'] else 'unsampled', None
            self.outcomes.append(row)
            if row['selected']:
                self.recorder.record('acquisition', name, sample_id, row['acquisition_ns'], row['evidence'], values=values, valid=not row['dropped'])
                self.pending.append(row)
        self.previous = source['acquisition_ns']

    def advance(self, epoch):
        if epoch['clock'] != self.clock:
            raise ValueError('Proxy native clock changed')
        verify_reference(epoch['evidence'], self.root)
        for row in self.pending[:]:
            if row['dropped'] or row['scheduled_arrival_ns'] <= epoch['mission_ns']:
                phase = 'drop' if row['dropped'] else 'arrival'
                self.recorder.record(phase, row['channel'], row['sample_id'], epoch['mission_ns'], epoch['evidence'])
                self.mission.telemetry(self.recorder, row['channel'], row['sample_id'])
                row['status'], row['arrival_ns'] = ('dropped', None) if row['dropped'] else ('delivered', epoch['mission_ns'])
                row['terminal_epoch'] = epoch
                receipt = read_telemetry_receipt(self.recorder.completed(row['channel'], row['sample_id']), root=self.root, clock=self.clock, channels=self.channels, target_enabled=False)
                if phase == 'arrival':
                    arrivals, samples = self.index.setdefault(row['channel'], ([], []))
                    sample = receipt['sample']
                    latest = max((samples[-1], sample), key=lambda item: item['acquisition_ns']) if samples else sample
                    arrivals.append(sample['arrival_ns'])
                    samples.append(latest)
                self.pending.remove(row)

    def decide(self, epoch, step):
        self.advance(epoch)
        selected, observation = {}, {}
        for name, channel in self.channels['channels'].items():
            selected[name] = select_telemetry(self.index, name, channel, False, epoch['mission_ns'])
            row = selected[name]
            observation[name] = {'valid': row['valid'], 'values': row['sample']['values'] if row['valid'] else None,
                                 'acquisition_ns': row['sample']['acquisition_ns'] if row['sample'] else None,
                                 'arrival_ns': row['sample']['arrival_ns'] if row['sample'] else None, 'units': channel['units']}
        self.mission.record('decision', epoch['mission_ns'], {'decision_ns': epoch['mission_ns']}, epoch['evidence'])
        self.decisions.append({'sequence': step, 'step': step, 'epoch': epoch, 'selection': selected, 'observation': observation})
        print(f'Native proxy decision step={step} availability={ {name: row["status"] for name, row in selected.items()} }', flush=True)

    def close(self):
        try:
            receipt = self.mission.finish()
            install(self.directory/'result.json', {'schema': 'g2_native_rgb_proxy_result_v1', 'outcomes': self.outcomes, 'mission': receipt,
                    'channels': self.channels, 'pending': len(self.pending), 'native_callbacks_executed': True,
                    'sensor_calibrated': False, 'alignment_budget_frozen': False, 'controller_consumes_proxy': False})
        finally:
            self.recorder.close()
            self.mission.close()
            self.decisions.close()


class SensorProxyCallbacks(LiveDeliveryCallbacks):
    """Attach measured RGB proxy events to the existing native camera/controller lifecycle."""

    def __init__(self, hook, session, controller):
        super().__init__(hook, session, controller)
        self.proxy = NativeSensorProxy(self.root, controller.clock, Path(os.environ['G2_SENSOR_PROXY_PROFILE']).resolve())

    def _prepare(self, captured):
        super()._prepare(captured)
        self.proxy.acquire(self.hook.recorder.completed(captured['image_id']))

    def _decide(self, *, episode, step):
        super()._decide(episode=episode, step=step)
        self.proxy.decide(self._epoch(), step)

    def after_step(self, step, action, telemetry):
        result = super().after_step(step, action, telemetry)
        self.proxy.advance(self._epoch())
        return result

    def close(self):
        try:
            self.proxy.close()
        finally:
            super().close()


def adapt_proxy(name, source):
    """Attach only verified callback integration points in the private pilot export."""
    from prepare_live_delivery import replace
    if name == 'run_group3_pilot.py':
        source = replace(source, 'from live_sensor_delivery import LiveDeliveryCallbacks as Group3PilotCallbacks', 'from native_sensor_proxy import SensorProxyCallbacks as Group3PilotCallbacks')
        source = replace(source, '    uuid, budget = allocation()', "    from native_sensor_proxy import read_profile\n    read_profile(os.environ['G2_SENSOR_PROXY_PROFILE'])\n    uuid, budget = allocation()")
        source = replace(source, '        stack.callback(application.close)', '        from native_timing_suite import native_shutdown\n        stack.push(native_shutdown(application, args.output))')
    return source


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-arm', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source_arm, args.output)
