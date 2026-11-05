"""Record healthy background observations at native callback epochs."""
import csv
from pathlib import Path

from camera_events import reference
from handoff import EventJournal, digest, install, load_json, verify_reference
from healthy_realization import inputs
from independent_controls import checked
from native_independent_controls import CHANNEL, ControlCallbacks
from native_operating_profile import OperatingCallbacks
from sensor_operating_profile import absolute_reference
from telemetry_events import TelemetryRecorder, read_telemetry_receipt


class HealthyCallbacks(ControlCallbacks):
    """Reuse causal acquisition and selection without authoring a damage override."""

    def _initialize_controls(self, controller):
        operating = load_json(self.root.parent/'operating-admission.json')
        enrollment = load_json(checked(operating['temporal_enrollment']))
        self.control_plan, realized, receipt_path = inputs(enrollment)
        self.control = {**enrollment['healthy_telemetry'], 'case': 'healthy', 'family_id': enrollment['family_id']}
        self.control_root = self.root/'healthy'
        self.control_root.mkdir()
        self.previous_bucket, self.control_count = 0, 0
        self.sample_index, self.sample_receipts = {}, []
        with checked(realized['counts']).open() as stream:
            self.counts = list(csv.DictReader(stream))
        self.column = 'background_count'
        install(self.control_root/'applied.json', {'healthy_telemetry': enrollment['healthy_telemetry'],
                'realization': absolute_reference(receipt_path), 'epoch': self._epoch(),
                'damage_override_authored': False, 'excess_radiation_enabled': False})
        period = self.control_plan['sample_period_ns']
        budget = self.profile['roles'][self.role]['budget']['alignment_budget_ns']
        self.control_channels = {'version': 'g2_18_channel_registry_v1', 'channels': {CHANNEL: {
            'scope': 'environment', 'source_kind': 'synthetic_proxy', 'source': reference(self.control_root/'applied.json', self.root),
            'units': 'counts/s', 'frame': 'scalar; no directional radiation claim', 'width': 1,
            'sample_period_ns': period, 'max_age_ns': budget, 'alignment_budget_ns': budget, 'model_input': True,
            'imperfections': {key: {'status': 'not_modeled', 'evidence': 'Healthy count proxy has immediate callback delivery; no calibrated detector model'}
                              for key in ('latency', 'dropped_packets', 'bias', 'drift')}}}}
        self.control_recorder = TelemetryRecorder(self.control_root/'telemetry', root=self.root, clock=controller.clock,
            identity=self.control, channels=self.control_channels, target_enabled=False)
        self.control_decisions = EventJournal(self.control_root/'decisions', {'healthy_telemetry': self.control, 'clock': controller.clock})

    def close(self):
        try:
            self.control_recorder.close()
            self.control_decisions.close()
            install(self.control_root/'result.json', {'healthy_telemetry': self.control, 'channels': self.control_channels,
                'samples': self.sample_receipts, 'decisions': self.control_count, 'damage_override_authored': False,
                'scientific_acceptance': False, 'observable_ns': None})
        finally:
            OperatingCallbacks.close(self)


def append_episode(arm, base, episode, channels):
    """Preserve source-bound healthy samples and empty intervention labels in export."""
    from group3_frame_timing import journal
    arm = Path(arm)
    result = load_json(arm/'healthy/result.json')
    applied = load_json(arm/'healthy/applied.json')
    enrollment = load_json(checked(load_json(arm.parent/'operating-admission.json')['temporal_enrollment']))
    _, _, receipt_path = inputs(enrollment)
    expected = {**enrollment['healthy_telemetry'], 'case': 'healthy', 'family_id': enrollment['family_id']}
    if (result['healthy_telemetry'] != expected or applied['healthy_telemetry'] != enrollment['healthy_telemetry']
            or applied['realization'] != absolute_reference(receipt_path) or result['damage_override_authored']
            or applied['damage_override_authored'] or applied['excess_radiation_enabled']
            or result['decisions'] != len(episode['packets'])):
        raise ValueError('Native healthy completion differs from its prospective realization or decision census')
    channel = dict(result['channels']['channels'][CHANNEL])
    channel['source'] = reference(verify_reference(channel['source'], arm), base)
    if CHANNEL in channels['channels']:
        raise ValueError('Healthy radiation channel already exists')
    channels['channels'][CHANNEL] = channel
    clock = load_json(arm/'healthy/decisions/identity.json')['clock']
    episode['telemetry']['samples'].extend(read_telemetry_receipt(ref, root=arm, clock=clock,
        channels=result['channels'], target_enabled=False)['sample'] for ref in result['samples'])
    episode['labels'] = {'event_status': 'available', 'events': []}
    episode['provenance']['limitations'].append(enrollment['healthy_telemetry']['qualification'])
    return journal(arm/'healthy/decisions')


def audit(native, output):
    """Compare actual native acquisitions against the entire fresh CUDA realization."""
    import torch
    native, output = Path(native), Path(output)
    enrollment = load_json(checked(load_json(native/'operating-admission.json')['temporal_enrollment']))
    plan, realized, receipt_path = inputs(enrollment)
    with checked(realized['counts']).open() as stream:
        rows = list(csv.DictReader(stream))
    values = torch.tensor([[float(row[key]) for key in ('integration_end_ns', 'background_count', 'background_mean')] for row in rows], device='cuda', dtype=torch.float64)
    period = plan['sample_period_ns']
    ends = torch.arange(period, plan['horizon_ns']+1, period, device='cuda', dtype=torch.float64)
    if (len(rows) != realized['samples'] or not torch.equal(values[:, 0], ends)
            or not bool((values[:, 1] >= 0).all()) or not torch.equal(values[:, 1], values[:, 1].floor())
            or not bool((values[:, 2] == plan['background_cps']['value']*period/1e9).all())):
        raise ValueError('Healthy realization changed its complete count lattice or background model')
    roles = {}
    for role in load_json(native/'result.json')['arms']:
        paths = sorted((native/role/'healthy').glob('acquisition_*.json'))
        acquisitions = [load_json(path) for path in paths]
        if not acquisitions:
            raise ValueError('Native healthy run has no background acquisitions')
        indices = torch.tensor([row['integration_end_ns']//period-1 for row in acquisitions], device='cuda')
        actual = torch.tensor([[row['integration_end_ns'], row['count']] for row in acquisitions], device='cuda', dtype=torch.float64)
        if not torch.equal(actual, values[indices, :2]):
            raise ValueError('Native healthy counts differ from their fresh realization')
        for row in acquisitions:
            if row['integration_end_ns'] > row['epoch']['mission_ns'] or row['integration_start_ns'] != row['integration_end_ns']-period or row['values'] != [row['count']/(period/1e9)]:
                raise ValueError('Healthy acquisition changed integration causality or units')
        result = load_json(native/role/'healthy/result.json')
        roles[role] = {'acquisitions': len(paths), 'decisions': result['decisions'],
                       'acquisition_files': {str(path.relative_to(native)): digest(path) for path in paths}}
    report = {'schema': 'g2_native_healthy_audit_v1', 'passed': True, 'family_id': plan['family_id'],
              'seed': plan['seed'], 'roles': roles, 'realization': absolute_reference(receipt_path),
              'exact_count_agreement': True, 'horizon_samples': len(rows), 'scientific_acceptance': False}
    output.mkdir(parents=True, exist_ok=True)
    install(output/'receipt.json', report)
    print(f'Healthy native audit family={plan["family_id"]} roles={len(roles)} horizon_samples={len(rows)} exact_counts={True} output={output}', flush=True)
    return report
