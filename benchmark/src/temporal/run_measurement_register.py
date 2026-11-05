"""Reconcile G2-16 run-specific measurements with native registries and causal exports."""
import argparse
import copy
from collections import Counter
from fractions import Fraction
from pathlib import Path

from camera_events import reference
from dataset import load_dataset
from handoff import canonical, digest, install, integer, load_json, verify_reference


def observed_timing(samples, *, identity, arrival):
    """Measure acquisition cadence and observed delivery without imputing missing arrivals."""
    events, identities = [], set()
    for sample in samples:
        name = sample[identity]
        if not isinstance(name, str) or not name or name in identities:
            raise ValueError('Observed timing needs unique nonempty sample identities')
        identities.add(name)
        acquired = integer(sample['acquisition_ns'], 'observed acquisition_ns')
        delivered = sample[arrival]
        if delivered is not None and integer(delivered, 'observed arrival_ns') < acquired:
            raise ValueError('Observed delivery precedes acquisition')
        events.append({'sample_id': name, 'acquisition_ns': acquired, 'arrival_ns': delivered,
                       'delivery_latency_ns': None if delivered is None else delivered-acquired})
    events.sort(key=lambda row: (row['acquisition_ns'], row['sample_id']))
    intervals = [right['acquisition_ns']-left['acquisition_ns'] for left, right in zip(events, events[1:])]
    span = events[-1]['acquisition_ns']-events[0]['acquisition_ns'] if events else None
    rate = Fraction(len(intervals)*10**9, span) if intervals and min(intervals) > 0 else None
    latencies = [row['delivery_latency_ns'] for row in events if row['delivery_latency_ns'] is not None]
    return {'clock_domain': 'simulation', 'events': events, 'recorded_samples': len(events),
            'first_acquisition_ns': events[0]['acquisition_ns'] if events else None,
            'last_acquisition_ns': events[-1]['acquisition_ns'] if events else None,
            'acquisition_span_ns': span, 'interval_count': len(intervals),
            'coincident_acquisitions': intervals.count(0),
            'interval_min_ns': min(intervals, default=None), 'interval_max_ns': max(intervals, default=None),
            'achieved_rate_hz': float(rate) if rate is not None else None,
            'rate_ratio': {'numerator': rate.numerator, 'denominator': rate.denominator} if rate is not None else None,
            'rate_definition': 'Consecutive acquisition intervals divided by first-to-last simulation seconds; all recorded acquisitions, not valid-output throughput',
            'rate_unavailable_reason': None if rate is not None else 'insufficient distinct acquisition epochs',
            'observed_arrivals': len(latencies), 'unavailable_arrivals': len(events)-len(latencies),
            'delivery_latency_ns': {'count': len(latencies), 'min': min(latencies, default=None),
                                    'max': max(latencies, default=None), 'sum': sum(latencies),
                                    'mean': float(Fraction(sum(latencies), len(latencies))) if latencies else None},
            'qualification': 'Observed callback timing for this retained simulation window; no physical sensor rate, wall-clock throughput or calibrated latency claim'}


def native_channels(arm, root):
    """Resolve native channel sources into the temporal export's evidence root."""
    result = {'version': 'g2_18_channel_registry_v1', 'channels': {}}
    paths = [arm/'sensor_proxy/result.json']
    if (arm/'controls/result.json').exists():
        paths.append(arm/'controls/result.json')
    for path in paths:
        registry = load_json(path)['channels']
        if registry['version'] != result['version']:
            raise ValueError('Native channel registry version changed')
        for name, original in registry['channels'].items():
            if name in result['channels']:
                raise ValueError(f'Duplicate native channel declaration: {name}')
            channel = copy.deepcopy(original)
            channel['source'] = reference(verify_reference(channel['source'], arm), root)
            result['channels'][name] = channel
    return result


def build(root, audit_path):
    """Bind registered permissions separately from actual recorded model consumption."""
    root, audit_path = Path(root).resolve(), Path(audit_path).resolve()
    native = root/'native'
    audit = load_json(audit_path)
    if audit.get('passed') is not True or audit.get('request_boundary') != 'g2_rgb_request_boundary_v1':
        raise ValueError('Run register requires the complete strict RGB-boundary audit')
    sources = {}

    def retain(path, *, parse=True):
        path = Path(path).resolve()
        sources[str(path)] = digest(path)
        return load_json(path) if parse else None

    for name, checksum in audit['input_files'].items():
        verify_reference({'path': name, 'sha256': checksum}, native)
    retain(audit_path)
    result = retain(native/'result.json')
    exported = retain(root/'temporal/receipt.json')
    if exported['schema'] != 'g2_native_temporal_export_v1' or verify_reference(exported['native'], root) != native/'result.json':
        raise ValueError('Temporal export belongs to another native result')
    roles = set(exported['episodes'])
    if not roles or roles != set(result['arms']) or roles != set(audit['roles']):
        raise ValueError('Native, export and audited role censuses disagree')
    if audit['input_files'].get('result.json') != digest(native/'result.json'):
        raise ValueError('Native result is absent from the audit binding')
    records = {}
    for role in sorted(roles):
        arm = (native/role).resolve()
        if not arm.is_relative_to(native):
            raise ValueError('Native role escapes the input root')
        episode_path = verify_reference(exported['episodes'][role], root)
        directory = root/'temporal'/role
        if episode_path != directory/'episode.json':
            raise ValueError('Temporal episode role binding changed')
        episode = retain(episode_path)
        channels = retain(directory/'channels.json')
        expected = native_channels(arm, root)
        if canonical(channels) != canonical(expected):
            raise ValueError('Exported channel definitions or permissions differ from native declarations')
        for suffix in ('sensor_proxy/result.json', 'controls/result.json'):
            path = arm/suffix
            if path.exists():
                if audit['input_files'].get(str(path.relative_to(native))) != digest(path):
                    raise ValueError('Native channel producer is absent from the boundary audit')
                retain(path)
        sensor = retain(directory/'sensor.json')
        policy = retain(directory/'camera_policy.json')
        retain(root/'temporal/registry.json')
        dataset = load_dataset([episode_path], directory/'sensor.json', directory/'channels.json', None, root,
                               registry_path=root/'temporal/registry.json',
                               camera_timing_policies={episode['lineage']['episode_id']: policy})
        if len(dataset) != audit['roles'][role]['decisions']:
            raise ValueError('Exported decision count differs from the complete native audit')
        target_enabled = episode['telemetry']['target_enabled']
        if target_enabled is not False:
            raise ValueError('This native exporter declares target telemetry disabled')
        for channel in channels['channels'].values():
            retain(verify_reference(channel['source'], root), parse=False)
        outcomes_path = arm/'delivery/outcomes.json'
        if audit['input_files'].get(str(outcomes_path.relative_to(native))) != digest(outcomes_path):
            raise ValueError('Camera delivery outcomes are absent from the boundary audit')
        outcomes = retain(outcomes_path)
        camera_timing = observed_timing(outcomes['packets'], identity='image_id', arrival='delivery_ns')
        if camera_timing['recorded_samples'] != audit['roles'][role]['captures']:
            raise ValueError('Camera timing omitted audited acquisitions')
        camera_timing['delivery_status'] = dict(sorted(Counter(row['status'] for row in outcomes['packets']).items()))
        camera = {'source_kind': 'rendered_observation_proxy', 'source': reference(directory/'sensor.json', root),
                  'units': 'encoded RGB pixels', 'frame': sensor['camera_bindings'][0]['camera_frame'],
                  'timing_policy': policy, 'model_input_permitted': True,
                  'acquisition': 'packet temporal.channels.camera_rgb.acquisition_time in the episode simulation clock',
                  'arrival': 'packet temporal.channels.camera_rgb.arrival_time; unavailable values remain null',
                  'sample_rate': {'declared_period_ns': None, 'achieved_rate_hz': camera_timing['achieved_rate_hz'],
                                  'qualification': camera_timing['qualification']},
                  'observed_timing': camera_timing, 'timing_source': reference(outcomes_path, root),
                  'physical_range': None, 'calibrated_error_budget': None,
                  'recorded_rgb_model_calls': audit['roles'][role]['inferences'],
                  'model_consumption': 'verified_recorded_RGB_requests', 'sensor_calibrated': False}
        telemetry = {}
        for name, channel in sorted(channels['channels'].items()):
            samples = [row for row in episode['telemetry']['samples'] if row['channel'] == name]
            timing = observed_timing(samples, identity='sample_id', arrival='arrival_ns')
            permitted = channel['model_input'] and (channel['scope'] != 'target' or target_enabled)
            telemetry[name] = {'declaration': copy.deepcopy(channel), 'model_input_permitted': permitted,
                               'model_consumption': 'absent_from_audited_RGB_requests; other consumers not verified',
                               'recorded_samples': len(samples),
                               'delivered_samples': sum(row['arrival_ns'] is not None for row in samples),
                               'valid_samples': sum(row['valid'] for row in samples),
                               'acquisition': 'recorded acquisition_ns in the episode simulation clock',
                               'arrival': 'recorded arrival_ns or null; no arrival is inferred from a configured delay',
                               'sample_rate': {'declared_period_ns': channel['sample_period_ns'], 'achieved_rate_hz': timing['achieved_rate_hz'],
                                               'qualification': timing['qualification']},
                               'observed_timing': timing, 'timing_source': reference(episode_path, root),
                               'physical_range': None, 'calibrated_error_budget': None, 'sensor_calibrated': False}
        scopes = {'camera': {'availability': 'recorded', 'channels': ['camera_rgb']}}
        for scope in ('inspector', 'environment', 'target'):
            names = [name for name, channel in channels['channels'].items() if channel['scope'] == scope]
            scopes[scope] = {'availability': 'disabled' if scope == 'target' and not target_enabled else 'declared' if names else 'unavailable',
                             'channels': sorted(names)}
        records[role] = {'episode': reference(episode_path, root), 'clock': episode['packets'][0]['temporal']['clock'],
                         'camera': camera, 'telemetry': telemetry, 'channel_scopes': scopes, 'target_enabled': target_enabled,
                         'timing_budget': episode['provenance']['timing_budget'], 'limitations': episode['provenance']['limitations']}
    return {'schema': 'g2_run_measurement_register_v1', 'task': 'G2-16', 'roles': records,
            'sources': sources, 'native_audit': {'path': str(audit_path), 'sha256': digest(audit_path)},
            'implementation_sha256': digest(__file__), 'sensor_calibrated': False, 'operational_ready': False,
            'qualification': 'Run-specific source/permission inventory; synthetic effects and declared cadence do not establish instrument calibration or model consumption'}


def validate(document, root, audit_path):
    expected = build(root, audit_path)
    if canonical(document) != canonical(expected):
        raise ValueError('Run measurement register differs from its native and exported source bindings')
    return {'roles': len(expected['roles']), 'telemetry_declarations': sum(len(row['telemetry']) for row in expected['roles'].values()),
            'recorded_samples': sum(item['recorded_samples'] for row in expected['roles'].values() for item in row['telemetry'].values()),
            'model_calls': sum(row['camera']['recorded_rgb_model_calls'] for row in expected['roles'].values()),
            'sensor_calibrated': False, 'operational_ready': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--native-audit', type=Path, required=True)
    parser.add_argument('--check', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    document = load_json(args.check) if args.check else build(args.run_root, args.native_audit)
    report = validate(document, args.run_root, args.native_audit)
    if args.output:
        if args.output.resolve().is_relative_to(args.run_root.resolve()):
            raise ValueError('Write the register outside retained source evidence')
        install(args.output, document)
    print(f'Run measurement register roles={report["roles"]} telemetry_declarations={report["telemetry_declarations"]} samples={report["recorded_samples"]} model_calls={report["model_calls"]} operational_ready={report["operational_ready"]}', flush=True)
