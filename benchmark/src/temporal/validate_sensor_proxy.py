"""Audit actual native RGB proxy residuals, phase receipts and causal observations."""
from collections import Counter
import csv
import math
import os
from pathlib import Path
import tempfile

from camera_events import read_camera_receipt, reference
from dataset import select_telemetry
from group3_frame_timing import audit_clock, journal
from handoff import digest, install, load_json, verify_reference
from native_sensor_proxy import read_profile, rgb_mean, UNITS
from sensor_effects import apply_effects, cadence_mask
from telemetry_events import read_telemetry_receipt
from validate_live_delivery import epoch, run as audit_live


def check_observation(actual, selected, units, decision):
    """Admit only causal permitted fields and mask every unavailable measurement."""
    sample = selected['sample']
    expected = {'valid': selected['valid'], 'values': sample['values'] if selected['valid'] else None,
                'acquisition_ns': sample['acquisition_ns'] if sample else None,
                'arrival_ns': sample['arrival_ns'] if sample else None, 'units': units}
    if actual != expected:
        raise ValueError('Proxy observation changed permitted values, fields or missingness')
    if sample is not None and not sample['acquisition_ns'] <= sample['arrival_ns'] <= decision:
        raise ValueError('Proxy observation consumed a future or inverted timestamp')


def run(root, output):
    """Recompute full-frame reductions and batch effects from the retained native acquisitions."""
    import torch
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    live = audit_live(root, output/'live')
    completed = load_json(root/'result.json')
    reports, rows = {}, []
    ulps = float(os.environ.get('G2_SENSOR_PROXY_ROUNDOFF_ULPS', '16'))
    if not math.isfinite(ulps) or not 0 < ulps:
        raise ValueError('Proxy arithmetic tolerance multiplier must be positive')
    tolerance = torch.finfo(torch.float64).eps*ulps
    for role in completed['arms']:
        arm, directory = root/role, root/role/'sensor_proxy'
        result = load_json(directory/'result.json')
        if not result['native_callbacks_executed'] or result['sensor_calibrated'] or result['alignment_budget_frozen'] or result['controller_consumes_proxy']:
            raise ValueError('Proxy completion changed its execution or qualification claim')
        original = load_json(directory/'profile.json')
        profile, assumptions, settings = read_profile(original['profile_path'])
        if digest(original['profile_path']) != original['profile_sha256'] or original['profile'] != profile or original['assumptions'] != assumptions:
            raise ValueError('Native proxy profile changed after execution')
        identity = load_json(directory/'decisions/identity.json')
        for name, key in (('native_sensor_proxy.py', 'implementation_sha256'), ('sensor_effects.py', 'effects_sha256')):
            if identity[key] != digest(Path(__file__).with_name(name)):
                raise ValueError('Native proxy implementation differs from its execution')
        clock, _, _ = audit_clock(arm)
        registry = result['channels']
        native_decisions = journal(arm/'delivery/decisions')
        decisions = journal(directory/'decisions')
        expected_steps = completed['probe_steps'] if completed['probe_steps'] is not None else load_json(arm/'native/status.json')['saved_rows']
        if len(decisions) != expected_steps or len(decisions) != len(native_decisions):
            raise ValueError('Native proxy decisions omitted a controller step')
        cameras = [read_camera_receipt(reference(p, arm), root=arm, clock=clock) for p in (arm/'source_camera').glob('capture_*.json')]
        cameras.sort(key=lambda row: row['acquisition_ns'])
        baselines = torch.cat([rgb_mean(verify_reference(row['asset'], arm), assumptions['encoding']) for row in cameras])
        stamps = torch.tensor([row['acquisition_ns'] for row in cameras], device='cuda', dtype=torch.int64)
        outcomes = result['outcomes']
        telemetry = journal(directory/'telemetry')
        acquisitions = {(row['channel'], row['sample_id']): row for row in telemetry if row['phase']=='acquisition'}
        expected = {(name, row['image_id']) for name in settings for row in cameras}
        if len(outcomes) != len(expected) or {(row['channel'], row['sample_id']) for row in outcomes} != expected:
            raise ValueError('Native proxy acquisition census differs from the original images')
        expected_events = Counter()
        for row in outcomes:
            if row['selected']:
                expected_events[('acquisition', row['channel'], row['sample_id'])] += 1
            if row['status'] in ('delivered', 'dropped'):
                expected_events[('arrival' if row['status']=='delivered' else 'drop', row['channel'], row['sample_id'])] += 1
        if Counter((row['phase'], row['channel'], row['sample_id']) for row in telemetry) != expected_events:
            raise ValueError('Native proxy phase journal omitted or added samples')
        reconstructed, channel_reports = {}, {}
        for name, settings_path in settings.items():
            originals = sorted((row for row in outcomes if row['channel']==name), key=lambda row: row['acquisition_ns'])
            effects = apply_effects(stamps, baselines, settings_path=settings_path, units=UNITS, channel_id=name, reset_id=clock['reset_id'])
            actual_values, expected_values, indices = [], [], []
            packets, channel_rows = [], []
            for index, (row, camera) in enumerate(zip(originals, cameras, strict=True)):
                evidence = load_json(verify_reference(row['evidence'], arm))
                if any(evidence[key] != row[key] for key in evidence):
                    raise ValueError('Proxy outcome changed its acquisition evidence')
                if row['image'] != camera['asset'] or row['acquisition_ns'] != camera['acquisition_ns']:
                    raise ValueError('Proxy source differs from its native capture')
                if read_camera_receipt(row['camera'], root=arm, clock=clock) != camera:
                    raise ValueError('Proxy acquisition used a different source receipt')
                if row['baseline'] != baselines[index].tolist():
                    raise ValueError('Proxy baseline differs from the complete RGB reduction')
                if any(row[key] != effects[key][index].item() for key in ('selected', 'dropped', 'scheduled_arrival_ns')):
                    raise ValueError('Streaming proxy schedule differs from complete-batch effects')
                valid = effects['valid'][index].item()
                if valid:
                    actual_values.append(row['values'])
                    expected_values.append(effects['values'][index])
                    indices.append(index)
                elif row['values'] is not None:
                    raise ValueError('Unavailable proxy retained unmasked measurement values')
                if row['status'] in ('delivered', 'dropped'):
                    terminal = epoch(row['terminal_epoch'], arm, clock)
                    acquired = acquisitions[(name, row['sample_id'])]
                    ref = reference(directory/'telemetry'/f'sample_{acquired["sequence"]}.json', arm)
                    receipt = read_telemetry_receipt(ref, root=arm, clock=clock, channels=registry, target_enabled=False)
                    delivered = row['status']=='delivered'
                    expected_sample = {'channel': name, 'sample_id': row['sample_id'], 'acquisition_ns': row['acquisition_ns'],
                                       'arrival_ns': row['arrival_ns'], 'valid': delivered, 'values': row['values'] if delivered else None}
                    if receipt['sample'] != expected_sample or acquired['evidence'] != row['evidence']:
                        raise ValueError('Telemetry receipt changed the acquired proxy measurement')
                    packets.append(receipt['sample'])
                    if receipt['recorded_ns'] != terminal['mission_ns']:
                        raise ValueError('Proxy terminal receipt changed native callback time')
                    if row['dropped'] != (row['status']=='dropped') or receipt['sample']['arrival_ns'] != row['arrival_ns']:
                        raise ValueError('Proxy loss/delivery outcome disagrees with its receipt')
                    if row['status']=='delivered' and row['arrival_ns'] < row['scheduled_arrival_ns']:
                        raise ValueError('Proxy delivered before its modeled arrival')
                elif row['status'] != ('pending' if row['selected'] else 'unsampled'):
                    raise ValueError('Proxy pending or cadence outcome was lost')
                measured = {'role': role, 'channel': name, 'sample_id': row['sample_id'], 'acquisition_ns': row['acquisition_ns'],
                            'scheduled_arrival_ns': row['scheduled_arrival_ns'], 'arrival_ns': row['arrival_ns'], 'status': row['status']}
                for component, label in enumerate('RGB'):
                    measured[f'baseline_{label}'] = row['baseline'][component]
                    for key in ('observed', 'residual', 'expected_offset', 'residual_error'):
                        measured[f'{key}_{label}'] = None
                channel_rows.append(measured)
                rows.append(measured)
            if not actual_values:
                raise ValueError('Proxy has no actual values for residual validation')
            actual = torch.tensor(actual_values, device='cuda', dtype=torch.float64)
            model_difference = (actual-torch.stack(expected_values)).abs().max().item()
            parameters = assumptions['channels'][name]
            expected_offset = torch.tensor(parameters['bias'], device='cuda', dtype=torch.float64) + stamps[indices].to(torch.float64).unsqueeze(-1)/1e9*torch.tensor(parameters['drift_per_s'], device='cuda', dtype=torch.float64)
            residual = actual-baselines[indices]
            bias_drift_error = (residual-expected_offset).abs().max().item()
            if model_difference != 0 or bias_drift_error > tolerance:
                raise ValueError(f'Native proxy residual mismatch batch={model_difference} bias_drift={bias_drift_error} tolerance={tolerance}')
            columns = {'observed': actual.tolist(), 'residual': residual.tolist(), 'expected_offset': expected_offset.tolist(), 'residual_error': (residual-expected_offset).tolist()}
            for local, index in enumerate(indices):
                for component, label in enumerate('RGB'):
                    for key, values in columns.items():
                        channel_rows[index][f'{key}_{label}'] = values[local][component]
            arrivals, selected, latest = [], [], None
            for sample in sorted((row for row in packets if row['arrival_ns'] is not None), key=lambda row: row['arrival_ns']):
                if latest is None or sample['acquisition_ns'] > latest['acquisition_ns']:
                    latest = sample
                arrivals.append(sample['arrival_ns'])
                selected.append(latest)
            reconstructed[name] = (arrivals, selected)
            channel_reports[name] = {'acquisitions': len(originals), 'values_checked': len(actual), 'outcomes': dict(Counter(row['status'] for row in originals)),
                                     'streaming_batch_max_error': model_difference, 'bias_drift_max_error': bias_drift_error,
                                     'residual_min': residual.min().item(), 'residual_max': residual.max().item()}
        statuses = {name: Counter() for name in settings}
        for row, native in zip(decisions, native_decisions, strict=True):
            epoch(row['epoch'], arm, clock)
            if row['step'] != native['step'] or row['epoch']['mission_ns'] != native['decision_epoch']['mission_ns']:
                raise ValueError('Proxy observation is not at its actual controller decision')
            for name, channel in registry['channels'].items():
                expected = select_telemetry(reconstructed, name, channel, False, row['epoch']['mission_ns'])
                if row['selection'][name] != expected:
                    raise ValueError('Native proxy selection differs from causal replay')
                check_observation(row['observation'][name], expected, channel['units'], row['epoch']['mission_ns'])
                statuses[name][expected['status']] += 1
        mission = load_json(verify_reference(result['mission'], arm))
        if mission['counts'] != {'decision': len(decisions), 'telemetry': sum(row['status'] in ('delivered', 'dropped') for row in outcomes)}:
            raise ValueError('Proxy mission export omitted completed samples or decisions')
        for name in settings:
            channel_reports[name]['decisions'] = dict(statuses[name])
        period = min(int(value) for value in torch.diff(stamps).tolist())
        batched = cadence_mask(stamps, period, 0)
        streamed = torch.cat([cadence_mask(stamps[i:i+1], period, 0, int(stamps[i-1]) if i else None) for i in range(len(stamps))])
        if not torch.equal(batched, streamed) or not bool(batched.all()):
            raise ValueError('Rounded native acquisition cadence lost samples across chunks')
        reports[role] = {'channels': channel_reports, 'rounded_cadence_samples': int(batched.sum()),
                         'legacy_exact_grid_samples': int((torch.remainder(stamps, period)==0).sum()),
                         'cadence_period_ns': period, 'decisions': len(decisions), 'source_captures': len(cameras)}
        print(f'Proxy residuals verified role={role} report={reports[role]} tolerance={tolerance}', flush=True)
    summary = {'schema': 'g2_native_rgb_proxy_audit_v1', 'roles': reports, 'live_model_calls': live['model_calls'],
               'passed': True, 'sensor_calibrated': False, 'alignment_budget_frozen': False, 'operational_ready': False,
               'roundoff_tolerance': tolerance, 'roundoff_ulps': ulps, 'implementation_sha256': digest(__file__),
               'source_files': {str(p.relative_to(root)): digest(p) for p in root.rglob('*.json')},
               'scope': 'Native camera-derived proxy effects and causal telemetry; detector and mission qualification remain open'}
    with tempfile.NamedTemporaryFile(mode='w', dir=output, delete=False, newline='') as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path = output/'samples.csv'
    if path.exists() and digest(path) != digest(temporary):
        temporary.unlink()
        raise ValueError('Proxy audit changed on resume')
    temporary.replace(path)
    install(output/'summary.json', summary)
    return summary
