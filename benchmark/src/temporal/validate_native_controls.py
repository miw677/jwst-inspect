"""Audit actual radiation acquisitions against the enrolled independent realization."""
import csv
import os
from pathlib import Path

from group3_frame_timing import journal
from handoff import digest, install, load_json, verify_reference
from independent_controls import checked
from native_independent_controls import CHANNEL, inputs
from retained_quality import write_csv


def run(root, output, *, role=None):
    """Retain exact sample agreement and event coverage without inferring observability."""
    import torch
    root, output = Path(root).resolve(), Path(output).resolve()
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise ValueError('Native control audit requires one scheduled CUDA device')
    admission = load_json(root/'operating-admission.json')
    enrollment = load_json(checked(admission['temporal_enrollment']))
    control, plan, realized, receipt_path = inputs(enrollment)
    with checked(realized['files']['radiation.csv']).open() as stream:
        counts = list(csv.DictReader(stream))
    native = load_json(root/'result.json') if role is None else None
    selected_roles = list(native['arms']) if native is not None else [role]
    if any(name not in load_json(root/'admission.json')['protocol']['arms'] for name in selected_roles):
        raise ValueError('Control role is absent from admitted protocol')
    records, roles = [], {}
    period = plan['sample_period_ns']
    column = 'elevated_count' if control['factors']['radiation'] else 'background_count'
    independent_arm = role is not None
    for role in selected_roles:
        arm = root/role
        result = load_json(arm/'controls/result.json')
        decisions = journal(arm/'controls/decisions')
        if result['controls'] != control or result['damage_restored'] is not True or len(decisions) != result['decisions']:
            raise ValueError('Native control identity or completion differs')
        if independent_arm:
            retained = [load_json(verify_reference(ref, arm)) for ref in result['samples']]
            for sample in retained:
                verify_reference(sample['identity'], arm)
                for event in sample['events']:
                    verify_reference(event, arm)
            samples = [sample['sample'] for sample in retained if sample['sample']['channel'] == CHANNEL]
        else:
            episode = load_json(root.parent/'temporal'/role/'episode.json')
            samples = [row for row in episode['telemetry']['samples'] if row['channel'] == CHANNEL]
        if len(samples) != len(result['samples']) or not samples:
            raise ValueError('Temporal export omitted native radiation samples')
        rows = []
        for sample in samples:
            acquisition = load_json(arm/'controls'/f'acquisition_{sample["sample_id"]}.json')
            epoch = acquisition['epoch']
            verify_reference(epoch['evidence'], arm)
            bucket = epoch['mission_ns']//period
            if str(bucket) != sample['sample_id'] or not 0 < bucket <= len(counts):
                raise ValueError('Native sample is not the latest completed integration interval')
            end = int(float(counts[bucket-1]['integration_end_ns']))
            expected = int(float(counts[bucket-1][column]))/(period/1e9)
            if end != bucket*period or acquisition['integration_end_ns'] != end or acquisition['integration_start_ns'] != end-period:
                raise ValueError('Recorded integration bounds differ from the realization')
            if sample['acquisition_ns'] != epoch['mission_ns'] or sample['arrival_ns'] != epoch['mission_ns'] or sample['valid'] is not True:
                raise ValueError('Immediate control delivery differs from actual acquisition')
            if sample['values'] != acquisition['values'] or acquisition['observable_ns'] is not None:
                raise ValueError('Exported observation or unknown observability changed')
            rows.append({'role': role, 'sample_id': sample['sample_id'], 'acquisition_ns': epoch['mission_ns'],
                         'integration_end_ns': end, 'measured_cps': sample['values'][0], 'expected_cps': expected})
        measured = torch.tensor([row['measured_cps'] for row in rows], device='cuda', dtype=torch.float64)
        expected = torch.tensor([row['expected_cps'] for row in rows], device='cuda', dtype=torch.float64)
        ends = torch.tensor([row['integration_end_ns'] for row in rows], device='cuda', dtype=torch.int64)
        if not bool(torch.isfinite(measured).all() and torch.equal(measured, expected)):
            raise ValueError('Native radiation counts differ from the enrolled realization')
        if len(rows) > 1 and not bool((ends[1:] > ends[:-1]).all()):
            raise ValueError('Native radiation intervals were duplicated or reordered')
        before = ends <= plan['onset_ns']
        during = (ends > plan['onset_ns']) & (ends-period < plan['onset_ns']+plan['duration_ns'])
        after = ends-period >= plan['onset_ns']+plan['duration_ns']
        roles[role] = {'samples': len(rows), 'before_event': int(before.sum()), 'during_event': int(during.sum()),
                       'after_event': int(after.sum()), 'maximum_residual_cps': float((measured-expected).abs().max()),
                       'onset_crossed': bool(before.any() and during.any()), 'damage_restored': True,
                       'first_event_acquisition_ns': next((row['acquisition_ns'] for row in rows if row['integration_end_ns'] > plan['onset_ns']), None)}
        records.extend(rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'samples.csv', records)
    report = {'schema': 'g2_native_control_audit_v1', 'implementation_sha256': digest(__file__),
              'native_sha256': None if independent_arm else digest(root/'result.json'), 'realization_sha256': digest(receipt_path),
              'samples_sha256': digest(output/'samples.csv'), 'roles': roles, 'exact_count_agreement': True,
              'all_onsets_crossed': all(row['onset_crossed'] for row in roles.values()),
              'observable_ns': None, 'detector_calibrated': False, 'scientific_acceptance': False}
    if independent_arm:
        report.update(schema='g2_independent_arm_controls_v1', arm_source={'path':str(root/role/'controls/result.json'),'sha256':digest(root/role/'controls/result.json')}, paired_acceptance=False)
    install(output/'summary.json', report)
    print(f'Native control audit samples={len(records)} onset_crossed={report["all_onsets_crossed"]} output={output}', flush=True)
    return report
