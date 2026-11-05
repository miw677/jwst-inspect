"""Fit frozen healthy calibration and score every declared development pilot window."""
import csv
import io
import json
import os
from pathlib import Path
import sys

import radiation_pilot_events as events
import radiation_scores as scorer
from detector_protocol_freeze import bindings, verify
from flight_acceptance import sha, write, refusal
from observability_admission import inspect_export, read_bound

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False)+'\n').encode()


def sources():
    return {name: sha((Path(__file__).parent/name).read_bytes()) for name in ('radiation_pilot_stage.py', 'radiation_pilot_events.py')}


def prepare(protocol_path, admission_path, bundle_path, manifest_sha256, output):
    """Freeze an additive pilot protocol without changing the original full-evaluation refusal."""
    from portable_temporal import checked_manifest
    output = Path(output).resolve()
    if output.exists() or refusal(output):
        raise ValueError('Pilot protocol output must be new and in an allowed run root')
    protocol_path, admission_path, bundle_path = Path(protocol_path).resolve(), Path(admission_path).resolve(), Path(bundle_path).resolve()
    spec, protocol_sha = scorer.protocol(protocol_path)
    admission = json.loads(admission_path.read_bytes())
    if admission.get('schema') != 'g2_observability_admission_v1' or admission.get('modality') != 'radiation' or admission.get('integrity_errors'):
        raise ValueError('Pilot requires the complete unchanged original radiation admission')
    inputs = {purpose: [inspect_export(row['root'], 'radiation') for row in rows] for purpose, rows in admission['inputs'].items()}
    if inputs != admission['inputs'] or set(inputs) != {'calibration', 'evaluation'}:
        raise ValueError('Pilot input census differs from the original frozen admission')
    verify(spec, inputs)
    if not inputs['calibration'] or not inputs['evaluation']:
        raise ValueError('Pilot requires both calibration and every declared evaluation export')
    for row in inputs['calibration']:
        if row['missing_gates'] or not row['healthy_for_modality'] or row['condition']['split'] != 'validation':
            raise ValueError('Pilot calibration is not a complete eligible healthy validation family')
    allowed_missing = {'full_horizons', 'full_flight_verified'}
    for row in inputs['evaluation']:
        if set(row['missing_gates'])-allowed_missing or row['condition']['split'] != 'train':
            raise ValueError('Pilot evaluation contains a non-horizon failure or an undeclared split')
    expected_reasons = sorted({f'evaluation: {gate}' for row in inputs['evaluation'] for gate in row['missing_gates']})
    if admission['reasons'] != expected_reasons or admission['input_admitted'] != (not expected_reasons):
        raise ValueError('Original full-evaluation admission reasons differ')
    cases = {row['condition']['case'] for row in inputs['evaluation']}
    if any(cases != set(row['condition']['expected_cases']) for row in inputs['evaluation']):
        raise ValueError('Pilot omitted a declared factorial condition')
    separation_path = protocol_path.parent/'separation.json'
    if sha(separation_path.read_bytes()) != spec['freeze']['separation_sha256']:
        raise ValueError('Original calibration separation receipt changed')
    separation = json.loads(separation_path.read_bytes())
    if not separation['separation_verified'] or not separation['calibration_eligible']:
        raise ValueError('Original calibration separation did not qualify')
    for left in inputs['calibration']:
        for right in inputs['evaluation']:
            a, b = left['condition'], right['condition']
            if a['family_id'] == b['family_id'] or a['cohort'] == b['cohort'] or ({v for v in a['lineage'].values() if v} & {v for v in b['lineage'].values() if v}):
                raise ValueError('Pilot calibration/evaluation lineage overlaps')
            assets = []
            for entry in (left, right):
                root = Path(entry['root'])
                receipt = json.loads((root/'receipt.json').read_bytes())
                assets.append(set(read_bound(root, 'asset_resolver.json', receipt['asset_resolver_sha256'])))
            if assets[0] & assets[1]:
                raise ValueError('Pilot calibration/evaluation RGB identities overlap')
    document = checked_manifest(bundle_path, manifest_sha256)
    streams = events.freeze(bundle_path, document, inputs['evaluation'])
    roots = [protocol_path.parent, admission_path.parent, bundle_path, *(Path(row['root']) for rows in inputs.values() for row in rows)]
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError('Pilot protocol overlaps retained evidence')
    result = {'schema': 'g2_radiation_pilot_protocol_v1', 'sources': sources(), 'protocol': events.reference(protocol_path),
              'admission': events.reference(admission_path), 'separation': events.reference(separation_path),
              'bundle': events.reference(bundle_path/'bundle.json'), 'inputs': inputs, 'bindings': bindings(inputs), 'event_streams': streams,
              'original_full_evaluation_admitted': admission['input_admitted'], 'original_full_evaluation_reasons': admission['reasons'],
              'calibration_complete': True, 'all_declared_pilot_windows_required': True, 'threshold_fitted': False,
              'scope': 'Healthy validation calibration followed by all retained development pilot windows; original complete-trajectory admission is unchanged',
              'event_policy': {'source_effect': 'First valid delivered sample selected at a decision whose realized integration has positive expected synthetic excess',
                               'detector': 'First strict-threshold alert whose causal history contains a source-affected sample',
                               'operational_observable_ns': 'First post-onset valid strict-threshold decision with source effect in its causal history and a valid non-alerting same-damage radiation-disabled control at the exact decision epoch; this is detector-conditioned development observability',
                               'false_alerts': 'Alerts among valid windows with no source-affected sample; preserve all abstentions and roles separately',
                               'observable_ns': 'Unknown physical observability; source-effect availability and detector decisions remain separate',
                               'damage': 'Unknown without a rendered mask and measured visibility assessment',
                               'alert_ns': 'Unknown deployment alert epoch; offline scoring has no simulated inference latency',
                               'uncertainty': 'No independent-window, held-out-family or mission-hour rate claim'},
              'scientific_acceptance': False, 'full_trajectory_acceptance': False}
    output.mkdir(parents=True)
    write(output/'protocol.json', encoded(result))
    print(f'Pilot protocol frozen calibration={len(inputs["calibration"])} evaluation={len(inputs["evaluation"])} streams={len(streams)} original_full_admitted={admission["input_admitted"]} output={output}', flush=True)
    return result


def checked_manifest(path):
    path = Path(path).resolve()
    stage = json.loads(path.read_bytes())
    if stage.get('schema') != 'g2_radiation_pilot_protocol_v1' or stage['sources'] != sources():
        raise ValueError('Pilot stage source differs from its prospective freeze')
    spec, checksum = scorer.protocol(events.checked(stage['protocol']))
    original = json.loads(events.checked(stage['admission']).read_bytes())
    events.checked(stage['separation'])
    events.checked(stage['bundle'])
    if original['inputs'] != stage['inputs'] or bindings(stage['inputs']) != stage['bindings']:
        raise ValueError('Pilot inputs differ from the original frozen census')
    verify(spec, stage['inputs'])
    for purpose, rows in stage['inputs'].items():
        for row in rows:
            if inspect_export(row['root'], 'radiation') != row:
                raise ValueError(f'Pilot {purpose} input changed after freeze')
    for stream in stage['event_streams']:
        for key in ('episode', 'channels', 'applied', 'plan', 'realization', 'counts'):
            events.checked(stream[key])
    return stage, spec, checksum


def persist_csv(path, rows):
    if not rows:
        raise ValueError('Pilot scoring cannot export an empty census')
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue().encode())


def run(torch, batch, manifest_path, output, runtime):
    """Use scheduled CUDA to fit healthy calibration before reading evaluation scores."""
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1 or type(batch) is not int or batch <= 0:
        raise ValueError('Pilot scoring requires one scheduled CUDA device and a measured positive batch size')
    stage, spec, protocol_sha = checked_manifest(manifest_path)
    output = Path(output).resolve()
    roots = [Path(row['root']).resolve() for group in stage['inputs'].values() for row in group]
    roots.extend((Path(manifest_path).resolve().parent, Path(stage['bundle']['path']).parent))
    roots.extend(Path(stage[key]['path']).parent for key in ('protocol', 'admission', 'separation'))
    roots.extend(Path(stream[key]['path']).parent for stream in stage['event_streams'] for key in ('episode', 'channels', 'applied', 'plan', 'realization', 'counts'))
    if refusal(output) or any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError('Pilot score output overlaps retained evidence or is not allowed')
    with scorer.output_lock(output):
        identity = {'stage_sha256': sha(Path(manifest_path).read_bytes()), 'protocol_sha256': protocol_sha,
                    'sources': sources(), 'frozen_sources': spec['freeze']['sources'], 'torch': torch.__version__,
                    'cuda': torch.version.cuda, 'batch_rows': batch}
        identity_path = output/'identity.json'
        if identity_path.exists() and json.loads(identity_path.read_bytes()) != identity:
            raise ValueError('Pilot scoring checkpoint identity differs')
        if not identity_path.exists():
            write(identity_path, encoded(identity))
        counters = {'cache_hits': 0, 'computed_chunks': 0}
        calibration = scorer.collect(torch, batch, stage['inputs']['calibration'], spec, output, identity, counters, runtime, 'calibration')
        usable = [row['score_cps'] for row in calibration if row['valid']]
        alpha = spec['tail_probability']['value']
        if not usable or alpha < 1/(len(usable)+1):
            raise ValueError('Healthy calibration cannot resolve the predeclared empirical tail')
        runtime.event('threshold')
        threshold = float(torch.quantile(torch.tensor(usable, dtype=torch.float64, device='cuda'), 1-alpha, interpolation='higher'))
        frozen = {'schema': 'g2_radiation_pilot_threshold_v1', 'identity': identity, 'threshold_cps': threshold,
                  'calibration_valid_decisions': len(usable), 'calibration_decisions': len(calibration),
                  'tail_probability': alpha, 'inputs': stage['bindings']['calibration'],
                  'qualification': 'Frozen healthy validation empirical quantile; dependent windows provide no held-out false-alert guarantee'}
        threshold_path = output/'threshold.json'
        if threshold_path.exists() and json.loads(threshold_path.read_bytes()) != frozen:
            raise ValueError('Pilot threshold changed from its retained healthy calibration')
        if not threshold_path.exists():
            write(threshold_path, encoded(frozen))
        threshold_sha = sha(threshold_path.read_bytes())
        runtime.event('threshold_persisted')
        evaluation = scorer.collect(torch, batch, stage['inputs']['evaluation'], spec, output, identity, counters, runtime, 'evaluation')
        for purpose, rows in (('calibration', calibration), ('evaluation', evaluation)):
            for start in range(0, len(rows), batch):
                selected = rows[start:start+batch]
                flags = (torch.tensor([row['score_cps'] if row['valid'] else 0 for row in selected], dtype=torch.float64, device='cuda') > threshold).tolist()
                for row, flag in zip(selected, flags, strict=True):
                    row['alert'] = flag if row['valid'] else None
                    row['case'] = stage['inputs'][purpose][row['source']]['condition']['case']
                runtime.event(purpose+'_alerts')
            persist_csv(output/(purpose+'.csv'), rows)
        result = events.measure(torch, evaluation, stage['event_streams'], spec, batch, runtime)
        persist_csv(output/'decisions.csv', result.pop('decisions'))
        write(output/'events.json', encoded(result))
        if sha(threshold_path.read_bytes()) != threshold_sha or checked_manifest(manifest_path)[0] != stage:
            raise ValueError('Frozen threshold or pilot evidence changed while scoring')
        calibration_alerts = int(torch.tensor([row['alert'] is True for row in calibration], dtype=torch.bool, device='cuda').sum())
        receipt = {'schema': 'g2_radiation_pilot_scores_v1', 'identity': identity, 'checkpoint_counts': counters,
                   'job_id': os.environ['SLURM_JOB_ID'], 'calibration_decisions': len(calibration),
                   'calibration_valid_decisions': len(usable), 'calibration_abstentions': len(calibration)-len(usable),
                   'calibration_alerts': calibration_alerts, 'calibration_alert_fraction': calibration_alerts/len(usable), 'evaluation_decisions': len(evaluation),
                   'evaluation_cases': sorted({row['case'] for row in evaluation}), 'event_measurements': result,
                   'files': {name: sha((output/name).read_bytes()) for name in ('threshold.json', 'calibration.csv', 'evaluation.csv', 'decisions.csv', 'events.json')},
                   'original_full_evaluation_admitted': stage['original_full_evaluation_admitted'],
                   'original_full_evaluation_reasons': stage['original_full_evaluation_reasons'],
                   'threshold_frozen_before_evaluation': True, 'all_declared_pilot_windows_scored': True,
                   'source_effect_timing_measured': True, 'physical_observability_measured': False,
                   'radiation_operational_observability_measured': all(row['operational_observable_ns'] is not None for row in result['events'] if row['modality'] == 'radiation'),
                   'rendered_damage_observability_measured': False, 'full_trajectory_acceptance': False, 'scientific_acceptance': False}
        write(output/'receipt.json', encoded(receipt))
        runtime.event('pilot_scores_complete')
        print(f'Pilot radiation complete calibration={len(calibration)} evaluation={len(evaluation)} threshold_cps={threshold} output={output}', flush=True)
        return receipt
