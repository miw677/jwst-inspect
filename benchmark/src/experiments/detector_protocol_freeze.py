"""Freeze a development radiation protocol without fitting or reading evaluation labels."""
import json
from pathlib import Path

from flight_acceptance import sha, write
from observability_admission import assess, read_bound


def sources():
    root = Path(__file__).parent
    names = ('detector_protocol_freeze.py', 'radiation_scores.py', 'radiation_runtime.py', 'observability_admission.py')
    return {name: sha((root/name).read_bytes()) for name in names}


def bindings(inputs):
    return {purpose: sorted(row['receipt_sha256'] for row in rows) for purpose, rows in inputs.items()}


def verify(spec, inputs=None):
    frozen = spec.get('freeze', {})
    if frozen.get('schema') != 'g2_detector_protocol_freeze_v1' or frozen.get('sources') != sources():
        raise ValueError('Detector protocol requires a freeze matching the current implementation')
    if frozen.get('purpose') != 'development_only' or frozen.get('separation_verified') is not True:
        raise ValueError('Detector protocol lacks verified development separation')
    if inputs is not None and frozen.get('inputs') != bindings(inputs):
        raise ValueError('Detector protocol inputs differ from the frozen receipt census')


def freeze(calibration, evaluation, output, alpha, channel, alignment):
    output = Path(output)
    admission = assess(calibration, evaluation, 'radiation', output)
    groups = admission['inputs']
    if admission['integrity_errors'] or any(len(groups[key]) != len(paths) for key, paths in (('calibration', calibration), ('evaluation', evaluation))):
        raise ValueError('Protocol freeze requires readable checksum-bound exports')
    assets = {}
    for rows in groups.values():
        for row in rows:
            root = Path(row['root'])
            receipt = json.loads((root/'receipt.json').read_bytes())
            assets[row['receipt_sha256']] = set(read_bound(root, 'asset_resolver.json', receipt['asset_resolver_sha256']))
    comparisons = []
    for left in groups['calibration']:
        for right in groups['evaluation']:
            a, b = left['condition'], right['condition']
            lineage = sorted({v for v in a['lineage'].values() if v is not None} & {v for v in b['lineage'].values() if v is not None})
            images = sorted(assets[left['receipt_sha256']] & assets[right['receipt_sha256']])
            comparisons.append({'calibration': left['receipt_sha256'], 'evaluation': right['receipt_sha256'],
                                'shared_family': a['family_id'] == b['family_id'], 'shared_cohort': a['cohort'] == b['cohort'],
                                'shared_lineage': lineage, 'shared_image_hashes': images})
    separated = bool(comparisons) and all(not any(row[key] for key in ('shared_family', 'shared_cohort', 'shared_lineage', 'shared_image_hashes')) for row in comparisons)
    eligible = bool(groups['calibration']) and all(row['condition']['split'] == 'validation' and row['healthy_for_modality'] and not row['missing_gates'] for row in groups['calibration'])
    report = {'schema': 'g2_detector_separation_v1', 'comparisons': comparisons, 'separation_verified': separated,
              'calibration_eligible': eligible, 'evaluation_splits': sorted({row['condition']['split'] for row in groups['evaluation']}),
              'evaluation_family_count': len({row['condition']['family_id'] for row in groups['evaluation']}),
              'complete_input_admission': admission['input_admitted'], 'scientific_acceptance': False}
    write(output/'separation.json', (json.dumps(report, sort_keys=True)+'\n').encode())
    if not separated or not eligible:
        raise ValueError('Detector freeze refuses overlapping or ineligible calibration evidence')
    widths = {role['window_steps'] for rows in groups.values() for row in rows for role in row['roles']}
    if len(widths) != 1:
        raise ValueError('Detector freeze requires a common causal history width')
    spec = {'schema': 'g2_radiation_score_protocol_v1', 'statistic': 'causal_window_mean', 'channel': channel,
            'comparison': 'strictly_greater', 'quantile_interpolation': 'higher',
            'tail_probability': {'value': alpha, 'source': 'protocol', 'rationale': 'Predeclared development quantile; not an event-rate target or independent-window guarantee'},
            'minimum_valid_history': {'value': widths.pop(), 'source': 'protocol', 'rationale': 'Require every slot in the exported causal history; otherwise abstain'},
            'freeze': {'schema': 'g2_detector_protocol_freeze_v1', 'purpose': 'development_only', 'sources': sources(),
                       'inputs': bindings(groups), 'separation_verified': True,
                       'separation_sha256': sha((output/'separation.json').read_bytes()),
                       'alignment_sha256': sha(Path(alignment).read_bytes())},
            'evaluation_policy': {'threshold_fit': 'healthy validation only, pooled across declared roles',
                                  'threshold_order': 'persist threshold before evaluation scoring',
                                  'alert_unit': 'valid decision strict exceedance; no event aggregation claim',
                                  'false_alert_measure': 'alerted valid healthy decisions / valid healthy decisions; report abstentions separately',
                                  'uncertainty': 'overlapping windows and paired roles are dependent; no binomial independence assumption',
                                  'final_test': 'requires prospectively enrolled untouched test families and complete acceptance',
                                  'mission_rate': 'requires separately frozen event aggregation, exposure and confidence-interval protocol under G2-21/G2-26'},
            'threshold_frozen': False, 'scientific_acceptance': False}
    from radiation_scores import protocol, validate_window
    for rows in groups.values():
        for row in rows:
            root = Path(row['root'])
            receipt = json.loads((root/'receipt.json').read_bytes())
            for ref in receipt['roles'].values():
                for line in read_bound(root, ref['path'], ref['sha256']).decode().splitlines():
                    validate_window(json.loads(line), channel)
    write(output/'protocol.json', (json.dumps(spec, sort_keys=True, allow_nan=False)+'\n').encode())
    protocol(output/'protocol.json')
    verify(spec, groups)
    print(f'Detector protocol frozen separation={separated} admitted={admission["input_admitted"]} evaluation_splits={report["evaluation_splits"]} output={output}', flush=True)
    return report
