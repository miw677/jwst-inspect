"""Check calibration and evaluation evidence before an observability threshold is fitted."""
import argparse
import json
from pathlib import Path

from flight_acceptance import sha, write, refusal


def read_bound(root, relative, expected):
    path = (root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Observability reference escapes its export')
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f'Observability evidence checksum mismatch: {relative}')
    return json.loads(data) if path.suffix == '.json' else data


def inspect_export(root, modality):
    root = Path(root).resolve()
    receipt_data = (root/'receipt.json').read_bytes()
    receipt = json.loads(receipt_data)
    if receipt['schema'] != 'g2_observation_evidence_v1':
        raise ValueError('Unsupported observation export')
    report = read_bound(root, 'acceptance/report.json', receipt['acceptance_sha256'])
    healthy = report['schema'] == 'g2_healthy_recovery_admission_v1'
    if report['schema'] not in ('g2_flight_acceptance_report_v2', 'g2_healthy_recovery_admission_v1') or report['condition'] is None:
        raise ValueError('Observation export lacks a supported admission contract')
    condition = report['condition']
    if not receipt['roles'] or set(receipt['roles']) != set(report['roles']):
        raise ValueError('Observation export omitted native roles')
    rows = []
    for role, ref in receipt['roles'].items():
        data = read_bound(root, ref['path'], ref['sha256'])
        records = [json.loads(line) for line in data.decode().splitlines()]
        if len(records) != ref['decisions']:
            raise ValueError('Observation census differs from its receipt')
        rows.append({'role': role, 'decisions': len(records), 'window_steps': ref['window_steps']})
    read_bound(root, 'asset_resolver.json', receipt['asset_resolver_sha256'])
    statuses = {row['gate']: row['status'] for row in report['gates']}
    needed = {'scheduler', 'receipt_links', 'control_condition', 'causal_export', 'full_horizons', 'event_coverage'}
    if healthy:
        from healthy_recovery_admission import REQUIRED
        needed = REQUIRED
        if condition.get('kind') != 'independent_healthy' or any(condition['factors'].values()):
            raise ValueError('Healthy recovery export changed its condition')
    missing = sorted(key for key in needed if statuses.get(key) != 'passed')
    if receipt['forbidden_fields'] != 0:
        missing.append('forbidden_fields')
    qualification = 'healthy_trajectory_verified' if healthy else 'full_flight_verified'
    if receipt.get(qualification) is not True or report.get(qualification) is not True:
        missing.append(qualification)
    return {'root': str(root), 'receipt_sha256': sha(receipt_data), 'condition': condition, 'roles': rows,
            'healthy_for_modality': condition['factors'][modality] is False, 'missing_gates': missing}


def assess(calibration, evaluation, modality, output):
    output = Path(output).resolve()
    sources = [Path(p).resolve() for p in [*calibration, *evaluation]]
    reason = refusal(output)
    if reason or output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in sources):
        raise ValueError(reason or 'Admission output must be new and separate from its evidence')
    if modality not in ('radiation', 'damage'):
        raise ValueError('Modality must identify an enrolled control factor')
    print(f'Observability admission start modality={modality} calibration={len(calibration)} evaluation={len(evaluation)} output={output}', flush=True)
    groups = {'calibration': [], 'evaluation': []}
    errors, reasons = [], []
    seen = set()
    for purpose, paths in (('calibration', calibration), ('evaluation', evaluation)):
        for path in paths:
            try:
                row = inspect_export(path, modality)
                if row['receipt_sha256'] in seen:
                    reasons.append('Repeated export cannot be an independent calibration/evaluation sample')
                seen.add(row['receipt_sha256'])
                groups[purpose].append(row)
                reasons.extend(f'{purpose}: {gate}' for gate in row['missing_gates'])
                if purpose == 'calibration' and not row['healthy_for_modality']:
                    reasons.append('Calibration contains the intervention being detected')
                if purpose == 'calibration' and row['condition']['split'] != 'validation':
                    reasons.append('Threshold calibration requires the dedicated validation split')
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append({'path': str(path), 'error': str(error)})
    if not groups['calibration']:
        reasons.append('Completed healthy calibration observations are absent')
    if not groups['evaluation']:
        reasons.append('Evaluation observations are absent')
    for left in groups['calibration']:
        for right in groups['evaluation']:
            a, b = left['condition'], right['condition']
            if a['family_id'] == b['family_id'] or a['cohort'] == b['cohort']:
                reasons.append('Calibration and evaluation share a causal family or cohort')
            ancestry_a = {v for v in a['lineage'].values() if v is not None}
            ancestry_b = {v for v in b['lineage'].values() if v is not None}
            if ancestry_a & ancestry_b:
                reasons.append('Calibration and evaluation share causal ancestry')
    required = ['freeze detector implementation and modality', 'declare threshold selection and false-alert protocol',
                'fit only admitted healthy validation observations', 'freeze fitted threshold before evaluation',
                'measure held-out detection, false alerts and observable time', 'retain GPU sizing and executed scoring proof']
    result = {'schema': 'g2_observability_admission_v1', 'implementation_sha256': sha(Path(__file__).read_bytes()),
              'modality': modality, 'inputs': groups, 'integrity_errors': errors, 'reasons': sorted(set(reasons)),
              'input_admitted': not errors and not reasons, 'threshold_frozen': False, 'observability_measured': False,
              'observable_ns': None, 'scientific_acceptance': False, 'remaining_protocol': required,
              'qualification': 'Receipt-level calibration eligibility only; no detector fitting, confidence calibration or G2-20/G2-21 acceptance'}
    output.mkdir(parents=True)
    write(output/'report.json', (json.dumps(result, sort_keys=True, allow_nan=False)+'\n').encode())
    print(f'Observability admission finished admitted={result["input_admitted"]} reasons={len(result["reasons"])} errors={len(errors)} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, action='append', default=[])
    parser.add_argument('--evaluation', type=Path, action='append', default=[])
    parser.add_argument('--modality', choices=('radiation', 'damage'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = assess(args.calibration, args.evaluation, args.modality, args.output)
    raise SystemExit(0 if result['input_admitted'] else 2)
