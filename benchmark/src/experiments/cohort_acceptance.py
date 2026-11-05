"""Aggregate explicit flight selections against the enrolled factorial cohort."""
import argparse
import csv
import io
import json
from pathlib import Path
from datetime import datetime, timezone

from control_acceptance_contract import condition
from flight_acceptance import run, sha, write, refusal


def run_cohort(cohort, attempts, output):
    cohort, output = Path(cohort).resolve(), Path(output).resolve()
    attempts = [Path(p).resolve() for p in attempts]
    reason = refusal(output)
    if reason or output.exists() or output.is_relative_to(cohort) or cohort.is_relative_to(output):
        raise ValueError(reason or 'Cohort report must be new and separate from the cohort')
    for attempt in attempts:
        if output.is_relative_to(attempt) or attempt.is_relative_to(output):
            raise ValueError('Cohort output overlaps a selected attempt')
    plan_data = (cohort/'plan.json').read_bytes()
    plan = json.loads(plan_data)
    selected, retained, contracts = {}, {}, {}
    for attempt in attempts:
        enrollment = json.loads((attempt/'enrollment/enrollment.json').read_bytes())
        contract = condition(enrollment, retained)
        case = contract['case']
        if contract['plan_sha256'] != sha(plan_data) or case not in plan['cases']:
            raise ValueError('Selected attempt belongs to another cohort')
        if case in selected or attempt in selected.values():
            raise ValueError('Choose exactly one attempt per condition; retries are not independent conditions')
        if Path(enrollment['native_root']).resolve() != attempt/'run/native':
            raise ValueError('Selected enrollment names another native attempt')
        selected[case], contracts[case] = attempt, contract
    for case in plan['cases']:
        if case not in selected:
            attempt = cohort/case
            enrollment = json.loads((attempt/'enrollment/enrollment.json').read_bytes())
            contract = condition(enrollment, retained)
            if contract['case'] != case or contract['plan_sha256'] != sha(plan_data):
                raise ValueError('Default cohort enrollment differs from planned condition')
            selected[case], contracts[case] = attempt, contract
    first = next(iter(contracts.values()))
    common = ('cohort', 'family_id', 'registry_sha256', 'split', 'lineage', 'identity')
    if any(any(row[key] != first[key] for key in common) for row in contracts.values()):
        raise ValueError('Selected conditions do not share source identity, lineage and split')
    output.mkdir(parents=True)
    write(output/'plan.json', plan_data)
    rows, evidence = [], {}
    for case in plan['cases']:
        report = run(selected[case], output/case)
        if report['condition'] != contracts[case]:
            raise ValueError('Selected enrollment changed while generating reports')
        report_path = output/case/'report.json'
        evidence[case] = {'path': str(report_path.relative_to(output)), 'sha256': sha(report_path.read_bytes())}
        rows.append({'case': case, 'radiation': contracts[case]['factors']['radiation'], 'damage': contracts[case]['factors']['damage'],
                     'job_id': report['job_id'], 'scheduler_state': report['scheduler_state'], 'full_flight_verified': report['full_flight_verified'],
                     'scientific_acceptance': report['scientific_acceptance'], 'attempt': str(selected[case])})
    result = {'schema': 'g2_cohort_acceptance_v1', 'observed_at': datetime.now(timezone.utc).isoformat(),
              'implementation_sha256': sha(Path(__file__).read_bytes()), 'plan_sha256': sha(plan_data),
              'lineage_verified': True, 'shared': {key: first[key] for key in common}, 'conditions': rows, 'reports': evidence,
              'all_full_flights_verified': all(row['full_flight_verified'] for row in rows),
              'scientific_acceptance': all(row['scientific_acceptance'] for row in rows),
              'qualification': 'Enrollment lineage and selected receipt evidence only; no numerical control contrast or observability claim'}
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(output/'conditions.csv', stream.getvalue().encode())
    write(output/'report.json', (json.dumps(result, sort_keys=True, allow_nan=False)+'\n').encode())
    print(f'Cohort acceptance conditions={len(rows)} full_flights={sum(row["full_flight_verified"] for row in rows)} lineage_verified=True output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--attempt', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_cohort(args.cohort, args.attempt, args.output)
