"""Audit enrolled factorial cases and prepare requests without scheduling native work."""
import argparse
import csv
import json
from pathlib import Path

from control_acceptance_contract import condition
from flight_acceptance import sha, write, refusal


def prepare(cohort, output, current_index):
    cohort, output = Path(cohort).resolve(), Path(output).resolve()
    reason = refusal(output)
    if reason or output.exists() or output.is_relative_to(cohort) or cohort.is_relative_to(output):
        raise ValueError(reason or 'Preparation requires a new output separate from the cohort')
    plan_path = cohort/'plan.json'
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    sources = {}
    for name, ref in plan['sources'].items():
        path = Path(ref['path'])
        actual = sha(path.read_bytes()) if path.is_file() else None
        sources[name] = {'path': str(path), 'expected_sha256': ref['sha256'], 'actual_sha256': actual, 'unchanged': actual == ref['sha256']}
    index_bytes = Path(current_index).read_bytes()
    publications = list(csv.DictReader(index_bytes.decode().splitlines()))
    published_inputs = {}
    for name, ref in plan['sources'].items():
        path = Path(ref['path']).resolve()
        if 'versions' not in path.parts:
            continue
        version_root = Path(*path.parts[:path.parts.index('versions')+2])
        matches = [row for row in publications if Path(row['pin_path']).parent == version_root.parent]
        published_inputs[name] = {'pinned_version': str(version_root), 'current': len(matches) == 1 and Path(matches[0]['pin_path']) == version_root}
    selected = {case: factors for case, factors in plan['cases'].items() if not all(factors.values())}
    records = {}
    family = None
    for case, factors in selected.items():
        if Path(case).name != case:
            raise ValueError('Invalid case path')
        enrollment_path = cohort/case/'enrollment/enrollment.json'
        raw = enrollment_path.read_bytes()
        enrollment = json.loads(raw)
        retained = {}
        bound = condition(enrollment, retained)
        if bound['case'] != case or bound['plan_sha256'] != sha(plan_bytes) or bound['factors'] != factors:
            raise ValueError('Condition does not bind the selected cohort plan')
        if family is not None and bound['family_id'] != family:
            raise ValueError('Remaining conditions do not share their enrolled family')
        family = bound['family_id']
        native = Path(enrollment['native_root']).resolve()
        if native != cohort/case/'run/native':
            raise ValueError('Enrolled native root differs from its case')
        end = plan['onset_ns']+plan['duration_ns']
        if not 0 <= plan['onset_ns'] < end < plan['horizon_ns']:
            raise ValueError('Full horizon must contain the event end and post-event observations')
        blockers = ['Case-specific accepted onset and memory probes and measured resource plan are not attached']
        if native.exists():
            blockers.append('Native output already exists; allocate a fresh enrollment before execution')
        if not all(row['unchanged'] for row in sources.values()):
            blockers.append('One or more source references changed or are missing')
        if not all(row['current'] for row in published_inputs.values()):
            blockers.append('Published input version is no longer current; resolve cohort consistency before new runs')
        job_files = sorted((cohort/case).rglob('job_id.txt'))
        records[case] = {'schema': 'g2_factorial_run_request_v1', 'case': case, 'factors': factors,
                         'enrollment': {'path': str(enrollment_path), 'sha256': sha(raw)}, 'condition': bound,
                         'native_root': str(native), 'native_output_exists': native.exists(),
                         'recorded_jobs': [{'path': str(path), 'job_id': path.read_text().strip()} for path in job_files],
                         'protocol': plan['sources']['protocol'], 'profile': plan['sources']['profile'],
                         'horizon_ns': plan['horizon_ns'], 'onset_ns': plan['onset_ns'], 'event_end_ns': end,
                         'sample_period_ns': plan['sample_period_ns'],
                         'expectations': {'radiation_excess_enabled': factors['radiation'], 'radiation_returns_to_background_after_event': factors['radiation'],
                                          'background_sampling_throughout': True, 'preexisting_damage_enabled': factors['damage'],
                                          'damage_persists_through_episode': factors['damage'], 'paired_lighting_required': True,
                                          'observable_time_requires_measurement': True},
                         'launcher': {'entry_point': 'benchmark/src/experiments/full_flight_launch.py', 'subcommand': 'prepare', 'case_argument': case},
                         'submission_ready': False, 'blockers': blockers}
    output.mkdir(parents=True)
    for case, record in records.items():
        write(output/f'{case}.json', (json.dumps(record, sort_keys=True)+'\n').encode())
    report = {'schema': 'g2_factorial_preparation_v1', 'plan_sha256': sha(plan_bytes), 'sources': sources,
              'current_index_sha256': sha(index_bytes), 'published_inputs': published_inputs, 'family_id': family,
              'requests': {case: {'path': f'{case}.json', 'sha256': sha((output/f'{case}.json').read_bytes())} for case in records},
              'submission_ready': False, 'jobs_submitted': False, 'implementation_sha256': sha(Path(__file__).read_bytes())}
    write(output/'report.json', (json.dumps(report, sort_keys=True)+'\n').encode())
    print(f'Factorial preparation cases={list(records)} unchanged_sources={sum(row["unchanged"] for row in sources.values())}/{len(sources)} output={output} submitted=False', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'output', 'current-index'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.cohort, args.output, args.current_index)
