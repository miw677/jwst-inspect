"""Audit retained event plans against the intended checkout without submitting work."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess

from full_flight_launch import control_evidence, digest, load, matching_case, refusal, write


def source_comparison(prior, repo):
    """Compare the complete recorded native module census with the intended source."""
    measured = load(Path(prior)/'run/native-inputs.json')['source']
    current = {p.name: digest(p) for p in (Path(repo)/'benchmark/src/temporal').glob('*.py')}
    if not measured or not current:
        raise ValueError('Native source census must be nonempty')
    differences = {name: {'measured': measured.get(name), 'current': current.get(name)}
                   for name in sorted(measured.keys() | current.keys()) if measured.get(name) != current.get(name)}
    return {'matches': not differences, 'differences': differences, 'current': current, 'measured': measured}


def require_current_source(prior, repo):
    """Refuse stale measurements before any event attempt is allocated."""
    comparison = source_comparison(prior, repo)
    if not comparison['matches']:
        raise ValueError(f'Current native source differs from measurement: {list(comparison["differences"])}; refresh the same-case probe')
    return comparison


def command_result(command):
    result = subprocess.run(command, text=True, capture_output=True)
    return {'command': command, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}


def review_case(repo, report_path, launch, output):
    """Retain case integrity, source drift and live helper decisions independently."""
    report_path, launch, output = map(Path, (report_path, launch, output))
    report = load(report_path)
    prior = Path(report['evidence']['enrollment/enrollment.json']['path']).parent.parent
    cohort = prior.parent.parent
    output.mkdir()
    for ref in report['evidence'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError(f'Retained sizing evidence changed: {ref["path"]}')
    if digest(cohort/'plan.json') != report['plan_sha256']:
        raise ValueError('Retained cohort identity changed')
    bound = matching_case(cohort, report['case'], prior, prior)
    control_evidence(prior, load(prior/'enrollment/enrollment.json')['controls'])
    job = (prior/'job_id.txt').read_text().strip()
    if not job.isdecimal() or job != report['measurement_job']:
        raise ValueError('Measurement job identity differs')
    accounting = command_result(['sacct', '-j', job, '--parsable2', '--format=JobID,State%40,ExitCode,ElapsedRaw'])
    write(output/'accounting.json', accounting)
    rows = list(csv.DictReader(accounting['stdout'].splitlines(), delimiter='|'))
    if accounting['returncode'] or not any(r['JobID'] == job for r in rows) or any(r['State'] != 'COMPLETED' or r['ExitCode'] != '0:0' for r in rows):
        raise ValueError('Retained measurement is not a successful completed job')
    if digest(launch/'configuration/event-report.json') != digest(report_path):
        raise ValueError('Selected launch belongs to another report')
    status = load(launch/'launch-status.json') if (launch/'launch-status.json').is_file() else None
    if (launch/'job_id.txt').exists() or status is not None and (status['case'] != report['case'] or status['submitted']):
        raise ValueError('Review requires the unsubmitted matching launch')
    config = launch/'configuration'
    before = {str(p): digest(p) for p in config.glob('*.json')}
    shutil.copy2(config/'plan.json', output/'plan.json')
    plan = command_result(['jwst-gpu-plan', 'check', str(output/'plan.json')])
    write(output/'plan-result.json', plan)
    if plan['returncode'] not in (0, 2):
        raise RuntimeError(f'Scheduler helper error retained at {output}')
    preflight_files = ('gpu-sizing.json', 'preflight-probe.json', 'ladder.json')
    present = [(config/name).is_file() for name in preflight_files]
    if all(present):
        for name in preflight_files:
            shutil.copy2(config/name, output/name)
        preflight = command_result(['jwst-gpu-preflight', 'verdict', '--record', str(output/'gpu-sizing.json'), '--probe', str(output/'preflight-probe.json'), '--ladder', str(output/'ladder.json')])
        preflight['evaluated'] = True
        if preflight['returncode'] not in (0, 3):
            raise RuntimeError(f'Preflight helper error retained at {output}')
    elif any(present) or plan['returncode'] == 0 or (launch/'submission.json').exists() or (launch/'launch-identity.json').exists():
        raise ValueError('Incomplete launch cannot carry a passing plan or submission identity')
    else:
        preflight = {'evaluated': False, 'returncode': None, 'reason': 'Scheduler plan refused before GPU preflight preparation'}
    write(output/'preflight-result.json', preflight)
    if any(digest(path) != sha for path, sha in before.items()):
        raise ValueError('Original launch configuration changed during review')
    comparison = source_comparison(prior, repo)
    write(output/'source-comparison.json', comparison)
    old = load(prior/'submission.json')
    size = load(old['environment']['G2_OPERATING_SIZING'])
    independent_units = len(load(prior/'run/native/result.json')['arms'])
    topology_path = Path(os.environ.get('GPU_PLAN_SHARD_ENV', '/data/shared/gpu-shard.env'))
    topology = dict(line.split('=', 1) for line in topology_path.read_text().splitlines() if line.startswith(('GPU_SHARD_MAX_PER_JOB=', 'GPU_SHARD_BUDGET_MIB=')))
    ceiling = int(topology['GPU_SHARD_MAX_PER_JOB'].split()[0])
    if int(topology['GPU_SHARD_BUDGET_MIB'].split()[0]) != size['slice_budget_mib']:
        raise ValueError('Current slice budget differs from the measurement')
    peak = report['peak_process_vram_mib']
    headroom = report['memory_headroom_fraction']
    if ceiling <= 0 or peak <= 0 or not math.isfinite(headroom) or not 0 < headroom < 1:
        raise ValueError('Invalid memory feasibility inputs')
    budget = ceiling*size['slice_budget_mib']
    raw_owners = min(independent_units, math.floor(budget/peak))
    safe_owners = min(independent_units, math.floor(budget*(1-headroom)/peak))
    capacity = {'topology': {'path': str(topology_path), 'sha256': digest(topology_path)}, 'member_slice_ceiling': ceiling, 'slice_budget_mib': size['slice_budget_mib'],
                'account_budget_mib': budget, 'measured_peak_mib': peak, 'headroom_fraction': headroom,
                'independent_units': independent_units, 'raw_memory_owners': raw_owners,
                'owners_with_headroom': safe_owners, 'raw_owner_headroom_mib': budget-raw_owners*peak,
                'headroom_required_mib': budget*headroom, 'capacity_disagrees': raw_owners != safe_owners,
                'qualification': 'Memory arithmetic only; installed scheduler and GPU helpers remain authoritative'}
    write(output/'memory-capacity.json', capacity)
    blockers = list(report['blockers'])
    if not comparison['matches']:
        blockers.append('Refresh same-case measurement on the intended checkout; native source differs')
    if plan['returncode']:
        blockers.append('Live scheduler plan check refused the retained allocation')
    if not preflight['evaluated']:
        blockers.append('GPU preflight was not evaluated after scheduler refusal')
    elif preflight['returncode']:
        blockers.append('Live GPU preflight remains NO_GO on retained telemetry')
    if capacity['capacity_disagrees']:
        blockers.append('Raw memory capacity exceeds capacity with required headroom; no unsafe worker ladder is authorized')
    blockers.append('Revalidate full launch identity, measurement freshness and live gates immediately before submission')
    result = {'schema': 'g2_event_window_review_v1', 'case': report['case'], 'condition': bound,
              'measurement_job': job, 'report': {'path': str(report_path), 'sha256': digest(report_path)},
              'prior_attempt': str(prior), 'historical_repository': old['environment']['G2_OPERATING_REPO'],
              'intended_repository': str(repo), 'source_matches': comparison['matches'], 'changed_source_count': len(comparison['differences']),
              'coverage_target': {key: report[key] for key in ('event_onset_ns', 'event_end_ns', 'target_ns', 'post_intervals', 'probe_steps', 'declared_horizon_ns')},
              'historical_estimate': {key: report[key] for key in ('expected_total_s', 'selected_shards', 'peak_process_vram_mib', 'shared_device_util_median', 'feasible_owners_at_user_ceiling')},
              'refresh_specification': {'case': report['case'], 'cohort': str(cohort), 'repo': str(repo),
                                       'original_environment': old['environment'], 'original_sizing': size,
                                       'requirements': ['Preserve resolution, samples, native mission protocol and both arms', 'Keep renderer caching disabled', 'Measure current source and runtime identity before sizing long execution', 'Verify actual UUID, shard budget, accepted throughput and effective workers', 'Retain telemetry, executed notebook and per-case control audits']},
              'plan_passed': plan['returncode'] == 0, 'retained_preflight_passed': preflight['returncode'] == 0 if preflight['evaluated'] else None,
              'preflight_evaluated': preflight['evaluated'], 'memory_capacity': capacity,
              'blockers': blockers, 'submission_ready': False, 'submitted': False}
    write(output/'review.json', result)
    print(f'Event review case={report["case"]} measurement_job={job} source_changes={len(comparison["differences"])} plan_passed={result["plan_passed"]} preflight_passed={result["retained_preflight_passed"]} output={output}', flush=True)
    return result


def review(repo, config, output):
    repo, config, output = map(lambda p: Path(p).resolve(), (repo, config, output))
    reason = refusal(output)
    if reason or output.exists():
        raise ValueError(reason or 'Event review output must be new')
    cases = load(config)
    if not cases or any(Path(case).name != case or case in ('.', '..') for case in cases):
        raise ValueError('Supply explicit valid condition identifiers')
    output.mkdir(parents=True)
    reports = {}
    for case, inputs in cases.items():
        if load(inputs['report'])['case'] != case:
            raise ValueError('Configured case differs from sizing report')
        reports[case] = review_case(repo, inputs['report'], inputs['launch'], output/case)
    result = {'schema': 'g2_event_window_review_collection_v1', 'config_sha256': digest(config),
              'repository': str(repo), 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
              'implementation_sha256': digest(__file__), 'cases': reports, 'gpu_submitted': False}
    write(output/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'config', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    review(args.repo, args.config, args.output)
