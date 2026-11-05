"""Verify independent NVML limits against unchanged retained queries and original verifiers."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

from nvml_verdict_replay import BASELINE, bindings, checked, load_inputs, reference
from handoff import digest, install, load_json
from native_nvml_activity import evaluate
from native_nvml_policy import parameters, recorded
from native_nvml_retry import cycle_record, deadline


def semantic(value):
    """Ignore explanatory scope text while preserving all numerical verdict fields."""
    if isinstance(value, dict):
        return {key:semantic(item) for key,item in value.items() if key != 'scope'}
    if isinstance(value, list):
        return [semantic(item) for item in value]
    return value


def default_parity(original, result):
    """Compare every retained selected reading and original phase verdict."""
    checks = {key:original[key] == result[key] for key in
              ('qualified', 'readings', 'active', 'values', 'max_gap_s', 'age_limit_s')}
    phase_checks = []
    for before, after in zip(original['phases'], result['phases'], strict=True):
        keys = set(before)-{'collector_coverage', 'driver_freshness'}
        phase_checks.append(all(before[key] == after[key] for key in keys))
        for key in ('collector_coverage', 'driver_freshness'):
            if key in before:
                phase_checks.append(semantic(before[key]) == semantic(after[key]))
    checks['phases'] = all(phase_checks)
    for key in ('collector_coverage', 'driver_freshness'):
        if key in original:
            checks[key] = semantic(original[key]) == semantic(result[key])
    return checks


def cycle_projection(raw, selected, cycles, policy, *, propagate):
    """Apply deadline arithmetic to real query timestamps without collecting or selecting queries."""
    previous, generated = None, []
    for index, (row, cycle) in enumerate(zip(selected, cycles, strict=True)):
        offset, count = cycle['first_attempt'], cycle['attempt_count']
        first = raw[offset]['query']
        anchor = previous if propagate else cycle['previous_fresh_ns']
        value = cycle_record(index, offset, count, anchor, first, row, policy)
        if value['deadline_ns'] != deadline(anchor, first['end_ns'], policy):
            raise ValueError('Production cycle and deadline helpers disagree')
        generated.append(value)
        if value['status'] == 'available':
            previous = row['end_ns']
    return generated


def diagnose(rows, raw, original, baseline, policy, request):
    """Change one control at a time on fixed observations without claiming alternate collection."""
    cadence = policy['cadence_s']
    available_ages = [row['age_s'] for row in baseline['active'] if row['status'] == 'available']
    if not available_ages or baseline['max_gap_s'] is None:
        raise ValueError('Policy diagnostics require measured fresh ages and query gaps')
    controls = (
        ('collector_gap', 'collector_gap_limit_s', 'G2_NVML_COLLECTOR_MAX_GAP_S',
         (cadence+min(baseline['max_gap_s'], policy['collector_gap_limit_s']))/2,
         'Midpoint of recorded cadence and the smaller of observed maximum gap and original coverage limit'),
        ('driver_age', 'driver_age_limit_s', 'G2_NVML_DRIVER_MAX_AGE_S',
         (statistics.median(available_ages)+max(available_ages))/2,
         'Midpoint of median and maximum originally available steady driver age'),
        ('retry_budget', 'retry_budget_s', 'G2_NVML_RETRY_BUDGET_S',
         (policy['retry_interval_s']+policy['retry_budget_s'])/2,
         'Midpoint of recorded retry interval and original retry budget'),
    )
    variants = []
    for name, field, knob, value, derivation in controls:
        changed = parameters(cadence, environ={knob:str(value)})
        unchanged = all(changed[key] == policy[key] for key in policy if key not in (field, 'sources'))
        if not unchanged or changed[field] == policy[field]:
            raise ValueError(f'Diagnostic does not isolate one changed control: {name}')
        result = evaluate(rows, changed, request['minimum'], windows=request['windows'], retry=original['retry'])
        checks = {'one_control_changed':unchanged,
            'selected_response_values_unchanged':all(
                {k:v for k,v in a.items() if k != 'status'} == {k:v for k,v in b.items() if k != 'status'}
                for a,b in zip(result['readings'],baseline['readings'],strict=True))}
        if name == 'collector_gap':
            checks['driver_verdict_unchanged'] = result['driver_freshness'] == baseline['driver_freshness']
            checks['driver_phases_unchanged'] = all(a['driver_freshness'] == b['driver_freshness']
                for a,b in zip(result['phases'],baseline['phases'],strict=True))
        elif name == 'driver_age':
            checks['collector_verdict_unchanged'] = result['collector_coverage'] == baseline['collector_coverage']
            checks['collector_phases_unchanged'] = all(a['collector_coverage'] == b['collector_coverage']
                for a,b in zip(result['phases'],baseline['phases'],strict=True))
        else:
            checks['recorded_verdicts_unchanged'] = all(result[key] == baseline[key]
                for key in ('qualified', 'readings', 'active', 'values', 'collector_coverage', 'driver_freshness'))
        projected = cycle_projection(raw, rows, original['retry']['cycles'], changed, propagate=False)
        shift = int(changed['retry_budget_s']*1e9)-int(policy['retry_budget_s']*1e9)
        checks['deadline_shift_exact'] = all(after['deadline_ns']-before['deadline_ns'] == shift
            for before,after in zip(original['retry']['cycles'],projected,strict=True))
        variants.append({'name':name, 'environment':{knob:str(value)}, 'derivation':derivation,
            'policy':changed, 'checks':checks, 'evaluation':result,
            'retry_record_qualification':'Raw attempt classifications and observed retry cycles retain the original collection policy; only selected-query diagnostics use the changed age limit.',
            'deadline_diagnostics':{'anchor':'Original recorded previous-fresh query for each cycle',
                'shift_ns':shift, 'cycles':projected,
                'status_changes':sum(a['status'] != b['status'] for a,b in zip(original['retry']['cycles'],projected,strict=True)),
                'qualification':'Conditional arithmetic on retained cycle anchors only; no alternate query schedule, retry selection or collection is reconstructed.'}})
    return variants


def replay(case, output):
    """Retain exact original recomputation and independent diagnostic policy results."""
    started = time.monotonic()
    output.mkdir()
    original, request, evidence = bindings(case)
    print(f'NVML policy replay starting case={case["name"]} original_repo={request["repo"]} queries={len(original["readings"])} output={output}',flush=True)
    command = [sys.executable, '-I', '-B', '-c', BASELINE, json.dumps(request,allow_nan=False)]
    child = subprocess.run(command,capture_output=True,text=True,check=False)
    install(output/'original-execution.json', {'command':command, 'returncode':child.returncode,
        'stdout':child.stdout, 'stderr':child.stderr, 'interpreter':reference(sys.executable),
        'worker_sha256':hashlib.sha256(BASELINE.encode()).hexdigest()})
    child.check_returncode()
    old = json.loads(child.stdout)
    if old['nvml'] != original:
        raise ValueError(f'Frozen original verifier no longer reproduces retained evidence: {case["name"]}')
    install(output/'original.json', old)
    root = Path(request['root'])
    receipt = load_json(root/'receipt.json')
    rows = [json.loads(line) for line in (root/'nvml.jsonl').read_text().splitlines()]
    raw = [json.loads(line) for line in (root/'nvml-attempts.jsonl').read_text().splitlines()]
    policy = parameters(receipt['cadence_s'], environ={})
    if any(policy[key] != request['limit'] for key in ('collector_gap_limit_s','driver_age_limit_s','retry_budget_s')) or policy['retry_interval_s'] != receipt['nvml_retry']['retry_interval_s']:
        raise ValueError('Retained policy does not match the unchanged default operating point')
    baseline = evaluate(rows, policy, request['minimum'], windows=request['windows'], retry=original['retry'])
    checks = default_parity(original, baseline)
    legacy_refusal = None
    try:
        recorded(receipt)
    except ValueError as error:
        legacy_refusal = {'type':type(error).__name__, 'message':str(error)}
    checks['legacy_collection_refused'] = legacy_refusal is not None
    cycles = cycle_projection(raw, rows, original['retry']['cycles'], policy, propagate=True)
    checks['exact_original_cycles'] = cycles == original['retry']['cycles']
    install(output/'default.json', {'policy':policy, 'checks':checks, 'evaluation':baseline, 'cycles':cycles,
        'legacy_collection_refusal':legacy_refusal})
    variants = diagnose(rows, raw, original, baseline, policy, request)
    variant_refs = []
    for variant in variants:
        path = output/(variant['name']+'.json')
        install(path, variant)
        variant_refs.append({'name':variant['name'], 'reference':reference(path), 'checks':variant['checks'],
            'policy':variant['policy'], 'collector':variant['evaluation']['collector_coverage']['qualified'],
            'driver':variant['evaluation']['driver_freshness']['qualified'],
            'projected_cycle_status_changes':variant['deadline_diagnostics']['status_changes']})
    for ref in evidence.values():
        checked(ref)
    counts = {name:dict(sorted(Counter(row['status'] for row in records).items())) for name,records in
              (('selected',original['readings']), ('steady_selected',original['active']), ('raw_attempts',original['retry']['attempt_readings']))}
    result = {'schema':'g2_nvml_policy_replay_case_v1', 'case':case['name'], 'checks':checks,
        'default_parity':all(checks.values()), 'diagnostic_checks_passed':all(all(v['checks'].values()) for v in variants),
        'default_policy':policy, 'original_qualified':original['qualified'], 'statuses':counts,
        'queries':len(rows), 'raw_attempts':len(raw), 'variants':variant_refs, 'sources':evidence,
        'original_execution':reference(output/'original-execution.json'), 'original':reference(output/'original.json'),
        'default':reference(output/'default.json'), 'elapsed_s':time.monotonic()-started,
        'admission_changed':False, 'native_confirmation_pending':True,
        'qualification':'Default parity uses original collection and acceptance; changed-policy rows are metadata diagnostics on the same observations, never retroactive admission.'}
    install(output/'receipt.json', result)
    if not result['default_parity'] or not result['diagnostic_checks_passed']:
        raise ValueError(f'Independent NVML policy replay failed: {case["name"]}; inspect {output}')
    print(f'NVML policy replay finished case={case["name"]} default_parity={result["default_parity"]} diagnostics={result["diagnostic_checks_passed"]} elapsed_s={result["elapsed_s"]}',flush=True)
    return result


def run(manifest_path, output, *, manifest_sha256):
    """Audit every bound case without modifying its records or starting native collection."""
    started = time.monotonic()
    manifest, cases = load_inputs(manifest_path,manifest_sha256)
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    results = [replay(case, output/case['name']) for case in cases]
    table = output/'diagnostics.csv'
    fields = ('case','variant','collector_gap_limit_s','driver_age_limit_s','retry_budget_s','collector','driver','projected_cycle_status_changes')
    temporary = table.with_suffix('.tmp')
    with temporary.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for case in results:
            for variant in case['variants']:
                writer.writerow({'case':case['case'], 'variant':variant['name'],
                    **{key:variant['policy'][key] for key in fields if key.endswith('_s')},
                    **{key:variant[key] for key in ('collector','driver','projected_cycle_status_changes')}})
    temporary.replace(table)
    usage, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    source_root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), Path(__file__).with_name('nvml_verdict_replay.py')]
    sources += [source_root/'temporal'/name for name in ('native_nvml_activity.py','native_nvml_policy.py','native_nvml_retry.py','native_nvml_verdicts.py')]
    result = {'schema':'g2_nvml_policy_replay_v1', 'job':os.environ.get('SLURM_JOB_ID'), 'cases':results,
        'case_count':len(results), 'all_defaults_preserved':all(case['default_parity'] for case in results),
        'all_diagnostic_checks_passed':all(case['diagnostic_checks_passed'] for case in results),
        'manifest':reference(manifest), 'diagnostics':reference(table), 'implementation':{str(p):reference(p) for p in sources},
        'elapsed_s':time.monotonic()-started, 'process_cpu_s':usage.ru_utime+usage.ru_stime,
        'child_cpu_s':children.ru_utime+children.ru_stime, 'peak_rss_kib':usage.ru_maxrss,
        'read_blocks':usage.ru_inblock, 'write_blocks':usage.ru_oublock,
        'admission_changed':False, 'native_confirmation_pending':True,
        'qualification':'CPU exception: source hashes and scalar JSON/CSV monitoring metadata only; no GPU, image, tensor, renderer or alternate collection execution.'}
    install(output/'receipt.json',result)
    print(f'NVML policy replay complete cases={len(results)} defaults={result["all_defaults_preserved"]} independent_checks={result["all_diagnostic_checks_passed"]} output={output}',flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','manifest-sha256','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    run(args.manifest,args.output,manifest_sha256=args.manifest_sha256)
