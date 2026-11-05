"""Compare retained monitoring policies without revising native collection or admission."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from handoff import install, load_json
from native_nvml_activity import reading
from nvml_verdict_replay import checked, load_inputs, reference
from nvml_sensitivity_inputs import load_case
from nvml_sensitivity_metrics import analyze


def settings():
    """Declare exploratory ages and comparison parameters without selecting runtime limits."""
    ages = [float(value) for value in os.environ.get('G2_NVML_SENSITIVITY_AGES_S', '5').split(',') if value.strip()]
    quantile = float(os.environ.get('G2_NVML_SENSITIVITY_QUANTILE', '0.95'))
    flat = float(os.environ.get('GPU_PREFLIGHT_LADDER_FLAT_FRAC', '0.05'))
    minimum = int(os.environ.get('GPU_PREFLIGHT_LADDER_POINTS', '3'))
    if any(not math.isfinite(age) or age <= 0 for age in ages) or not 0 < quantile <= 1 or not 0 <= flat < 1 or minimum < 3:
        raise ValueError('Invalid monitoring sensitivity settings')
    return {'explicit_ages_s': sorted(set(ages)), 'quantile': quantile, 'flat_fraction': flat, 'minimum_points': minimum,
        'age_source': 'G2_NVML_SENSITIVITY_AGES_S; diagnostic candidates only, never accepted monitoring thresholds',
        'transition_rule': 'Include original age limits and every run maximum valid nonfuture steady selected age above its original limit; these are exact run-level freshness transition points, not a continuous sample-age curve.'}


def candidates(cases, configuration):
    """Retain declared ages and measured run-level transitions with their original references."""
    values = {}
    for value in configuration['explicit_ages_s']:
        values.setdefault(value, []).append({'kind': 'explicit_diagnostic', 'source': configuration['age_source']})
    for case in cases:
        limit = case['policy']['driver_age_limit_s']
        values.setdefault(limit, []).append({'kind': 'original_policy', 'case': case['case']})
        observed = [reading(row, limit) for row in case['rows']
                    if any(w['begin_ns'] <= row['end_ns'] <= w['end_ns'] for w in case['windows'])]
        eligible = [row for row in observed if row['status'] in ('available', 'stale_or_future') and row['age_s'] >= 0]
        if eligible:
            maximum = max(row['age_s'] for row in eligible)
            if maximum > limit:
                values.setdefault(maximum, []).append({'kind': 'observed_run_transition', 'case': case['case'],
                    'query_ns': [row['query_ns'] for row in eligible if row['age_s'] == maximum],
                    'source': case['original']['source']})
    return [{'age_limit_s': value, 'sources': values[value]} for value in sorted(values)]


def write_table(path, rows):
    """Keep complete structured diagnostics in an atomic CSV with nested fields as JSON."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix('.tmp')
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    temporary.replace(path)
    return reference(path)


def ranks(points):
    """Rank retained unique-decision throughput without substituting GPU activity for output."""
    ordered = sorted({point['throughput'] for point in points}, reverse=True)
    return {point['case']: ordered.index(point['throughput'])+1 for point in points}


def compare_cohorts(cases, summaries, ages, configuration):
    """Separate observed ranks, conditional monitoring screens and unchanged production gates."""
    groups = {}
    for case in cases:
        key = case['cohort']['ranking_id']
        if key is not None and case['measurement'] is not None:
            groups.setdefault(key, []).append(case)
    comparisons = []
    for identity, members in sorted(groups.items()):
        points = [{'case': case['case'], 'job': case['job'], **case['measurement']} for case in members]
        distinct = len({point['threads'] for point in points}) == len(points)
        ordered = sorted(points, key=lambda point: point['threads'])
        change = abs(ordered[-1]['throughput']/ordered[-2]['throughput']-1) if distinct and len(points) > 1 else None
        observed_ranks = ranks(points) if len(points) > 1 else None
        rows = []
        for age in ages:
            selected = {row['case']: row for row in summaries if row['age_limit_s'] == age['age_limit_s']}
            for point in points:
                summary = selected[point['case']]
                other_checks = all(value for key, value in point['checks'].items() if key != 'activity')
                screened = [p for p in points if selected[p['case']]['combined_diagnostic_qualified']
                            and all(value for key, value in p['checks'].items() if key != 'activity')]
                screen_ranks = ranks(screened) if len(points) > 1 else {}
                rows.append({'case': point['case'], 'job': point['job'], 'age_limit_s': age['age_limit_s'],
                    'threads': point['threads'], 'observed_throughput': point['throughput'],
                    'observed_rank': None if observed_ranks is None else observed_ranks[point['case']],
                    'original_measurement_qualified': point['qualified'], 'other_recorded_checks_passed': other_checks,
                    'collector_qualified': summary['collector_qualified'], 'driver_qualified': summary['driver_qualified'],
                    'conditional_monitoring_screen': summary['combined_diagnostic_qualified'] and other_checks,
                    'conditional_rank': screen_ranks.get(point['case']),
                    'query_weighted_sm_median': summary['selected_sm_median'], 'query_weighted_sm_quantile': summary['selected_sm_quantile']})
        original = [point for point in points if point['qualified']]
        comparisons.append({'ranking_id': identity, 'source_id': members[0]['cohort']['source_id'],
            'identity': members[0]['cohort']['ranking_identity'], 'case_count': len(points), 'points': points, 'rows': rows,
            'distinct_thread_settings': distinct, 'minimum_points': configuration['minimum_points'],
            'point_count_sufficient': len(points) >= configuration['minimum_points'],
            'original_qualified_cases': [point['case'] for point in original],
            'observed_last_two_relative_change': change, 'flat_fraction': configuration['flat_fraction'],
            'observed_flat': None if change is None else change <= configuration['flat_fraction'],
            'selected_operating_point': None, 'full_submission_allowed': False,
            'qualification': 'Ranks use fixed observed throughput only within matching retained identities. Conditional screens change selected driver-age classification only; they do not establish native recollection, source compatibility, memory admission or a qualified ladder. Singleton cohorts have no operating-point ranking.'})
    return comparisons


def run(manifest_path, output, *, manifest_sha256):
    """Verify every retained baseline and report an exploratory age-only comparison."""
    started = time.monotonic()
    manifest, specifications = load_inputs(manifest_path, manifest_sha256)
    manifest_data = load_json(manifest)
    for source in manifest_data.get('selection_sources', []):
        checked(source)
    output = Path(output).resolve()
    for case in specifications:
        attempt = Path(case['attempt']).resolve()
        if output == attempt or attempt in output.parents or output in attempt.parents:
            raise ValueError('Sensitivity output must be separate from every retained attempt')
    output.mkdir(parents=True, exist_ok=False)
    configuration = settings()
    install(output/'configuration.json', configuration)
    cases = [load_case(case, output/case['name']) for case in specifications]
    ages = candidates(cases, configuration)
    install(output/'candidates.json', {'candidates': ages, 'configuration': reference(output/'configuration.json'),
        'policy_frozen': False, 'candidate_selection': None})
    summaries, episodes, plateaus, records = [], [], [], []
    for case in cases:
        print(f'Monitoring sensitivity starting case={case["case"]} source_cohort={case["cohort"]["source_id"]} candidates={len(ages)}', flush=True)
        variants = []
        for age in ages:
            report = analyze(case, age['age_limit_s'], quantile=configuration['quantile'])
            if not all(report['checks'].values()):
                raise ValueError(f'Age-only sensitivity changed a fixed constraint: {case["case"]}')
            summary = {**report['summary'], 'source_cohort': case['cohort']['source_id'], 'ranking_cohort': case['cohort']['ranking_id']}
            summaries.append(summary)
            episodes.extend(report['episodes'])
            plateaus.extend(report['plateaus'])
            variants.append({'age_limit_s': age['age_limit_s'], 'checks': report['checks'], 'summary': summary})
        for ref in case['provenance'].values():
            checked(ref)
        records.append({'case': case['case'], 'job': case['job'], 'cohort': case['cohort'],
            'original_qualified': case['original']['qualified'], 'policy': case['policy'], 'measurement': case['measurement'],
            'variants': variants, 'sources': case['provenance'], 'baseline_receipt': reference(output/case['case']/'receipt.json')})
        print(f'Monitoring sensitivity finished case={case["case"]} original_qualified={case["original"]["qualified"]} original_admission_changed={False}', flush=True)
    comparisons = compare_cohorts(cases, summaries, ages, configuration)
    install(output/'cohorts.json', {'cohorts': comparisons, 'full_submission_allowed': False})
    tables = {name: write_table(output/(name+'.csv'), rows) for name, rows in
              (('sensitivity', summaries), ('stale-episodes', episodes), ('timestamp-plateaus', plateaus),
               ('rankings', [{'ranking_id': cohort['ranking_id'], **row} for cohort in comparisons for row in cohort['rows']]))}
    source_root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), *[Path(__file__).with_name(name) for name in
        ('nvml_sensitivity_inputs.py', 'nvml_sensitivity_metrics.py', 'nvml_verdict_replay.py', 'nvml_policy_replay.py', 'separate_arm_ladder.py')]]
    sources += [source_root/'temporal'/name for name in ('native_nvml_activity.py', 'native_nvml_policy.py', 'native_nvml_retry.py', 'native_nvml_verdicts.py')]
    usage, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {'schema': 'g2_nvml_policy_sensitivity_v1', 'job': os.environ.get('SLURM_JOB_ID'), 'cases': records,
        'case_count': len(cases), 'candidate_count': len(ages), 'row_count': len(summaries),
        'source_cohorts': len({case['cohort']['source_id'] for case in cases}), 'comparisons': comparisons,
        'manifest': reference(manifest), 'candidates': reference(output/'candidates.json'),
        'cohorts': reference(output/'cohorts.json'), 'tables': tables, 'configuration': configuration,
        'implementation': {str(path): reference(path) for path in sources},
        'all_originals_reproduced': True, 'all_fixed_constraints_preserved': True, 'admission_changed': False,
        'policy_frozen': False, 'selected_age_limit_s': None, 'full_submission_allowed': False,
        'elapsed_s': time.monotonic()-started, 'process_cpu_s': usage.ru_utime+usage.ru_stime,
        'child_cpu_s': children.ru_utime+children.ru_stime, 'peak_rss_kib': usage.ru_maxrss,
        'read_blocks': usage.ru_inblock, 'write_blocks': usage.ru_oublock,
        'qualification': 'CPU metadata exception: hashes and scalar JSON/CSV only. Observed timestamp plateaus and stale-query spans are not GPU idle intervals or independent trials. A different live age policy may select other retries; this fixed-history report cannot predict that schedule or calibrate driver counter accuracy.'}
    install(output/'receipt.json', result)
    print(f'Monitoring sensitivity complete cases={len(cases)} candidates={len(ages)} source_cohorts={result["source_cohorts"]} elapsed_s={result["elapsed_s"]} output={output} admission_changed={False}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'manifest-sha256', 'output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    run(args.manifest, args.output, manifest_sha256=args.manifest_sha256)
