"""Derive rejection from complete evidence while keeping dataset acceptance separate."""
import argparse
import json
import math
from pathlib import Path

from g2_03_identity import cache_key, digest, require_identity
from image_quality_limits import POLICY_VERSION, POLICY_STATUS, retained_limits

PILOTS = ('pilot_1', 'pilot_2')
CORRUPTIONS = {'depth', 'mask', 'box', 'transform', 'calibration', 'exposure', 'missing', 'checksum', 'noise_bias', 'noise_missing_as_zero'}


def evidence(root, summary):
    """Require typed evidence roles and verify each file before parsing it."""
    required = {'fixtures', 'corruptions', 'fixture_manifest', 'fixture_preset', 'telemetry'}
    required |= {f'{pilot}.{kind}' for pilot in PILOTS for kind in ('batch', 'schema', 'metrics', 'audit')}
    entries = summary['evidence']
    if len(entries) != len(required) or {entry['role'] for entry in entries} != required:
        raise ValueError('Required evidence roles are missing, duplicated or unexpected')
    reports, paths = {}, set()
    for entry in entries:
        path = Path(entry['path'])
        path = (root / path).resolve() if not path.is_absolute() else path.resolve()
        if path in paths or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing, empty or reused evidence: {path}')
        paths.add(path)
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'Evidence changed: {path}')
        if path.suffix == '.json':
            reports[entry['role']] = json.loads(path.read_text())
    return reports


def verify_image_verdict(row, expected, audit_frames):
    """Derive image failures from the recorded measurements and retained limits."""
    if 'foreground_fraction' not in row:
        if row['status'] != 'fail' or not row['failures']:
            raise ValueError('Missing measurements cannot be accepted')
        return
    limits = expected['limits']
    detected, names = set(), set()
    def compare(field, name, limit, minimum=True):
        value = row[field]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Invalid measurement: {field}')
        names.add(name)
        if value < limit if minimum else value > limit:
            detected.add(name)
    compare('foreground_fraction', 'subject_coverage', limits['min_subject_coverage'])
    for mode in ('rt', 'pt'):
        compare(mode + '_nonblack_fraction', mode + '_nominal_content', limits['min_subject_coverage'])
        compare(mode + '_subject_nonblack', mode + '_subject_nonblack', limits['min_subject_nonblack'])
        compare(mode + '_background_nonblack', mode + '_background_nonblack', float(expected['settings']['BACKGROUND_NONBLACK']), False)
        if row['frame'] in audit_frames:
            compare(mode + '_subject_median_luma', mode + '_subject_brightness', limits['min_subject_median_luma'])
            compare(mode + '_subject_near_white', mode + '_subject_clipping', limits['max_subject_clipped'], False)
    if set(row['failures']) & names != detected:
        raise ValueError(f"Frame {row['frame']}: failure labels contradict retained-policy measurements")


def evaluate(root):
    """Cross-check summary claims against the recorded numerical outcomes."""
    root = Path(root)
    summary = json.loads((root / 'summary.json').read_text())
    reports = evidence(root, summary)
    required = {'fixtures', 'corruptions', *PILOTS}
    if set(summary['gates']) != required or set(summary['pilot_identities']) != set(PILOTS):
        raise ValueError('Required gates or pilot identities are absent or unexpected')
    fixtures = reports['fixtures']
    metrics = fixtures['metrics']
    if not metrics or not fixtures['noise']['checks'] or fixtures['preset'] != reports['fixture_preset']:
        raise ValueError('Fixture evidence is incomplete or disagrees with its preset')
    common = {'foreground_pixels', 'invalid_foreground_returns', 'unexplained_background_returns', 'radial_error_over_budget', 'axial_error_over_budget', 'radial_axial_relation', 'box_count', 'mask_box_edge_error_px', 'camera_resolution', 'world_to_camera_error', 'camera_calibration_error'}
    required_metrics = {(kind, name) for kind in ('plane', 'sphere', 'checkerboard', 'translated') for name in common}
    required_metrics |= {(kind, 'observed_corner_reprojection_rmse_px') for kind, case in fixtures['preset']['cases'].items() if kind in ('plane', 'sphere', 'checkerboard', 'translated') and case['object'] == 'checkerboard'}
    required_metrics |= {('exposure', 'brightness_increase'), ('clipped', 'valid_returns'), ('noise', 'distribution_checks')}
    if len(metrics) != len(required_metrics) or {(row['fixture'], row['check']) for row in metrics} != required_metrics:
        raise ValueError('Fixture measurement census is incomplete or duplicated')
    if set(fixtures['noise']['checks']) != {'standardized_mean', 'standardized_variance', 'gaussian_cdf', 'dropout_coverage'}:
        raise ValueError('Noise measurement census is incomplete')
    kinds = {row['fixture'] for row in metrics}
    if kinds != {'plane', 'sphere', 'checkerboard', 'translated', 'exposure', 'clipped', 'noise'}:
        raise ValueError('Required fixture measurements are absent or unexpected')
    gates = {'fixtures': 'pass' if not fixtures['failures'] and all(row['passed'] is True for row in metrics) and all(value is True for value in fixtures['noise']['checks'].values()) and fixtures['noise']['status'] == 'pass' else 'fail'}
    corruptions = reports['corruptions']
    cases = corruptions['cases']
    if len(cases) != len(CORRUPTIONS) or {row['case'] for row in cases} != CORRUPTIONS:
        raise ValueError('Corruption census is incomplete or duplicated')
    gates['corruptions'] = 'pass' if all(row['rejected'] is True and row['failures'] for row in cases) else 'fail'
    for pilot in PILOTS:
        report, schema = reports[pilot + '.batch'], reports[pilot + '.schema']
        expected = summary['pilot_identities'][pilot]
        require_identity(report, expected)
        if expected['policy'] != POLICY_VERSION or expected['limits'] != retained_limits():
            raise ValueError(f'{pilot}: receipt does not bind the retained V1 policy')
        count = int(expected['settings']['EXPECTED_FRAMES'])
        frames = report['frames']
        if count <= 0 or report['expected_frames'] != count or schema['expected_frames'] != count:
            raise ValueError(f'{pilot}: frame counts contradict the selected identity')
        if [row['frame'] for row in frames] != [f'{index:04d}' for index in range(count)]:
            raise ValueError(f'{pilot}: incomplete or duplicate frame census')
        audit = reports[pilot + '.audit']['selection']
        if audit != report['radiometric_audit'] or len({row['frame'] for row in audit}) != len(audit) or not audit:
            raise ValueError(f'{pilot}: radiometric selection is missing or inconsistent')
        expected_audit = int(expected['settings']['AUDIT_STRATA']) * int(expected['settings']['AUDIT_PER_STRATUM'])
        if len(audit) != expected_audit:
            raise ValueError(f'{pilot}: incomplete radiometric sample')
        by_frame = {row['frame']: row for row in frames}
        for row in audit:
            for mode in ('rt', 'pt'):
                for field in ('subject_median_luma', 'subject_near_white'):
                    if mode + '_' + field not in by_frame[row['frame']]:
                        raise ValueError(f'{pilot}: audited radiometry is absent')
        schema_status = 'fail' if schema['failures'] else 'pass'
        if schema['status'] != schema_status or report['schema_status'] != schema_status:
            raise ValueError(f'{pilot}: schema verdict contradicts its failures')
        for row in frames:
            verify_image_verdict(row, expected, {item['frame'] for item in audit})
            if row['status'] != ('fail' if row['failures'] else 'pass'):
                raise ValueError(f'{pilot}: frame verdict contradicts its failures')
        gates[pilot] = 'pass' if schema_status == 'pass' and all(row['status'] == 'pass' for row in frames) else 'fail'
    for name, status in gates.items():
        report = reports[name + '.batch'] if name in PILOTS else reports[name]
        if report['status'] != status or summary['gates'][name] != status:
            raise ValueError(f'{name}: summary or report verdict contradicts underlying evidence')
        print(f'gate={name} derived_status={status}', flush=True)
    passed = summary['run_mode'] == 'full' and all(value == 'pass' for value in gates.values())
    if summary['validation_passed'] is not passed or summary['release_accepted'] is not False:
        raise ValueError('Summary contradicts validation or release hold')
    if summary['policy_status'] != POLICY_STATUS:
        raise ValueError('Receipt policy status does not match the retained V1 policy')
    executed = summary['run_mode'] == 'full'
    suite_passed = executed and gates['fixtures'] == 'pass' and gates['corruptions'] == 'pass'
    if summary.get('suite_checks_passed') is not suite_passed:
        raise ValueError('Summary contradicts fixture/corruption suite checks')
    return {'gates': gates, 'validation_passed': passed, 'release_accepted': False, 'suite_checks_passed': suite_passed, 'reason': 'Release is permanently held until a reviewed acceptance-record contract is implemented; failed V1 captures remain rejected', 'pilot_cache_keys': {name: cache_key(value) for name, value in summary['pilot_identities'].items()}}


def check(root):
    """Keep dataset release blocked for failed V1 captures and pending review."""
    result = evaluate(root)
    print(f'validation_passed={result["validation_passed"]} release_accepted={result["release_accepted"]} reason={result["reason"]}', flush=True)
    return result['release_accepted']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    try:
        accepted = check(args.root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'release refused: {type(exc).__name__}: {exc}', flush=True)
        accepted = False
    raise SystemExit(0 if accepted else 1)
