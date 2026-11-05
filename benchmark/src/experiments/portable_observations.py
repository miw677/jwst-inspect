"""Export observation-only inputs from a verified portable temporal collection."""
import argparse
import json
import os
from pathlib import Path
import sys

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'temporal'))
from portable_temporal import checked_manifest, deny_original_reads, digest, encoded, implementation, load_bundle, load_json, member, write
from run_roots import refusal
from validate_g2_16_contract import find_forbidden, forbidden_keys


def project(window, episode, root, assets):
    """Keep observation values and masks while replacing image paths with hashes."""
    observations = []
    for slot in window['observations']:
        if slot is None:
            observations.append(None)
            continue
        if set(slot) != {'rgb_asset_ref', 'rgb_valid', 'telemetry'}:
            raise ValueError('Portable observation has unexpected fields')
        reference = slot['rgb_asset_ref']
        checksum = episode['assets'][reference] if reference is not None else None
        if reference is not None:
            assets.setdefault(checksum, set()).add(str(member(root, reference)))
        observations.append({'rgb_sha256': checksum, 'rgb_valid': slot['rgb_valid'], 'telemetry': slot['telemetry']})
    result = {'decision_ns': window['routing']['decision_ns'], 'history_mask': window['history_mask'], 'observations': observations}
    if find_forbidden(result, forbidden_keys()):
        raise ValueError('Portable observation contains forbidden model fields')
    return result


def source_identity():
    return {**implementation(), 'src/experiments/portable_observations.py': digest(__file__)}


def export(bundle, manifest_sha256, review_path, output):
    """Bind complete observation exports to their portable inputs and review reports."""
    bundle, review_path, output = Path(bundle).resolve(), Path(review_path).resolve(), Path(output).resolve()
    inputs = (bundle, review_path.parent)
    if refusal(output) or output.exists() or any(output.is_relative_to(p) or p.is_relative_to(output) for p in inputs):
        raise ValueError('Observation output must be new, authorized and separate from its inputs')
    cadence = int(os.environ.get('G2_OBSERVATION_PROGRESS_STEPS', '500'))
    if cadence <= 0:
        raise ValueError('G2_OBSERVATION_PROGRESS_STEPS must be positive')
    source = source_identity()
    document = checked_manifest(bundle, manifest_sha256)
    if digest(review_path) != document['review_sha256']:
        raise ValueError('Observation review differs from the portable bundle identity')
    review = load_json(review_path)
    if review['schema'] != 'g2_18_temporal_review_v1' or not review['collection_leakage_check_passed']:
        raise ValueError('Observation collection requires verified review lineage')
    conditions = {row['case']: row for row in review['conditions']}
    if len(conditions) != len(review['conditions']) or set(conditions) != {s['case'] for s in document['streams']}:
        raise ValueError('Observation collection condition census differs')
    datasets = load_bundle(bundle, manifest_sha256)
    print(f'Portable observations start streams={len(datasets)} output={output} image_decode=False', flush=True)
    reports, roles, assets = {}, {}, {}
    for case, condition in conditions.items():
        report_path = member(review_path.parent, condition['flight_report'])
        if digest(report_path) != condition['flight_report_sha256']:
            raise ValueError('Observation condition report checksum differs')
        report = load_json(report_path)
        gates = {row['gate']: row['status'] for row in report['gates']}
        if report['schema'] != 'g2_flight_acceptance_report_v2' or report['condition']['case'] != case or any(gates.get(k) != 'passed' for k in ('scheduler', 'receipt_links', 'control_condition', 'causal_export')):
            raise ValueError('Observation collection requires completed causal receipts')
        reports[case], roles[case], assets[case] = report, {}, {}
        target = member(output, case)/'acceptance/report.json'
        target.parent.mkdir(parents=True)
        temporary = target.with_suffix('.json.tmp')
        temporary.write_bytes(report_path.read_bytes())
        temporary.replace(target)
    for stream, (root, dataset) in zip(document['streams'], datasets, strict=True):
        case, role = stream['case'], stream['role']
        episode = dataset.episodes[0]
        expected = {r['role']: r for r in conditions[case]['roles']}
        if role in roles[case] or episode['lineage']['episode_id'] != expected[role]['episode_id'] or len(dataset) != expected[role]['windows']:
            raise ValueError('Observation stream identity or census differs from review')
        target = member(output, case)/f'windows_{len(roles[case])}.jsonl'
        temporary = target.with_suffix('.jsonl.tmp')
        with temporary.open('xb') as destination:
            for index in tqdm(range(len(dataset)), desc='Observation windows'):
                destination.write(encoded(project(dataset[index], episode, root, assets[case])))
                if (index+1) % cadence == 0:
                    print(f'Observation export case={case} role={role} decisions={index+1} total={len(dataset)}', flush=True)
        temporary.replace(target)
        roles[case][role] = {'path': target.name, 'sha256': digest(target), 'decisions': len(dataset), 'window_steps': dataset.window_steps,
                             **{key+'_sha256': digest(member(root, stream[value])) for key, value in (('episode', 'episode'), ('channels', 'channels'), ('camera_policy', 'policy'))}}
        print(f'Observation export complete case={case} role={role} decisions={len(dataset)} path={target}', flush=True)
    cases = {}
    for case, condition in conditions.items():
        if set(roles[case]) != set(reports[case]['roles']) or set(roles[case]) != {row['role'] for row in condition['roles']}:
            raise ValueError('Observation export omitted a native role')
        directory = member(output, case)
        write(directory/'asset_resolver.json', {key: sorted(paths) for key, paths in assets[case].items()})
        receipt = {'schema': 'g2_observation_evidence_v1', 'implementation_sha256': digest(__file__), 'loader_sha256': source['src/temporal/dataset.py'],
                   'acceptance_sha256': digest(directory/'acceptance/report.json'), 'roles': roles[case],
                   'asset_resolver_sha256': digest(directory/'asset_resolver.json'), 'unique_rgb_assets': len(assets[case]),
                   'bundle_manifest_sha256': manifest_sha256, 'review_sha256': document['review_sha256'],
                   'forbidden_fields': 0, 'observability_measured': False, 'observable_ns': None,
                   'full_flight_verified': reports[case]['full_flight_verified'], 'scientific_acceptance': False,
                   'qualification': 'Observation-only portable inputs; no threshold fitting, image decoding, detector calibration or observable-time claim. Resolver and condition metadata remain outside model features.'}
        write(directory/'receipt.json', receipt)
        cases[case] = {'path': f'{case}/receipt.json', 'sha256': digest(directory/'receipt.json')}
    if source != source_identity():
        raise ValueError('Observation exporter source changed during execution')
    result = {'schema': 'g2_portable_observation_collection_v1', 'implementation': source, 'bundle_manifest_sha256': manifest_sha256,
              'review_sha256': document['review_sha256'], 'cases': cases, 'streams': len(datasets),
              'decisions': sum(len(dataset) for _, dataset in datasets), 'forbidden_fields': 0,
              'observability_measured': False, 'observable_ns': None, 'scientific_acceptance': False}
    write(output/'receipt.json', result)
    write(output/'manifest.json', {str(p.relative_to(output)): {'sha256': digest(p), 'bytes': p.stat().st_size} for p in sorted(output.rglob('*')) if p.is_file()})
    print(f'Portable observations complete streams={result["streams"]} decisions={result["decisions"]} output={output}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--deny-root', action='append', default=[], type=Path)
    args = parser.parse_args()
    deny_original_reads(args.deny_root)
    export(args.bundle, args.manifest_sha256, args.review, args.output)
