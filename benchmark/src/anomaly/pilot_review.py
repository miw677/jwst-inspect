"""Audit retained producer identities without decoding buffers or accepting labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    """Hash bytes without interpreting image or mesh payloads."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def review_pilot(config_path, receiver_registry_sha256):
    """Preserve producer assessments and verify their selected retained references."""
    config = json.loads(Path(config_path).read_text())
    if config['schema'] != 'g2_19_pilot_review_v1' or config['usage'] != 'diagnostic_only_not_receiver_labels':
        raise ValueError('Unsupported producer review configuration')
    owner = config['owner_proposal']
    owner_path = ROOT / owner['local_path']
    if digest(owner_path) != owner['sha256']:
        raise ValueError('Reviewed owner proposal changed')
    proposal = yaml.safe_load(owner_path.read_text())
    if proposal['operational_taxonomy_replacement'] or proposal['task_complete']:
        raise ValueError('Owner proposal is outside the diagnostic-only review scope')
    root = Path(config['record_root']).resolve()
    verified = {}
    print(f'Producer metadata review start record={root} owner_commit={owner["commit"]} decoding=false', flush=True)

    def retain(relative, expected_sha256, expected_bytes=None):
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Retained reference escapes record root: {relative}')
        actual = digest(path)
        size = path.stat().st_size
        if size <= 0 or actual != expected_sha256 or expected_bytes is not None and size != expected_bytes:
            raise ValueError(f'Retained artifact mismatch: {relative} detected={actual} configured={expected_sha256}')
        verified[relative] = {'path': str(path), 'sha256': actual, 'bytes': size}
        return path

    documents = {}
    for name, ref in config['metadata'].items():
        path = retain(ref['path'], ref['sha256'])
        if path.suffix == '.json':
            documents[name] = json.loads(path.read_text())
    if documents['seal']['manifest_sha256'] != config['metadata']['manifest']['sha256']:
        raise ValueError('Seal and retained manifest fingerprints differ')
    with (root / config['metadata']['manifest']['path']).open() as stream:
        entries = list(csv.DictReader(stream))
    manifest = {row['path']: row for row in entries}
    if len(manifest) != len(entries):
        raise ValueError('Retained manifest contains duplicate paths')

    def manifested(relative):
        row = manifest[relative]
        if row['type'] != 'file':
            raise ValueError(f'Review input is not a retained regular file: {relative}')
        return retain(relative, row['sha256'], int(row['bytes']))

    scene = config['pilot_scene']
    if digest(scene['path']) != scene['sha256']:
        raise ValueError('Pinned pilot base scene changed')
    renders = Path(config['renders_relative_root'])
    samples, status_counts, family_truths = [], {}, {}
    for sample_id, sample in documents['handoff']['samples'].items():
        truth_path = Path(sample['truth_record']).resolve()
        relative_truth = str(truth_path.relative_to(root))
        truth = json.loads(manifested(relative_truth).read_text())
        if truth['family'] != sample['family'] or truth['registry_sha256'] != config['producer_registry_sha256']:
            raise ValueError(f'Producer truth identity differs: {sample_id}')
        if truth['target_stage'] != scene['path'] or truth['target_stage_sha256'] != scene['sha256']:
            raise ValueError(f'Producer base scene differs: {sample_id}')
        quantity = config['quantity_fields'][sample['family']]
        if truth[quantity] != truth['characteristic_size_m']:
            raise ValueError(f'Producer physical quantity differs from normalized size: {sample_id}')
        assessment = sample['detectability']
        views, sidecars = {}, {}
        for kind in ('healthy', 'damaged'):
            view = sample[f'{kind}_view']
            relative = str(renders / f'{view}.sidecar.json')
            sidecar = json.loads(manifested(relative).read_text())
            if sidecar['view'] != view:
                raise ValueError(f'Capture view identity differs: {sample_id}')
            expected_variant = config['healthy_variant']['selection'] if kind == 'healthy' else truth['variant_selection']
            if sidecar['variant']['selection'] != expected_variant or sidecar['variant']['set'] != truth['variant_set']:
                raise ValueError(f'Capture variant differs: {sample_id} {kind}')
            rgb = str(renders / sidecar['buffers']['rgb']['path'])
            manifested(rgb)
            views[kind] = {'sidecar': verified[relative], 'rgb': verified[rgb]}
            sidecars[kind] = sidecar
        for field in config['paired_capture_fields']:
            if sidecars['healthy'][field] != sidecars['damaged'][field]:
                raise ValueError(f'Paired capture changed {field}: {sample_id}')
        mask = str(renders / assessment['mask'])
        manifested(mask)
        family_truths.setdefault(sample['family'], set()).add(verified[relative_truth]['sha256'])
        status = assessment['status']
        status_counts[status] = status_counts.get(status, 0) + 1
        samples.append({'sample_id': sample_id, 'family': sample['family'], 'producer_status': status,
                        'producer_observable_positive': assessment['observable_positive'],
                        'receiver_scoring': 'excluded_pending_acceptance', 'receiver_label': None,
                        'truth': verified[relative_truth], 'diagnostic_mask': verified[mask],
                        'physical_quantity': quantity, 'physical_size_m': truth[quantity],
                        'views': views, 'producer_assessment': assessment})
        print(f'Producer review sample={sample_id} status={status} bytes_verified=true receiver_label=null', flush=True)
    result = {'schema': 'g2_19_pilot_review_result_v1', 'owner_proposal': owner,
              'record_root': str(root), 'config_sha256': digest(config_path),
              'status': 'metadata_verified_receiver_acceptance_pending', 'task_complete': False,
              'pilot_accepted': False, 'operational_ready': False, 'image_validation_performed': False,
              'manifest_scope': 'selected_metadata_rgb_and_diagnostic_masks_only',
              'registry_alignment': {'receiver_sha256': receiver_registry_sha256,
                                     'producer_sha256': config['producer_registry_sha256'],
                                     'matches': receiver_registry_sha256 == config['producer_registry_sha256'],
                                     'canonical_matches_producer': config['canonical_registry']['sha256'] == config['producer_registry_sha256'],
                                     'canonical_snapshot': config['canonical_registry']},
              'producer_status_counts': status_counts,
              'producer_acceptance_summary': documents['acceptance'],
              'distinct_truth_records_by_family': {key: len(value) for key, value in family_truths.items()},
              'independent_realizations_validated': False, 'samples': samples,
              'verified_artifacts': list(verified.values())}
    print(f'Producer review finish samples={len(samples)} verified_artifacts={len(verified)} pilot_accepted={result["pilot_accepted"]}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/g2_19_pilot_review.json')
    parser.add_argument('--receiver-sources', type=Path, default=ROOT / 'config/g2_19_sources.json')
    args = parser.parse_args()
    lock = json.loads(args.receiver_sources.read_text())
    review_pilot(args.config, lock['sources']['registry']['sha256'])


if __name__ == '__main__':
    main()
