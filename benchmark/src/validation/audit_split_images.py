"""GPU image-similarity and exact-file leakage audit over a real B3 inventory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'generation'))
from split_registry import digest, identity, require
from factory.checkpoints import atomic_json


def audit(inventory_path, output, batch_size, workers, descriptor_side, threshold):
    """Retain all exact and descriptor candidate pairs without calling similarity independence."""
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as functional
    require(os.environ.get('SLURM_JOB_ID'), 'Image audit requires Slurm')
    require(torch.cuda.is_available(), 'Image audit requires a granted GPU')
    require(batch_size > 0 and workers > 0 and descriptor_side > 0 and 0 < threshold <= 1, 'Invalid audit controls')
    started = time.monotonic()
    inventory_path, output = Path(inventory_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(inventory_path.read_text())
    images = inventory['images']
    records = {r['record_id']: r for r in inventory['records']}
    pattern = re.compile(os.environ.get('B3_FILENAME_PATTERN', r'(?i)(anomal|damage|ground.?truth|healthy|label)'))
    fingerprint = identity({'inventory': digest(inventory_path), 'batch': batch_size, 'workers': workers,
                            'side': descriptor_side, 'threshold': threshold, 'filename_pattern': pattern.pattern,
                            'source': digest(__file__)})
    def verified_path(item):
        path = Path(item['path'])
        if not path.is_absolute():
            path = inventory_path.parent / path
        require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'], f'Image changed: {path}')
        return path
    result_path = output / 'image_audit.json'
    if result_path.exists():
        cached = json.loads(result_path.read_text())
        require(cached['identity'] == fingerprint, 'Audit output belongs to different inputs or settings')
        require(digest(output / 'near_duplicate_candidates.csv') == cached['candidate_sha256'], 'Cached candidates changed')
        require(digest(output / 'exact_duplicates.json') == cached['exact_sha256'], 'Cached duplicates changed')
        # The inventory is a declaration, not proof that its current image bytes still match.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(verified_path, images):
                pass
        print(f'Audit cache hit={result_path} identity={fingerprint}', flush=True)
        return cached
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    print(f'Image audit job={os.environ["SLURM_JOB_ID"]} gpu={props.name} uuid={getattr(props, "uuid", "unavailable")} images={len(images)} batch={batch_size} workers={workers}', flush=True)
    def decode(item):
        path = verified_path(item)
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB')).copy()
    descriptors, norms = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(images), batch_size):
            decoded = list(pool.map(decode, images[offset:offset + batch_size]))
            # CPU decoding is staging; pixel normalization and reductions run on CUDA.
            groups, pooled = {}, [None] * len(decoded)
            for index, array in enumerate(decoded):
                groups.setdefault(array.shape, []).append(index)
            for indices in groups.values():
                tensor = torch.stack([torch.from_numpy(decoded[i]) for i in indices]).to(device='cuda', dtype=torch.float32).permute(0, 3, 1, 2)
                group = functional.adaptive_avg_pool2d(tensor, (descriptor_side, descriptor_side)).flatten(1)
                for index, row in zip(indices, group.unbind()):
                    pooled[index] = row
                del tensor
            reduced = torch.stack(pooled)
            centered = reduced - reduced.mean(dim=1, keepdim=True)
            norm = centered.norm(dim=1, keepdim=True)
            descriptors.append(functional.normalize(centered, dim=1))
            norms.extend(norm[:, 0].cpu().tolist())
            if offset % (batch_size * int(os.environ.get('B3_AUDIT_PROGRESS_BATCHES', '10'))) == 0:
                print(f'Descriptors complete={min(offset + batch_size, len(images))}/{len(images)} elapsed_s={time.monotonic()-started:.2f}', flush=True)
    vectors = torch.cat(descriptors)
    rows = 0
    cross = 0
    repeat_found = set()
    candidate_path = output / 'near_duplicate_candidates.csv'
    with candidate_path.with_suffix('.csv.tmp').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['left', 'right', 'cosine', 'cross_split', 'same_realization', 'disposition'])
        for start in range(0, len(images), batch_size):
            scores = vectors[start:start + batch_size] @ vectors.T
            left, right = torch.where(scores >= threshold)
            valid = right > left + start
            left, right = left[valid], right[valid]
            values = scores[left, right].cpu().tolist()
            for i, j, score in zip((left + start).cpu().tolist(), right.cpu().tolist(), values):
                a, b = records[images[i]['record_id']], records[images[j]['record_id']]
                different = a['role'] != b['role']
                related = a['realization_id'] == b['realization_id']
                disposition = 'known_correlated_same_partition' if related and not different else 'review_required'
                writer.writerow([images[i]['path'], images[j]['path'], score, different, related, disposition])
                rows += 1
                cross += int(different)
                if related:
                    repeat_found.add(a['realization_id'])
    candidate_path.with_suffix('.csv.tmp').replace(candidate_path)
    exact = {}
    filename_findings = []
    for image in images:
        exact.setdefault(image['sha256'], []).append(image)
        if pattern.search(Path(image['path']).name):
            filename_findings.append(image['path'])
    exact_groups = [group for group in exact.values() if len(group) > 1]
    exact_cross = [group for group in exact_groups if len({records[i['record_id']]['role'] for i in group}) > 1]
    atomic_json(output / 'exact_duplicates.json', exact_groups)
    summary = {'schema_version': 'b3_image_audit_v1', 'source_sha256': digest(__file__), 'identity': fingerprint,
               'inventory_sha256': digest(inventory_path), 'job_id': os.environ['SLURM_JOB_ID'],
               'device': props.name, 'uuid': str(getattr(props, 'uuid', 'unavailable')), 'torch': torch.__version__,
               'images': len(images), 'roles': sorted({r['role'] for r in records.values()}),
               'descriptor': 'RGB adaptive mean pooling, global mean subtraction, L2 normalization, cosine similarity',
               'descriptor_side': descriptor_side, 'threshold': threshold, 'threshold_status': 'proposed_screening_rule_not_calibrated_independence_proof',
               'constant_descriptors': sum(v == 0 for v in norms), 'near_duplicate_pairs': rows,
               'cross_split_candidates': cross, 'known_realizations_detected': len(repeat_found),
               'exact_duplicate_groups': len(exact_groups), 'cross_split_exact_groups': len(exact_cross),
               'filename_findings': filename_findings, 'filename_pattern': pattern.pattern,
               'batch_size': batch_size, 'decode_workers': workers,
               'elapsed_seconds': time.monotonic() - started, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
               'candidate_sha256': digest(candidate_path), 'exact_sha256': digest(output / 'exact_duplicates.json'),
               'status': 'review_required' if cross or exact_cross or filename_findings or any(v == 0 for v in norms) else 'screen_complete',
               'limitations': ['Similarity is a candidate screen, not proof of causal independence.', 'A single partition does not demonstrate independent split coverage.', 'Owner acceptance and threshold calibration remain separate.']}
    atomic_json(output / 'image_audit.json', summary)
    print(f'Image audit complete={summary}', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=int(os.environ.get('B3_AUDIT_BATCH', '8')))
    parser.add_argument('--workers', type=int, default=int(os.environ.get('B3_DECODE_WORKERS', '4')))
    parser.add_argument('--descriptor-side', type=int, default=int(os.environ.get('B3_DESCRIPTOR_SIDE', '32')))
    parser.add_argument('--threshold', type=float, default=float(os.environ.get('B3_NEAR_COSINE', '0.999')))
    args = parser.parse_args()
    report = audit(args.inventory, args.output, args.batch_size, args.workers, args.descriptor_side, args.threshold)
    sys.exit(0 if report['status'] == 'screen_complete' else 1)
