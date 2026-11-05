"""Package and load unchanged temporal evidence without original runtime paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from tqdm import tqdm

from dataset import audit_splits, digest, load_dataset, load_json, verify_reference
from run_roots import refusal

BENCHMARK = Path(__file__).resolve().parents[2]


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def write(path, value):
    """Atomically retain readable metadata without changing existing evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('xb') as stream:
        stream.write(encoded(value))
    temporary.chmod(0o640)
    temporary.replace(path)


def member(root, name):
    """Require a relative, symlink-free member inside its declared bundle root."""
    root = Path(root).resolve()
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or '..' in relative.parts or str(relative) != name:
        raise ValueError(f'Unsafe bundle member: {name}')
    path = root/relative
    if any((root/Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts)+1)) or not path.resolve().is_relative_to(root):
        raise ValueError(f'Bundle member escapes its root: {name}')
    return path


def implementation():
    names = ('src/temporal/portable_temporal.py', 'src/temporal/dataset.py', 'src/temporal/camera_timing.py',
             'src/validation/validate_g2_16_contract.py', 'src/generation/split_registry.py',
             'src/generation/factory/checkpoints.py', 'src/generation/run_roots.py',
             'interface/observation_contract_v1.json', 'interface/temporal_contract_v1.schema.json',
             'interface/g2_18_episode_v1.schema.json', 'interface/field_privilege_register_v2.json')
    return {name: digest(BENCHMARK/name) for name in names}


def inventory(review_path):
    """Inventory the exact loader dependencies of every verified review stream."""
    review_path = Path(review_path).resolve()
    review = load_json(review_path)
    if review.get('schema') != 'g2_18_temporal_review_v1' or not review.get('collection_leakage_check_passed'):
        raise ValueError('Portable handoff requires verified temporal collection evidence')
    manifest = load_json(review_path.parent/'manifest.json')
    for name, row in manifest.items():
        path = member(review_path.parent, name)
        if digest(path) != row['sha256'] or path.stat().st_size != row['bytes']:
            raise ValueError(f'Review artifact changed: {name}')
    if manifest['receipt.json']['sha256'] != digest(review_path):
        raise ValueError('Review receipt differs from its manifest')
    files, streams, roots, cases = {}, [], set(), set()

    def add(name, source, checksum=None):
        member(Path.cwd(), name)
        source = Path(source).resolve()
        actual = digest(source)
        if checksum is not None and actual != checksum:
            raise ValueError(f'Portable dependency changed: {source}')
        row = {'source': str(source), 'sha256': actual, 'bytes': source.stat().st_size}
        if name in files and files[name]['sha256'] != actual:
            raise ValueError(f'Conflicting portable member: {name}')
        files[name] = row

    for condition in review['conditions']:
        case = condition['case']
        if case in cases or Path(case).name != case:
            raise ValueError('Portable conditions must have distinct safe names')
        cases.add(case)
        reference = condition['new_temporal_receipt']
        receipt_path = Path(reference['path']).resolve()
        if digest(receipt_path) != reference['sha256']:
            raise ValueError('Selected temporal export changed')
        temporal, root = receipt_path.parent, receipt_path.parent.parent
        roots.add(str(root))
        receipt = load_json(receipt_path)
        for role, ref in receipt['episodes'].items():
            episode_path = verify_reference(ref, root)
            episode = load_json(episode_path)
            directory = episode_path.parent
            channels = load_json(directory/'channels.json')
            policy = load_json(directory/'camera_policy.json')
            base = f'cases/{case}'
            descriptor = {'case': case, 'role': role, 'root': base, 'episode_id': episode['lineage']['episode_id']}
            for key, path in {'episode': episode_path, 'sensor': directory/'sensor.json', 'channels': directory/'channels.json',
                              'policy': directory/'camera_policy.json', 'registry': temporal/'registry.json'}.items():
                relative = str(path.relative_to(root))
                descriptor[key] = relative
                add(f'{base}/{relative}', path)
            provenance = episode['provenance']
            references = [provenance['dynamics']['source'], provenance['scene'], provenance['target_frame']['binding'],
                          provenance['sensor_reference'], provenance['timing_budget']['evidence'],
                          *[channel['source'] for channel in channels['channels'].values()],
                          *[event['evidence'] for event in episode['labels']['events']],
                          *[{'path': name, 'sha256': sha} for name, sha in episode['assets'].items()]]
            for ref in references:
                add(f'{base}/{ref["path"]}', verify_reference(ref, root), ref['sha256'])
            for key in ('max_age_ns', 'alignment_budget_ns'):
                if policy[key] is None:
                    raise ValueError('Portable review requires a declared timing budget')
                ref = policy[key]['evidence']
                add('evidence/'+ref['sha256'], Path(ref['path']), ref['sha256'])
                roots.add(str(Path(ref['path']).resolve().parent))
            descriptor['source_root'] = str(root)
            streams.append(descriptor)
            print(f'Portable inventory case={case} role={role} images={len(episode["assets"])} decisions={len(episode["packets"])}', flush=True)
    if len(streams) != review['episodes']:
        raise ValueError('Portable inventory omits reviewed streams')
    return {'schema': 'g2_18_bundle_plan_v1', 'review_sha256': digest(review_path), 'files': files,
            'streams': streams, 'producer_roots': sorted(roots), 'implementation': implementation(),
            'bytes': sum(row['bytes'] for row in files.values()), 'window_steps': int(os.environ.get('G2_18_WINDOW_STEPS', '8')),
            'qualification': review['qualification'], 'task_accepted': False, 'asset_publication_approved': False}


def checked_manifest(bundle, expected):
    """Verify every member before opening a recipient dataset."""
    bundle = Path(bundle).resolve()
    path = member(bundle, 'bundle.json')
    if digest(path) != expected:
        raise ValueError('Portable manifest checksum mismatch')
    document = load_json(path)
    if document.get('schema') != 'g2_18_portable_bundle_v1' or document['implementation'] != implementation():
        raise ValueError('Portable bundle schema or consumer source differs')
    paths = {name: member(bundle, name) for name in document['files']}
    actual = {str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != set(paths)|{'bundle.json'}:
        raise ValueError('Portable bundle has missing or unlisted files')
    for name, path in paths.items():
        row = document['files'][name]
        if digest(path) != row['sha256'] or path.stat().st_size != row['bytes']:
            raise ValueError(f'Portable member checksum mismatch: {name}')
    return document


def build(plan, output):
    """Resume verified copies and atomically complete a relocatable working bundle."""
    output = Path(output).resolve()
    if refusal(output) or plan['implementation'] != implementation():
        raise ValueError('Bundle output or prepared consumer source is invalid')
    if any(output.is_relative_to(Path(root).resolve()) or Path(root).resolve().is_relative_to(output) for root in plan['producer_roots']):
        raise ValueError('Bundle output overlaps original producer evidence')
    identity = hashlib.sha256(encoded(plan)).hexdigest()
    if output.exists():
        document = checked_manifest(output, digest(output/'bundle.json'))
        if document['plan_sha256'] != identity:
            raise ValueError('Existing bundle belongs to another plan')
        print(f'Cache hit path={output} key={identity} age_s={time.time()-(output/"bundle.json").stat().st_mtime}', flush=True)
        return document
    staging = output.with_name(output.name+'.partial')
    if staging.exists():
        if not (staging/'state.json').exists() and (staging/'bundle.json').exists():
            document = checked_manifest(staging, digest(staging/'bundle.json'))
            if document['plan_sha256'] != identity:
                raise ValueError('Completed staging bundle belongs to another plan')
            staging.rename(output)
            return document
        if load_json(staging/'state.json') != {'plan_sha256': identity}:
            raise ValueError('Partial bundle belongs to another plan')
    else:
        staging.mkdir(parents=True)
        write(staging/'state.json', {'plan_sha256': identity})
    cadence = int(os.environ.get('G2_18_BUNDLE_PROGRESS_FILES', '100'))
    if cadence <= 0:
        raise ValueError('Bundle progress cadence must be positive')
    for index, (name, row) in enumerate(tqdm(sorted(plan['files'].items()), desc='Verified dependency copies')):
        target = member(staging, name)
        if target.exists():
            if digest(target) != row['sha256'] or target.stat().st_size != row['bytes']:
                raise ValueError(f'Partial bundle member changed: {name}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.copying')
            with Path(row['source']).open('rb') as source, temporary.open('wb') as destination:
                shutil.copyfileobj(source, destination)
            if digest(temporary) != row['sha256'] or temporary.stat().st_size != row['bytes']:
                raise ValueError(f'Source changed during copy: {name}')
            temporary.chmod(0o640)
            temporary.replace(target)
        if index % cadence == 0:
            print(f'Portable copy file={index} total={len(plan["files"])} output={output}', flush=True)
    document = {'schema': 'g2_18_portable_bundle_v1', 'plan_sha256': identity, 'review_sha256': plan['review_sha256'],
                'files': {name: {key: row[key] for key in ('sha256', 'bytes')} for name, row in plan['files'].items()},
                'streams': [{k: v for k, v in row.items() if k != 'source_root'} for row in plan['streams']],
                'window_steps': plan['window_steps'], 'implementation': plan['implementation'],
                'task_accepted': False, 'sealed_custody': False, 'asset_publication_approved': False,
                'qualification': 'Relocatable loader dependencies with unchanged observations and archival provenance. Not a simulator replay, accepted scientific dataset or published asset.'}
    write(staging/'bundle.json', document)
    (staging/'state.json').unlink()
    checked_manifest(staging, digest(staging/'bundle.json'))
    for path in [staging, *staging.rglob('*')]:
        path.chmod(path.stat().st_mode | (0o050 if path.is_dir() else 0o040))
    staging.rename(output)
    print(f'Portable bundle complete files={len(document["files"])} bytes={plan["bytes"]} output={output}', flush=True)
    return document


def open_stream(root, stream, window_steps, evidence_root=None):
    policy = load_json(member(root, stream['policy']))
    return load_dataset([member(root, stream['episode'])], member(root, stream['sensor']), member(root, stream['channels']), None, root,
                        window_steps=window_steps, registry_path=member(root, stream['registry']),
                        camera_timing_policies={stream['episode_id']: policy}, camera_evidence_root=evidence_root)


def window_digest(dataset):
    """Fingerprint every complete window without decoding or changing observations."""
    checksum = hashlib.sha256()
    for index in tqdm(range(len(dataset)), desc='Temporal window fingerprints'):
        checksum.update(encoded(dataset[index]))
    return {'windows': len(dataset), 'sha256': checksum.hexdigest()}


def baseline(plan):
    result = {}
    for stream in plan['streams']:
        dataset = open_stream(Path(stream['source_root']), stream, plan['window_steps'])
        result[stream['episode_id']] = window_digest(dataset)
        print(f'Original stream verified episode={stream["episode_id"]} windows={len(dataset)}', flush=True)
    return result


def load_bundle(bundle, manifest_sha256):
    """Return admitted streams with routing roots separate from observation windows."""
    bundle = Path(bundle).resolve()
    document = checked_manifest(bundle, manifest_sha256)
    datasets = []
    for stream in document['streams']:
        root = member(bundle, stream['root'])
        dataset = open_stream(root, stream, document['window_steps'], member(bundle, 'evidence'))
        datasets.append((root, dataset))
    audit_splits([episode for _, dataset in datasets for episode in dataset.episodes])
    return datasets


def deny_original_reads(roots):
    """Fail real file opens under producer roots during the relocation proof."""
    forbidden = [Path(root).resolve() for root in roots]
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if any(path.is_relative_to(root) for root in forbidden):
                raise PermissionError(f'Producer path is unavailable to this receiver: {path}')
    sys.addaudithook(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expected', type=Path)
    parser.add_argument('--deny-root', action='append', default=[], type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.bundle.resolve()) or refusal(args.output):
        raise ValueError('Receiver receipt must be new, authorized and outside the bundle')
    expected = load_json(args.expected) if args.expected else None
    deny_original_reads(args.deny_root)
    datasets = load_bundle(args.bundle, args.manifest_sha256)
    actual = {dataset.episodes[0]['lineage']['episode_id']: window_digest(dataset) for _, dataset in datasets}
    if expected is not None and actual != expected:
        raise ValueError('Relocated windows differ from the original records')
    result = {'schema': 'g2_18_recipient_verification_v1', 'manifest_sha256': args.manifest_sha256,
              'streams': actual, 'matched_original': expected is not None, 'denied_producer_roots': len(args.deny_root),
              'process_id': os.getpid(), 'job': os.environ.get('SLURM_JOB_ID'), 'task_accepted': False}
    write(args.output, result)
    print(f'Recipient verified streams={len(actual)} windows={sum(row["windows"] for row in actual.values())} output={args.output}', flush=True)


if __name__ == '__main__':
    main()
