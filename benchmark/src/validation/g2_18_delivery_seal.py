"""Retain approved G2-18 proof additively and seal only freshly created member records."""
import argparse
import csv
import getpass
import grp
import json
import os
from pathlib import Path
import shutil
import stat
import time

from tqdm import tqdm

from g2_18_acceptance_review import successful_job
from g2_18_delivery_supplement import clean_recipient_proof, completed_notebook
from g2_retained_delivery_verify import digest, load, member, relative, verify


def ref(path):
    path = regular(path)
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def regular(path):
    path = Path(path).absolute()
    if any(item.is_symlink() for item in (path, *path.parents)) or not path.is_file():
        raise ValueError(f'Retention input must be a regular file without symlinks: {path}')
    return path.resolve()


def fresh_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.writing')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    os.link(temporary, path)
    temporary.unlink()


def walk(root):
    root = Path(root).absolute()
    if any(item.is_symlink() for item in (root, *root.parents)) or not root.is_dir():
        raise ValueError(f'Retention tree must be an ordinary directory: {root}')
    result = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f'Retention tree has an unsupported entry: {path}')
        if path.is_file():
            result.append(path)
    return result


def copy_file(source, target, mapping):
    source, target = regular(source), Path(target)
    state = source.stat()
    before = (state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns)
    identity = ref(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name+'.copying')
    with source.open('rb') as incoming, temporary.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    state = source.stat()
    after = (state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns)
    if after != before or temporary.stat().st_size != identity['bytes'] or digest(temporary) != identity['sha256']:
        raise ValueError(f'Retention copy changed during transfer: {source}')
    os.link(temporary, target)
    temporary.unlink()
    mapping.append({'source': str(source), 'retained': str(target), 'sha256': identity['sha256'], 'bytes': identity['bytes']})


def copy_tree(source, target, mapping, excluded=()):
    excluded = {Path(path).resolve() for path in excluded}
    for path in tqdm(walk(source), desc=f'Retain {Path(source).name}'):
        if path.resolve() not in excluded:
            copy_file(path, Path(target)/path.relative_to(source), mapping)


def visual_proof(visual, pdf_root, request, manifest_sha256):
    """Require page-level review of every requested notebook export."""
    visual, pdf_root = regular(visual), Path(pdf_root).resolve()
    proof = load(visual)
    if not visual.is_relative_to(pdf_root) or proof.get('schema') != 'g2_18_pdf_visual_review_v1' or proof.get('request_manifest_sha256') != manifest_sha256:
        raise ValueError('Visual review belongs to another request or export root')
    if proof.get('result') != 'passed' or not proof.get('reviewer'):
        raise ValueError('Visual review lacks a completed reviewer result')
    expected = {(entry['custody_group'], entry['package']): entry for entry in request['exports']}
    export = load(member(pdf_root, 'export_receipt.json'))
    successful_job(export['job_id'])
    if digest(member(pdf_root, 'export.py')) != export['source_sha256']:
        raise ValueError('PDF exporter source changed after the completed run')
    documents = {}
    for document in export['documents']:
        source = document['source']
        key = (source['custody_group'], source['package'])
        if key in documents or key not in expected:
            raise ValueError('PDF export receipt repeats or adds an unrequested document')
        original = expected[key]
        notebook = member(pdf_root, str(relative(document['stem'])/'evidence.ipynb'))
        pdf = member(pdf_root, str(relative(document['stem'])/'evidence.pdf'))
        if source['notebook']['sha256'] != original['notebook']['sha256'] or document['notebook_sha256'] != original['notebook']['sha256'] or digest(notebook) != original['notebook']['sha256']:
            raise ValueError('PDF export notebook differs from the requested executed notebook')
        if digest(pdf) != document['pdf_sha256']:
            raise ValueError('PDF bytes differ from the completed export receipt')
        documents[key] = (document, pdf)
    if set(documents) != set(expected) or len(expected) != len(request['exports']):
        raise ValueError('PDF export and request document censuses differ')
    found, result = set(), []
    for entry in proof['exports']:
        key = (entry['custody_group'], entry['package'])
        if key in found or key not in expected:
            raise ValueError('Visual review repeats or adds an unrequested export')
        found.add(key)
        original = expected[key]
        document, exported_pdf = documents[key]
        pages = entry['pages']
        if isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0 or pages != document['pages'] or entry['reviewed_pages'] != list(range(1, pages+1)) or entry['result'] != 'passed':
            raise ValueError(f'Every PDF page must be visually reviewed: {key}')
        if entry['notebook_sha256'] != original['notebook']['sha256']:
            raise ValueError('PDF review source is not the requested executed notebook')
        pdf = regular(entry['pdf']['path'])
        if pdf != exported_pdf or ref(pdf) != entry['pdf']:
            raise ValueError('Reviewed PDF changed or lies outside its export proof')
        result.append((pdf, key[0], original['proposed_pdf_relative_path'], pages))
    if found != set(expected):
        raise ValueError('Visual review omits requested PDF exports')
    return proof, result


def stage(review_root, pdf_root, visual, manifest_sha256, authorization):
    """Copy approved proof into new records before fresh recipient execution."""
    job = os.environ['SLURM_JOB_ID']
    if not job.isdecimal() or not authorization.strip():
        raise ValueError('Retention requires a scheduled job and explicit one-time authorization')
    review_root, pdf_root = Path(review_root).resolve(), Path(pdf_root).resolve()
    request_path = review_root/'supplement/request_proof/delivery_request.json'
    request = load(request_path)
    destinations = {'original_dependency': Path(request['retention_dependencies']['original_delivery']['proposed_records_root']),
                    'new_supplement': Path(request['proposed_records_root'])}
    records = Path('/data/groups/benchmark/records').resolve()
    for destination in destinations.values():
        if destination.parent.resolve() != records or destination.exists() or destination.is_symlink():
            raise ValueError(f'Retention destination must be an absent direct child of Benchmark records: {destination}')
    if len(set(destinations.values())) != len(destinations):
        raise ValueError('Retention roots must be distinct')
    verify(request_path, manifest_sha256, review_root/'original', review_root/'supplement')
    prior = load(review_root/'verification.json')
    if prior.get('verified') is not True or prior['request_manifest_sha256'] != manifest_sha256:
        raise ValueError('Review staging proof does not match the approved request')
    accounting = {'preparation': successful_job(request['job']), 'review_copy': successful_job(prior['current_job'])}
    completed_notebook(review_root/'delivery', request['implementation']['benchmark/notebooks/g2_18_delivery_supplement.py']['sha256'])
    _, pdfs = visual_proof(visual, pdf_root, request, manifest_sha256)
    if any(pdf_root.is_relative_to(path) or path.is_relative_to(pdf_root) for path in destinations.values()):
        raise ValueError('PDF input overlaps a retention destination')
    for destination in destinations.values():
        destination.mkdir(mode=0o2750)
    copied = []
    for source_name, group in (('original', 'original_dependency'), ('supplement', 'new_supplement')):
        copy_tree(review_root/source_name, destinations[group], copied)
    supplement = destinations['new_supplement']
    copy_tree(review_root/'delivery', supplement/'delivery_execution', copied)
    for name in ('verification.json', 'copy-manifest.json'):
        copy_file(review_root/name, supplement/'review_staging_proof'/name, copied)
    for pdf, group, name, pages in pdfs:
        copy_file(pdf, destinations[group]/relative(name), copied)
    copy_tree(pdf_root, supplement/'pdf_export_proof', copied, excluded=[entry[0] for entry in pdfs])
    copy_file(__file__, supplement/'retention_source'/Path(__file__).name, copied)
    relocated = verify(supplement/'request_proof/delivery_request.json', manifest_sha256,
                       destinations['original_dependency'], supplement)
    fresh_json(supplement/'retained-verification-before-consumer.json', relocated)
    value = {'schema': 'g2_18_retention_staging_v1', 'job': job, 'owner': getpass.getuser(),
             'authorization': authorization, 'request_manifest_sha256': manifest_sha256,
             'roots': {key: str(path) for key, path in destinations.items()}, 'review_root': str(review_root),
             'visual_review_original': ref(visual), 'visual_review_retained': str(supplement/'pdf_export_proof'/Path(visual).resolve().relative_to(pdf_root)),
             'pdfs': [{'path': str(destinations[group]/name), 'pages': pages, **{key: val for key, val in ref(pdf).items() if key != 'path'}} for pdf, group, name, pages in pdfs],
             'files': copied, 'accounting': accounting, 'implementation': ref(__file__),
             'classification': 'CPU file copying, streamed hashes and serialized proof metadata; no image decoding or array computation',
             'sealed_custody': False, 'fresh_consumer_at_retained_location': False, 'scientific_acceptance': False}
    fresh_json(supplement/'staging_receipt.json', value)
    for root in destinations.values():
        for path in [root, *[item for item in root.rglob('*') if item.is_dir()]]:
            path.chmod(0o2750)
        for path in walk(root):
            path.chmod(0o640)
    print(f'Retention staged job={job} files={len(copied)} original={destinations["original_dependency"]} supplement={supplement} sealed={False}', flush=True)
    return value


def write_csv(path, fields, rows):
    temporary = path.with_name(path.name+'.writing')
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.link(temporary, path)
    temporary.unlink()


def finalize(supplement, recipient_receipt, recipient_pdf_root, recipient_pdf_review):
    """Seal only newly staged roots after a completed clean replay from their bundle."""
    started, job = time.monotonic(), os.environ['SLURM_JOB_ID']
    supplement = Path(supplement).resolve()
    staging_path = supplement/'staging_receipt.json'
    staging = load(staging_path)
    roots = {key: Path(value) for key, value in staging['roots'].items()}
    records = Path('/data/groups/benchmark/records').resolve()
    if staging['schema'] != 'g2_18_retention_staging_v1' or staging['sealed_custody'] or roots['new_supplement'] != supplement or staging['owner'] != getpass.getuser():
        raise ValueError('Finalization requires this member\'s exact unsealed staging transaction')
    if not job.isdecimal() or any(root.parent.resolve() != records or root.is_symlink() or root.stat().st_uid != os.getuid() for root in roots.values()):
        raise ValueError('Finalization roots must be the current member\'s new Benchmark records')
    if ref(__file__) != staging['implementation'] or any((root/'retention_receipt.json').exists() for root in roots.values()):
        raise ValueError('Retention implementation changed or either root is already sealed')
    successful_job(staging['job'])
    for entry in tqdm(staging['files'], desc='Recheck staged copies'):
        if ref(entry['retained']) != {'path': entry['retained'], 'sha256': entry['sha256'], 'bytes': entry['bytes']}:
            raise ValueError(f'Staged retention member changed: {entry["retained"]}')
    request = load(supplement/'request_proof/delivery_request.json')
    if roots['original_dependency'] != Path(request['retention_dependencies']['original_delivery']['proposed_records_root']) or supplement != Path(request['proposed_records_root']):
        raise ValueError('Staging roots differ from the approved request')
    original_request = load(supplement/'delivery_metadata/dependency_request.json')
    attempt, proof = clean_recipient_proof(recipient_receipt, original_request)
    recipient = load(recipient_receipt)
    config = load(recipient['configuration']['path'])
    expected_bundle = roots['original_dependency']/'portable_proof/result/recipient_bundle/bundle.json'
    if Path(config['inputs']['bundle.json']['path']).resolve() != expected_bundle.resolve():
        raise ValueError('Fresh recipient did not consume the final records bundle')
    recipient_export = {'custody_group': 'new_supplement', 'package': 'retained_recipient_execution',
                        'notebook': proof['notebook']['files']['ipynb'],
                        'proposed_pdf_relative_path': 'export/retained_recipient_execution/evidence.pdf'}
    _, recipient_pdfs = visual_proof(recipient_pdf_review, recipient_pdf_root, {'exports': [recipient_export]}, staging['request_manifest_sha256'])
    copied = []
    copy_tree(attempt, supplement/'retained_recipient_execution', copied)
    copy_file(recipient_receipt, supplement/'retained_recipient_verification.json', copied)
    for pdf, group, name, pages in recipient_pdfs:
        copy_file(pdf, roots[group]/relative(name), copied)
    copy_tree(Path(recipient_pdf_root).resolve(), supplement/'retained_recipient_pdf_proof', copied, excluded=[entry[0] for entry in recipient_pdfs])
    recipient_visual_retained = supplement/'retained_recipient_pdf_proof'/Path(recipient_pdf_review).resolve().relative_to(Path(recipient_pdf_root).resolve())
    result = verify(supplement/'request_proof/delivery_request.json', staging['request_manifest_sha256'], roots['original_dependency'], supplement)
    fresh_json(supplement/'retained-verification-after-consumer.json', result)
    mapping = list(csv.DictReader((supplement/'request_proof/original-path-mapping.csv').open(newline='')))
    aliases = [{'source': item['original_path'], 'retained': str(roots[item['custody_group']]/relative(item['retained_relative_path'])),
                'sha256': item['sha256'], 'bytes': int(item['bytes'])} for item in mapping]
    aliases.extend(staging['files']+copied)
    receipts = {}
    for group, root in roots.items():
        own = [row for row in aliases if Path(row['retained']).is_relative_to(root)]
        write_csv(root/'retention_original_path_mapping.csv', ['source', 'retained', 'sha256', 'bytes'], own)
        members = [{'path': str(path.relative_to(root)), 'sha256': digest(path), 'bytes': path.stat().st_size} for path in tqdm(walk(root), desc=f'Manifest {group}')]
        manifest = root/'retention_manifest.csv'
        write_csv(manifest, ['path', 'sha256', 'bytes'], members)
        receipt = {'schema': 'g2_18_retention_seal_v1', 'status': 'verified_pdf_export_visual_review_and_member_retention',
                   'job': job, 'owner': getpass.getuser(), 'records_root': str(root), 'custody_group': group,
                   'authorization': staging['authorization'], 'manifest': {'path': manifest.name, 'sha256': digest(manifest)},
                   'manifested_files': len(members), 'manifested_bytes': sum(item['bytes'] for item in members),
                   'request_manifest_sha256': staging['request_manifest_sha256'], 'paired_roots': staging['roots'],
                   'visual_review': ref(staging['visual_review_retained']), 'pdfs': staging['pdfs'],
                   'recipient_visual_review': ref(recipient_visual_retained),
                   'recipient_pdf': ref(supplement/recipient_export['proposed_pdf_relative_path']),
                   'fresh_recipient': ref(supplement/'retained_recipient_verification.json'), 'recipient_job': proof['accounting']['job'],
                   'verification': ref(supplement/'retained-verification-after-consumer.json'),
                   'custody': {'kind': 'member_owned_read_only_record', 'owner': getpass.getuser(),
                               'group': grp.getgrgid(root.stat().st_gid).gr_name, 'file_mode': '0440', 'directory_mode': '2550', 'administrator_owned': False},
                   'acceptance': {'retention_verified': True, 'pdf_exported': True, 'pdf_visual_reviewed': True,
                                  'fresh_consumer_at_retained_location': True, 'administrator_standard_converter_used': False,
                                  'retained_recipient_pdf_exported_and_reviewed': True,
                                  'scientific_acceptance': False, 'full_trajectory_acceptance': False, 'merge_approval': False},
                   'status_precedence': 'Supersedes only PDF, visual-review and custody pending labels; original science claims and historical files remain unchanged',
                   'elapsed_s': time.monotonic()-started}
        fresh_json(root/'retention_receipt.json', receipt)
        with (root/'retention_receipt.json.sha256').open('x') as stream:
            stream.write(digest(root/'retention_receipt.json')+'  retention_receipt.json\n')
        receipts[group] = receipt
    for root in roots.values():
        for path in walk(root):
            path.chmod(0o440)
        directories = [root, *[path for path in root.rglob('*') if path.is_dir()]]
        for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
            path.chmod(0o2550)
        if any(stat.S_IMODE(path.stat().st_mode) != 0o440 for path in walk(root)):
            raise ValueError('Retained file read-only permissions did not apply')
        if any(stat.S_IMODE(path.stat().st_mode) != 0o2550 for path in directories):
            raise ValueError('Retained directory read-only permissions did not apply')
    print(f'Retention sealed job={job} roots={staging["roots"]} recipient_job={proof["accounting"]["job"]} administrator_owned={False}', flush=True)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('stage')
    for name in ('review-root', 'pdf-root', 'visual', 'manifest-sha256', 'authorization'):
        prepare.add_argument('--'+name, required=True)
    finish = commands.add_parser('finalize')
    finish.add_argument('--supplement', required=True)
    finish.add_argument('--recipient-receipt', required=True)
    finish.add_argument('--recipient-pdf-root', required=True)
    finish.add_argument('--recipient-pdf-review', required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    stage(**args) if command == 'stage' else finalize(**args)


if __name__ == '__main__':
    main()
