"""Audit current publications using opaque bytes before admitting pilot inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from handoff import install


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit_publication(root):
    """Retain inventory defects without hiding caches or treating publication as qualification."""
    root = Path(root).resolve(strict=True)
    publication = json.loads((root / 'PUBLICATION.json').read_text())
    manifest = root / 'PUBLICATION_MANIFEST.csv'
    if publication['candidate'] or sha256(manifest) != publication['manifest_sha256']:
        raise ValueError(f'Publication identity mismatch: {root}')
    rows = list(csv.DictReader(manifest.open()))
    names = [row['path'] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate publication paths: {root}')
    defects = []
    for row in rows:
        path = root / row['path']
        path.resolve().relative_to(root)
        if path.is_symlink() or not path.is_file():
            defects.append({'path': row['path'], 'reason': 'missing_or_symlink'})
        elif path.stat().st_size != int(row['bytes']) or sha256(path) != row['sha256']:
            defects.append({'path': row['path'], 'reason': 'content_mismatch'})
    allowed = set(names) | {'PUBLICATION.json', 'PUBLICATION_MANIFEST.csv'}
    for path in root.rglob('*'):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or (path.is_file() and name not in allowed):
            defects.append({'path': name, 'reason': 'unlisted_or_symlink'})
    result = {'root': str(root), 'version': publication['version'],
              'published_utc': publication.get('published_utc'),
              'manifest_sha256': sha256(manifest), 'publication_sha256': sha256(root / 'PUBLICATION.json'),
              'files_verified': len(rows), 'defects': defects, 'admitted': not defects,
              'native_qualified': False}
    print(f'Publication audit root={root} files={len(rows)} defects={len(defects)}', flush=True)
    return result


def current_assets(assets, deliverables):
    """Resolve current pointers once and retain immutable version paths."""
    assets = Path(assets).resolve(strict=True)
    with (assets / 'CURRENT.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    selected = {}
    for name in deliverables:
        matches = [row for row in rows if row['group'] == 'digital_twin' and row['deliverable'] == name]
        if len(matches) != 1:
            raise ValueError(f'Expected one current Digital Twin release: {name}')
        row = matches[0]
        pin = Path(row['pin_path']).resolve(strict=True)
        pin.relative_to(assets / 'digital_twin' / name / 'versions')
        if Path(row['read_path']).resolve(strict=True) != pin or pin.name != row['current_version']:
            raise ValueError(f'Current publication changed during audit: {name}')
        selected[name] = audit_publication(pin)
    return {'schema': 'g2_pilot_assets_v1', 'assets': selected, 'runtime_executed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--deliverable', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = current_assets(args.assets, args.deliverable)
    install(args.output, report)
    raise SystemExit(0 if all(item['admitted'] for item in report['assets'].values()) else 1)
