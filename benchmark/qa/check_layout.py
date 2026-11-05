"""Check migration hashes and Python syntax without Isaac Sim or third-party packages.

Run from any directory: python /path/to/repo/benchmark/qa/check_layout.py
This checks the copy snapshot; it does not replace the workstation smoke gate.
"""
import ast
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[2]
    manifest = json.loads((repo / 'benchmark/qa/layout_copy_manifest.json').read_text())
    failures = []
    for item in manifest['files']:
        for key in ('source', 'destination'):
            path = repo / item[key]
            if key == 'source' and item.get('source_revision'):
                content = subprocess.check_output(
                    ['git', 'show', item['source_revision'] + ':' + item['source']], cwd=repo)
                if hashlib.sha256(content).hexdigest() != item['source_sha256']:
                    failures.append(f'Historical source hash mismatch: {path}')
                if item.get('operation') == 'move' and path.exists():
                    failures.append(f'Duplicate remains at moved source: {path}')
            elif not path.is_file():
                failures.append(f'Missing {key}: {path}')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != item[key + '_sha256']:
                failures.append(f'Changed {key}: {path}; review and refresh the migration record')
        if (repo / item['destination']).suffix == '.py':
            ast.parse((repo / item['destination']).read_text(), filename=item['destination'])
    if failures:
        raise SystemExit('\n'.join(failures))
    print(f"PASS: {len(manifest['files'])} source/copy pairs and copied Python syntax")
    print('Workstation launch, rendered outputs and receiver access remain separate gates.')


if __name__ == '__main__':
    main()
