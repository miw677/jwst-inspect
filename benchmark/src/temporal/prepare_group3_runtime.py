"""Export the pinned Group 3 source and verified LFS bytes into a personal checkout."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

from group3_capture import SOURCE_CONFIG, audit_source
from handoff import install
from pilot_assets import sha256


def prepare(source, destination, config=SOURCE_CONFIG):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    repository = Path(__file__).resolve().parents[3]
    destination.relative_to(repository / 'benchmark' / '.native-runtime')
    pin = json.loads(Path(config).read_text())
    commit = subprocess.check_output(['git', 'rev-parse', f'{pin["commit"]}^{{commit}}'], cwd=source, text=True).strip()
    payload = subprocess.check_output(['git', 'archive', commit, 'autonomous/src/jwst_code'], cwd=source)
    identity = {'commit': commit, 'archive_sha256': hashlib.sha256(payload).hexdigest(), 'config_sha256': sha256(config)}
    receipt = destination / 'dependency.json'
    if receipt.exists():
        retained = json.loads(receipt.read_text())
        if retained['identity'] != identity:
            raise ValueError('Group 3 dependency identity changed; choose a new private destination')
        actual = {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
        if actual != set(retained['files']) | {'dependency.json'}:
            raise ValueError('Group 3 private dependency inventory changed')
        for name, digest in retained['files'].items():
            path = destination / name
            path.resolve().relative_to(destination)
            if path.is_symlink() or sha256(path) != digest:
                raise ValueError(f'Group 3 private dependency changed: {name}')
        print(f'Group 3 dependency cache hit path={destination} commit={commit}', flush=True)
        return destination
    if destination.exists():
        raise FileExistsError(f'Incomplete Group 3 export needs inspection: {destination}')
    files, lfs = {}, {}
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive:
            (destination / member.name).resolve().relative_to(destination)
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f'Unsupported source entry: {member.name}')
            data = archive.extractfile(member).read()
            if data.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
                fields = dict(line.split(' ', 1) for line in data.decode().splitlines())
                actual = source / member.name
                actual.resolve().relative_to(source)
                data = actual.read_bytes()
                if len(data) != int(fields['size']) or hashlib.sha256(data).hexdigest() != fields['oid'].removeprefix('sha256:'):
                    raise ValueError(f'Group 3 LFS payload missing or changed: {member.name}')
                lfs[member.name] = fields
            files[member.name] = data
    destination.mkdir(parents=True)
    for name, data in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    audit_source(destination, config_path=config)
    install(receipt, {'schema': 'g2_group3_dependency_v1', 'identity': identity, 'lfs': lfs,
                      'files': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}})
    print(f'Group 3 dependency ready path={destination} files={len(files)} lfs={len(lfs)}', flush=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination)
