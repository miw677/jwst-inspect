"""Materialize the exact reviewed Factory git object in the private runtime tree."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from group3_capture import SOURCE_CONFIG
from handoff import install
from pilot_assets import sha256

CONFIG = Path(__file__).resolve().parents[2] / 'configs/g2_group3_factory_source.json'


def prepare(destination, config=CONFIG):
    repository = Path(__file__).resolve().parents[3]
    destination = Path(destination).resolve()
    destination.relative_to(repository / 'benchmark/.native-runtime')
    pin = json.loads(Path(config).read_text())
    capture = json.loads(SOURCE_CONFIG.read_text())
    if pin['schema'] != 'g2_group3_factory_source_v1' or pin['sha256'] != capture['factory_sha256']:
        raise ValueError('Factory export does not match the reviewed capture pin')
    source = subprocess.check_output(['git', 'show', f'{pin["commit"]}:{pin["path"]}'], cwd=repository)
    if hashlib.sha256(source).hexdigest() != pin['sha256']:
        raise ValueError('Pinned Factory git object changed')
    identity = {'schema': 'g2_group3_factory_export_v1', 'source': pin, 'config_sha256': sha256(config)}
    if destination.exists():
        paths = {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
        if paths != {'factory/replicator.py', 'factory-source.json'} or any(p.is_symlink() for p in destination.rglob('*')):
            raise ValueError('Private Factory export inventory changed')
        if sha256(destination / 'factory/replicator.py') != pin['sha256']:
            raise ValueError('Private Factory source changed')
        install(destination / 'factory-source.json', identity)
        print(f'Factory export cache hit path={destination} sha256={pin["sha256"]}', flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / 'export'
        (staging / 'factory').mkdir(parents=True)
        (staging / 'factory/replicator.py').write_bytes(source)
        install(staging / 'factory-source.json', identity)
        staging.rename(destination)
    print(f'Factory export ready path={destination} sha256={pin["sha256"]} bytes={len(source)}', flush=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.destination)
