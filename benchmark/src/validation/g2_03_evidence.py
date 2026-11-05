"""Collect byte-identical reports into a portable proof directory."""
import shutil
from pathlib import Path

from g2_03_identity import digest


def collect(root, artifacts):
    """Copy external evidence atomically and record paths relative to the proof."""
    root = Path(root).resolve()
    entries = []
    for role, source in sorted(artifacts.items()):
        source = Path(source).resolve()
        size, checksum = source.stat().st_size, digest(source)
        target = source if source.is_relative_to(root) else root / 'evidence' / role / source.name
        if target != source:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != size or digest(target) != checksum:
                    raise ValueError(f'Existing proof evidence differs: {target}')
            else:
                temporary = target.with_suffix(target.suffix + '.tmp')
                shutil.copyfile(source, temporary)
                if temporary.stat().st_size != size or digest(temporary) != checksum:
                    raise ValueError(f'Evidence changed during collection: {source}')
                temporary.replace(target)
        entries.append({'role': role, 'path': target.relative_to(root).as_posix(), 'sha256': checksum, 'bytes': size})
        print(f'evidence role={role} path={entries[-1]["path"]} bytes={size} sha256={checksum}', flush=True)
    return entries
