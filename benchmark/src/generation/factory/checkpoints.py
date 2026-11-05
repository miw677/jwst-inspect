"""Frame-completion checkpoints; no Isaac imports. GPU replay proof is separate."""
import hashlib
import json
import os
import re
from pathlib import Path

PATTERNS = ('rgb_rt_{:04d}.png', 'rgb_pt_{:04d}.png', 'bbox_{:04d}.json',
            'semantic_segmentation_{:04d}.png', 'segmentation_classes_{:04d}.json',
            'depth_{:04d}.npy', 'frame_{:04d}.json', 'counterfactual_pair_{:04d}.json')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, record):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)

def verify_resume(run, identity, config_hash, scene_hash, config):
    if not re.fullmatch(r'run_[A-Za-z0-9_]+', run.name):
        raise ValueError('Invalid resume run ID')
    randomization = config.get('randomization', {})
    if not randomization.get('frame_indexed_reseed') or type(randomization.get('seed')) is not int:
        raise ValueError('Resume requires an explicit seed and frame-indexed reseeding')
    if config.get('renderer', {}).get('mode') != 'counterfactual':
        raise ValueError('Checkpoint resume currently supports counterfactual runs only')
    saved = json.loads((run / 'run_manifest.json').read_text())
    from split_registry import check_binding
    if saved.get('split_identity') != check_binding(config):
        raise ValueError('Resume split registry mismatch')
    expected = dict(experiment_id=identity, config_sha256=config_hash, scene_sha256=scene_hash)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError('Resume identity/config/scene mismatch')
    return saved

def complete_frame(dataset, frame):
    dataset = Path(dataset)
    try:
        record = json.loads((dataset / f'checkpoint_{frame:04d}.json').read_text())
        names = {pattern.format(frame) for pattern in PATTERNS}
        return (record['version'] == 1 and record['frame_id'] == frame
                and set(record['artifacts']) == names
                and all((dataset / name).stat().st_size > 0 and digest(dataset / name) == value
                        for name, value in record['artifacts'].items()))
    # AttributeError included deliberately: a checkpoint whose 'artifacts' is a
    # JSON list of the right names passes the set comparison above and then
    # raises on .items(). This function's contract is to distrust the file.
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False

def mark_complete(dataset, frame):
    dataset = Path(dataset)
    artifacts = {}
    for pattern in PATTERNS:
        path = dataset / pattern.format(frame)
        if path.stat().st_size == 0:
            raise ValueError(f'Empty output: {path}')
        if path.suffix == '.json':
            json.loads(path.read_text())
        artifacts[path.name] = digest(path)
    atomic_json(dataset / f'checkpoint_{frame:04d}.json',
                dict(version=1, frame_id=frame, artifacts=artifacts))
