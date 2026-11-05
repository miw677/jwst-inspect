"""Inventory the complete published mounted-camera sequence without inventing arrivals."""
import argparse
import csv
from decimal import Decimal
import os
from pathlib import Path
import tempfile
import time

from handoff import digest, install, load_json
from dynamics_reference import DEFAULT_CONFIG, audit_reference


def checked(root, reference):
    path = (root / reference['path']).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path) != reference['sha256']:
        raise ValueError(f'Publication source identity mismatch: {path}')
    return path


def retained_path(root, recorded, manifest):
    """Resolve the publication's documented evidence relocation and verify its index."""
    relative = Path(recorded).relative_to(root)
    path = root / 'evidence' / relative
    key = path.relative_to(root).as_posix()
    if key not in manifest:
        raise ValueError(f'Retained file is absent from publication manifest: {key}')
    checked(root, {'path': key, 'sha256': manifest[key]['sha256']})
    return path


def audit(config, output, dynamics_config=DEFAULT_CONFIG):
    started = time.perf_counter()
    root = Path(config['publication_root'])
    manifest_path = checked(root, config['publication_manifest'])
    with manifest_path.open() as stream:
        manifest = {row['path']: row for row in csv.DictReader(stream)}
    sequence_path = checked(root, config['sequence'])
    sequence = load_json(sequence_path)
    if sequence['schema'] != 'observatory-scientific-sequence-v1' or sequence['status'] != 'completed':
        raise ValueError('A completed scientific sequence is required')
    output.mkdir(parents=True, exist_ok=True)
    dynamics = audit_reference(dynamics_config)
    identity = {'config': config, 'implementation_sha256': digest(Path(__file__)),
                'dynamics_config_sha256': digest(dynamics_config),
                'dynamics_implementation_sha256': digest(Path(__file__).with_name('dynamics_reference.py'))}
    install(output / 'identity.json', identity)
    rows, previous, seen = [], None, set()
    heartbeat = float(os.environ.get('G2_H05_AUDIT_HEARTBEAT_S', '10'))
    if heartbeat <= 0:
        raise ValueError('G2_H05_AUDIT_HEARTBEAT_S must be positive')
    last_print = started
    print(f'Auditing publication={root} frames={len(sequence["frames"])} output={output}', flush=True)
    for frame in sequence['frames']:
        capture_path = retained_path(root, frame['manifest'], manifest)
        if digest(capture_path) != frame['manifest_sha256']:
            raise ValueError('Sequence/capture manifest digest mismatch')
        capture = load_json(capture_path)
        state_path = retained_path(root, frame['state'], manifest)
        state = load_json(state_path)
        if state['sequence']['id'] != sequence['id'] or state['sequence']['index'] != frame['index']:
            raise ValueError('Capture sequence identity mismatch')
        epoch = Decimal(str(frame['et']))
        physical_epoch = Decimal(str(state['truth']['world_packet']['epoch']['tdb_et_s']))
        if epoch != physical_epoch or epoch != Decimal(str(state['sequence']['requested_et'])):
            raise ValueError('Capture epoch differs from retained physical epoch')
        if frame['index'] in seen or previous is not None and epoch <= previous:
            raise ValueError('Sequence reuses a frame or regresses mission time')
        seen.add(frame['index'])
        candidates = [item for item in capture['files'] if Path(item['path']).name.startswith(config['rgb_prefix'])]
        if len(candidates) != 1:
            raise ValueError('Capture must contain exactly one declared RGB payload')
        rgb = candidates[0]
        rgb_key = (Path('evidence') / Path(rgb['path']).relative_to(root)).as_posix()
        if rgb_key not in manifest or manifest[rgb_key]['sha256'] != rgb['sha256'] or int(manifest[rgb_key]['bytes']) != rgb['bytes']:
            raise ValueError('RGB declaration differs from published byte manifest')
        shape = rgb['shape']
        if shape[:2] != list(reversed(sequence['capture_configuration']['resolution'])):
            raise ValueError('RGB shape differs from declared mounted-camera resolution')
        rows.append({'frame_index': frame['index'], 'acquisition_tdb_et_s': str(epoch),
                     'elapsed_ns': int((epoch - Decimal(str(sequence['initial_et']))) * 1_000_000_000),
                     'interval_ns': None if previous is None else int((epoch - previous) * 1_000_000_000),
                     'arrival_ns': None, 'ready_ns': None, 'camera_path': sequence['camera_path'],
                     'renderer': state['renderer']['mode'], 'rgb_path': str(root / rgb_key),
                     'rgb_sha256': rgb['sha256'], 'rgb_bytes': rgb['bytes'], 'rgb_shape': shape,
                     'state_path': str(state_path), 'state_sha256': digest(state_path),
                     'capture_path': str(capture_path), 'capture_sha256': frame['manifest_sha256'],
                     'source_job': state['identity']['scheduler_job_id'], 'rgb_status': state['channels']['rgb']})
        previous = epoch
        if time.perf_counter() - last_print >= heartbeat:
            print(f'H-05 source audit frames={len(rows)}/{len(sequence["frames"])} elapsed_s={time.perf_counter() - started}', flush=True)
            last_print = time.perf_counter()
    if not rows:
        raise ValueError('Publication contains no scientific captures')
    result = {'schema': 'g2_h05_source_audit_v1', 'source': config, 'source_sequence': sequence['id'],
              'dynamics_reference': {key: dynamics[key] for key in ('config_sha256', 'delivery_status', 'reference', 'reference_verified', 'receiver_dynamics_validated')},
              'capture_scope': 'Retained survey captures predate the repaired Inspector; current manifest identity does not recertify their physics, optics or timing.',
              'source_dynamics': sequence['encounter_identity'], 'frames': rows,
              'summary': {'frames': len(rows), 'missing_arrivals': len(rows), 'missing_readiness_events': len(rows),
                          'distinct_acquisition_epochs': len({row['acquisition_tdb_et_s'] for row in rows}),
                          'source_jobs': sorted({row['source_job'] for row in rows}),
                          'renderer_modes': sorted({row['renderer'] for row in rows})},
              'verification_scope': 'Every capture/state JSON hashed; RGB declarations matched to the publication manifest, payload hashes checked only on consumption.',
              'operational_ready': False, 'pilot_accepted': False,
              'remaining': ['sensor arrival and readiness events', 'calibrated imperfections and residuals',
                            'pre-enrolled causal families', 'healthy and independent fault controls',
                            'paired renderer histories', 'full executed notebook proof']}
    install(output / 'source_audit.json', result)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        index_path = Path(directory) / 'source_frames.csv'
        with index_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        destination = output / index_path.name
        if destination.exists():
            if digest(destination) != digest(index_path):
                raise ValueError('Source frame index changed during resume')
        else:
            os.link(index_path, destination)
    install(output / 'manifest.json', {'source_frames.csv': digest(output / 'source_frames.csv'),
                                       'source_audit.json': digest(output / 'source_audit.json'),
                                       'identity.json': digest(output / 'identity.json')})
    print(f'H-05 source audit complete frames={len(rows)} missing_arrivals={len(rows)} elapsed_s={time.perf_counter() - started} output={output}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dynamics-config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    audit(load_json(args.config), args.output, args.dynamics_config)


if __name__ == '__main__':
    main()
