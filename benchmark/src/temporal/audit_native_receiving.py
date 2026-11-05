"""Exercise receiving mappings and truth journaling on the full retained native sequence."""
import argparse
import csv
import os
from pathlib import Path
import time

from audit_group1 import checked, retained_path
from camera_events import reference
from handoff import digest, install, load_json
from mission_events import MissionRecorder, mission_ns
from receiving import ReceivingMap


def audit(config_path, output):
    started = time.perf_counter()
    config = load_json(config_path)
    source = Path(config['publication_root']).resolve()
    with checked(source, config['publication_manifest']).open() as stream:
        members = {row['path']: row for row in csv.DictReader(stream)}
    sequence = load_json(checked(source, config['sequence']))
    if sequence['status'] != 'completed' or not sequence['frames']:
        raise ValueError('A complete retained sequence is required')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'sources').mkdir(exist_ok=True)
    receiving = ReceivingMap()
    identity = {'source': config, 'receiving': receiving.identity, 'implementation_sha256': digest(__file__),
                'recorder_sha256': digest(Path(__file__).with_name('mission_events.py'))}
    install(output / 'identity.json', identity)
    clock = {'domain': 'simulation', 'epoch': f'TDB J2000 seconds {float(sequence["initial_et"]).hex()}',
             'reset_id': sequence['id']}
    channels = {'version': 'g2_18_channel_registry_v1', 'channels': {}}
    heartbeat = float(os.environ.get('G2_H05_AUDIT_HEARTBEAT_S', '10'))
    if heartbeat <= 0:
        raise ValueError('Audit heartbeat must be positive')
    last_print = started
    mappings = {}
    print(f'Receiving audit start frames={len(sequence["frames"])} output={output} image_or_array_processing={False}', flush=True)
    with MissionRecorder(output / 'mission', root=output, clock=clock, identity=identity,
                         channels=channels, target_enabled=False) as recorder:
        for index, frame in enumerate(sequence['frames']):
            path = retained_path(source, frame['state'], members)
            metadata = load_json(path)
            if metadata['sequence']['id'] != sequence['id'] or metadata['sequence']['index'] != frame['index']:
                raise ValueError('Native sequence identity changed')
            mapping = receiving.capture(metadata, camera_path=sequence['camera_path'], session=sequence['session'])
            prior = mappings.setdefault(mapping['camera_id'], mapping)
            if mapping != prior:
                raise ValueError('Receiving mapping changed within the archived sequence')
            evidence = {'path': str(path), 'sha256': digest(path), 'classification': 'restricted_native_truth'}
            pointer = output / 'sources' / f'{index}.json'
            install(pointer, {'source': evidence, 'camera_mapping': mapping, 'acquisition_tdb_et_s': metadata['snapshot']['et']})
            recorder.record('truth', mission_ns(metadata['snapshot']['et'], sequence['initial_et']),
                            {'capture': evidence, 'camera_id': mapping['camera_id']}, reference(pointer, output), sequence=index)
            if time.perf_counter() - last_print >= heartbeat:
                print(f'Receiving audit progress frames={index + 1}/{len(sequence["frames"])} elapsed_s={time.perf_counter() - started}', flush=True)
                last_print = time.perf_counter()
        receipt = recorder.finish()
    result = {'schema': 'g2_native_receiving_audit_v1', 'frames': len(sequence['frames']), 'mappings': mappings,
              'mission_receipt': receipt, 'missing_arrivals': len(sequence['frames']),
              'missing_readiness': len(sequence['frames']), 'measured_telemetry_channels': len(channels['channels']),
              'native_executed': False, 'pilot_accepted': False, 'operational_ready': False,
              'scope': 'Real retained camera declarations and truth-journal replay; no fabricated camera delivery, model prediction, telemetry or controller execution'}
    install(output / 'result.json', result)
    print(f'Receiving audit finished frames={result["frames"]} elapsed_s={time.perf_counter() - started} result={output / "result.json"}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[2] / 'configs/g2_h05_source.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.config, args.output)
