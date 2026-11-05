"""Prepare source-bound inputs for a fresh G2-16 native target-frame notebook."""
import argparse
import csv
import os
from pathlib import Path

from handoff import digest, install, load_json
from native_target_binding import inputs
from pilot_assets import current_assets


def prepare(record, runtime, assets, output):
    """Resolve current releases and preserve the retained-run sizing provenance."""
    record, runtime, output = (Path(path).resolve() for path in (record, runtime, output))
    if output.exists():
        raise FileExistsError(f'Target binding preparation requires a fresh attempt: {output}')
    assets = Path(assets).resolve()
    published = current_assets(assets, ['jwst_inspect_scene'])['assets']
    if not all(row['admitted'] for row in published.values()):
        raise ValueError('The scene loaded by the native probe failed its inventory check')
    with (assets/'CURRENT.csv').open() as stream:
        index = list(csv.DictReader(stream))
    for name in ('solar_system_observatory', 'frame_reference'):
        matches = [row for row in index if row['group'] == 'digital_twin' and row['deliverable'] == name]
        if len(matches) != 1:
            raise ValueError(f'Current metadata publication is ambiguous: {name}')
        pin = Path(matches[0]['pin_path']).resolve(strict=True)
        if Path(matches[0]['read_path']).resolve(strict=True) != pin:
            raise ValueError('Current metadata publication pointer differs')
        publication = load_json(pin/'PUBLICATION.json')
        if publication['candidate'] or digest(pin/'PUBLICATION_MANIFEST.csv') != publication['manifest_sha256']:
            raise ValueError('Metadata publication manifest identity differs')
        with (pin/'PUBLICATION_MANIFEST.csv').open() as stream:
            members = {row['path'] for row in csv.DictReader(stream)}
        unlisted = [str(path.relative_to(pin)) for path in sorted(pin.rglob('*')) if path.is_file() and str(path.relative_to(pin)) not in members | {'PUBLICATION.json', 'PUBLICATION_MANIFEST.csv'}]
        published[name] = {'root': str(pin), 'manifest_sha256': publication['manifest_sha256'], 'scope': 'Selected immutable metadata members only; no source import, USD composition or whole-publication admission.', 'whole_publication_admitted': False, 'unlisted_files': unlisted}
        print(f'Target metadata source={pin} unlisted_files={len(unlisted)} scope=selected_members_only', flush=True)
    selection = {'jwst_inspect_scene': ['jwst_inspect_scene_v2.usda', 'coordinate_frames.md'],
                 'solar_system_observatory': ['package/data/calibration/mission_frames_jwst.json', 'package/src/dtlib/flightstate.py'],
                 'frame_reference': ['interface/frame_graph.json']}
    sources = {name: {'root': row['root'], 'current': str(assets/'digital_twin'/name/'current'), 'manifest_sha256': row['manifest_sha256'], 'members': {member: digest(Path(row['root'])/member) for member in selection[name]}} for name,row in published.items()}
    prior = record/'native_guard_attempt/configuration/sizing.json'
    prior_plan = record/'native_guard_attempt/configuration/plan.json'
    config = {'schema': 'g2_target_binding_inputs_v1', 'record': str(record), 'record_receipt_sha256': digest(record/'retention_receipt.json'), 'native_relative': 'native_guard_attempt/run/native', 'runtime': str(runtime), 'published': sources, 'calibration': str(Path(published['solar_system_observatory']['root'])/selection['solar_system_observatory'][0]), 'frame_graph': str(Path(published['frame_reference']['root'])/selection['frame_reference'][0]), 'device_uuid': load_json(prior)['device_uuid']}
    config['limits'] = {'position': float(os.environ.get('G2_TARGET_POSITION_ATOL_M', '1e-6')), 'rotation': float(os.environ.get('G2_TARGET_ROTATION_ATOL', '1e-6'))}
    config['runtime_receipt_sha256'] = digest(runtime/'dependency.json')
    config['implementation'] = {name: digest(Path(__file__).with_name(name)) for name in ('native_target_binding.py', 'native_target_binding_entry.py', 'prepare_target_binding.py', 'frame_transforms.py', 'group3_capture.py', 'handoff.py', 'native_projection_telemetry.py')}
    rows, _, _ = inputs(config)
    output.mkdir(parents=True)
    install(output/'configuration.json', config)
    install(output/'publication_audit.json', published)
    plan = load_json(prior_plan)
    install(output/'sizing.json', {'kind': 'short_native_frame_diagnostic', 'scope': 'One actual scene mount; complete retained camera batch; no image generation or inference.', 'source_identity': {name: digest(Path(__file__).with_name(name)) for name in ('native_target_binding.py', 'native_target_binding_entry.py', 'prepare_target_binding.py')}, 'device_uuid': config['device_uuid'], 'gres': load_json(prior)['gres'], 'gpu_processes': {'value': 1, 'source': 'protocol', 'evidence': 'One native USD scene owner; geometry converts the complete capture batch in parallel.'}, 'capture_batch': {'value': len(rows), 'source': 'derived', 'evidence': str(output/'configuration.json')}, 'vram_upper_bound_mib': {'value': plan['per_worker_vram_mib']['value'], 'source': f'prior_probe:{prior_plan}', 'evidence': 'Conservative measured full scene/render/model allocation; this shorter transform-only code path is measured by the present probe, not claimed identical to the prior workload.'}, 'prior_allocation': {'path': str(prior_plan), 'sha256': digest(prior_plan)}, 'expected_duration_basis': 'Prior native two-arm diagnostic completed within minutes; this run mounts that scene once and batches all coordinate conversions. It is not a long flight.'})
    print(f'Target binding prepared captures={len(rows)} config={output / "configuration.json"} sizing={output / "sizing.json"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.record, args.runtime, args.assets, args.output)
