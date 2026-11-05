"""Retain every damaged view and audit recorded counterpart metadata without decoding RGB."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'validation'))
from g2_retained_delivery_verify import Resolver, csv_rows, digest, load, member, relative
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'generation'))
from run_roots import refusal


def write(path, value):
    temporary = Path(path).with_suffix('.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def stamp(value):
    if set(value) != {'sec', 'nanosec'} or any(type(v) is not int for v in value.values()):
        raise ValueError('Camera clock must use integer seconds and nanoseconds')
    return value['sec']*10**9+value['nanosec']


def context(configuration):
    """Resolve only manifest-bound sealed members and explicitly declared copied metadata."""
    roots = {key: Path(value).resolve() for key, value in configuration['roots'].items()}
    control = roots['new_supplement']/'request_proof'
    if digest(member(control, 'manifest.json')) != configuration['request_manifest_sha256']:
        raise ValueError('Sealed request manifest differs from its supplied digest')
    manifest = load(control/'manifest.json')
    for name, value in manifest.items():
        path = member(control, name)
        if digest(path) != value['sha256'] or path.stat().st_size != value['bytes']:
            raise ValueError(f'Sealed request control changed: {name}')
    request = load(control/'delivery_request.json')
    index = load(control/'measurement-inputs.json')
    resolver = Resolver(index, csv_rows(control/'original-path-mapping.csv'), roots,
                        request['retention_dependencies']['g2_16_existing_seals'])
    return resolver, index


def prepare(request, manifest_sha256, original_root, supplement_root, output, *, retain_metadata=False):
    """Freeze complete view metadata, explicitly copying missing sidecars into new working storage."""
    output = Path(output).resolve()
    roots = {'original_dependency': str(Path(original_root).resolve()), 'new_supplement': str(Path(supplement_root).resolve())}
    if Path(request).resolve() != Path(roots['new_supplement'])/'request_proof/delivery_request.json':
        raise ValueError('Request must belong to the supplied sealed supplement')
    if output.exists() or refusal(output) or any(output.is_relative_to(root) or Path(root).is_relative_to(output) for root in roots.values()):
        raise ValueError('Pairing preparation requires a new separate working directory')
    config = {'schema': 'g2_damage_pairing_inputs_v1', 'roots': roots, 'request_manifest_sha256': manifest_sha256,
              'retain_missing_metadata': retain_metadata, 'sources': {}, 'supplemental_metadata': {}, 'missing_metadata': []}
    resolver, index = context(config)
    geometry = load(resolver.file(index['geometry_manifest']))
    review = resolver.document(geometry['review'])
    review_root = Path(geometry['review']['path']).parent
    review_manifest = load(resolver.at(review_root, 'manifest.json'))
    output.mkdir(parents=True)
    (output/'metadata').mkdir()
    started = time.monotonic()
    def bind(original, producer_root):
        original = str(original)
        if original in resolver.locations:
            resolver.file(original)
            return {'origin': 'sealed_inventory', 'original_path': original, **resolver.locations[original]}
        if original in config['supplemental_metadata']:
            return config['supplemental_metadata'][original]
        if not retain_metadata:
            config['missing_metadata'].append(original)
            return None
        source = Path(original)
        if source.suffix != '.json' or not source.is_relative_to(producer_root) or source.is_symlink():
            raise ValueError(f'Supplemental source is not an explicit contained JSON sidecar: {source}')
        if not source.is_file():
            config['missing_metadata'].append(original)
            return None
        source_ref = ref(source)
        target = output/'metadata'/(source_ref['sha256']+'.json')
        if not target.exists():
            temporary = target.with_suffix('.tmp')
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        if ref(source) != source_ref or digest(target) != source_ref['sha256']:
            raise ValueError(f'Supplemental source changed during copying: {source}')
        result = {**source_ref, 'original_path': original, 'relative_path': str(target.relative_to(output)),
                  'origin': 'new_metadata_snapshot', 'included_in_original_seal': False}
        config['supplemental_metadata'][original] = result
        return result
    catalog = []
    conditions = {}
    streams = {(row['case'], row['role']): row for row in index['event_streams']}
    for case in tqdm(review['conditions'], desc='Bind complete camera metadata'):
        flight = load(resolver.at(review_root, case['flight_report'], case['flight_report_sha256']))
        conditions[case['case']] = flight['condition']
        producer_root = Path(case['new_temporal_receipt']['path']).parents[1]
        for role in case['roles']:
            name = role['role']
            stream = streams[(case['case'], name)]
            episode = resolver.document(stream['episode'])
            portable_root = Path(stream['episode']['path']).parents[2]
            episode_name = f'{case["case"]}/temporal/{name}/episode.json'
            if stream['episode']['sha256'] != review_manifest[episode_name]['sha256']:
                raise ValueError('Portable episode differs from the original reviewed episode')
            native = producer_root/'native'/name
            setting_refs = {key: bind(native/filename, producer_root) for key, filename in
                            (('renderer', 'condition.json'), ('mount', 'frame-binding.json'))}
            rows = []
            for packet in episode['packets']:
                channel = packet['temporal']['channels']['camera_rgb']
                if channel['valid'] is not True:
                    continue
                image_relative = relative(packet['camera_observation']['image_asset_ref'])
                checksum = episode['assets'][str(image_relative)]
                image_path = resolver.at(portable_root, str(image_relative), checksum)
                raw_image = producer_root/image_relative
                metadata = {key: bind(raw_image.parent/(key+'.json'), producer_root) for key in ('frame', 'source', 'receipt')}
                rows.append({'step': packet['temporal']['step_index'], 'acquisition_ns': stamp(channel['acquisition_time']),
                             'arrival_ns': stamp(channel['arrival_time']), 'decision_ns': stamp(packet['temporal']['decision_time']),
                             'max_age_ns': channel['max_age_ns'], 'clock': packet['temporal']['clock'],
                             'image': {'original_path': str(portable_root/image_relative), 'sha256': checksum, 'bytes': image_path.stat().st_size},
                             'renderer': episode['lineage']['renderer'], 'metadata': metadata})
            if len({row['step'] for row in rows}) != len(rows):
                raise ValueError('Delivered camera decisions contain duplicate identities')
            catalog.append({'case': case['case'], 'role': name, 'episode': stream['episode'], 'lineage': episode['lineage'],
                            'decisions': len(episode['packets']), 'settings': setting_refs, 'views': rows})
            print(f'Pairing metadata bound case={case["case"]} role={name} decisions={len(episode["packets"])} delivered={len(rows)}', flush=True)
    config.update({'geometry_manifest': index['geometry_manifest'], 'geometry_frames': geometry['frames'], 'conditions': conditions,
                   'streams': catalog, 'scope': 'All delivered damaged views; recorded metadata compatibility only; no image decoding, visibility or inference admission',
                   'comparison_rule': 'Same role and causal decision; damage disabled and every other factor equal; exact recorded camera, source, renderer and acquisition metadata',
                   'elapsed_s': time.monotonic()-started})
    repo = Path(__file__).resolve().parents[3]
    for source in (Path(__file__), repo/'benchmark/src/validation/g2_retained_delivery_verify.py', repo/'benchmark/src/generation/run_roots.py'):
        config['sources'][str(source)] = ref(source)
    config['missing_metadata'] = sorted(set(config['missing_metadata']))
    resolver.unchanged()
    write(output/'inputs.json', config)
    write(output/'manifest.json', {'inputs.json': ref(output/'inputs.json')})
    print(f'Pairing preparation complete damaged_views={len(geometry["frames"])} copied_metadata={len(config["supplemental_metadata"])} missing_metadata={len(config["missing_metadata"])} output={output}', flush=True)
    return config


def audit(inputs, output):
    """Compare every declared damaged view while preserving unavailable or incompatible counterparts."""
    inputs, output = Path(inputs).resolve(), Path(output).resolve()
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Pairing audit requires a real scheduled metadata allocation')
    if output.exists() or refusal(output) or output.is_relative_to(inputs.parent) or inputs.is_relative_to(output):
        raise ValueError('Pairing audit requires a new output separate from frozen inputs')
    config = load(inputs)
    if ref(inputs) != load(inputs.parent/'manifest.json')['inputs.json']:
        raise ValueError('Frozen pairing inputs differ from their manifest')
    for source in config['sources'].values():
        if ref(source['path']) != source:
            raise ValueError('Pairing source changed after preparation')
    resolver, _ = context(config)
    def document(value):
        if value is None:
            return None
        if value['origin'] == 'sealed_inventory':
            return load(resolver.file(value['original_path'], value['sha256'], value['bytes']))
        path = member(inputs.parent, value['relative_path'])
        resolver.check(path, value['sha256'], value['bytes'])
        return load(path)
    def camera(row):
        image_path = resolver.file(row['image']['original_path'], row['image']['sha256'], row['image']['bytes'])
        with image_path.open('rb') as stream:
            header = stream.read(24)
        if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
            raise ValueError('Delivered RGB lacks its PNG dimension header')
        return {**row, **{key: document(value) for key, value in row['metadata'].items()},
                'resolution': list(struct.unpack('>II', header[16:24]))}
    output.mkdir(parents=True)
    started = time.monotonic()
    streams = {(row['case'], row['role']): row for row in config['streams']}
    cameras = {key: {row['step']: camera(row) for row in stream['views']} for key, stream in streams.items()}
    settings = {key: {name: document(value) for name, value in row['settings'].items()} for key, row in streams.items()}
    rows = []
    expected = {(f['case'], f['role'], f['step']) for f in config['geometry_frames']}
    actual = {(case, role, step) for (case, role), views in cameras.items() if config['conditions'][case]['factors']['damage'] for step in views}
    if actual != expected or len(expected) != len(config['geometry_frames']):
        raise ValueError('Pairing census differs from the complete geometry view census')
    for geometry in tqdm(config['geometry_frames'], desc='Compare every damaged view'):
        case, role, step = (geometry[key] for key in ('case', 'role', 'step'))
        condition = config['conditions'][case]
        matches = [key for key, value in config['conditions'].items() if value['factors'].get('damage') is False
                   and {k: v for k, v in value['factors'].items() if k != 'damage'} == {k: v for k, v in condition['factors'].items() if k != 'damage'}]
        d = cameras[(case, role)][step]
        if d['image']['sha256'] != geometry['image']['sha256'] or d['metadata']['frame'] is None or d['metadata']['frame']['sha256'] != geometry['frame']['sha256'] or any(d[key] != geometry[key] for key in ('acquisition_ns', 'arrival_ns', 'decision_ns')):
            raise ValueError('Damaged view differs from its original complete geometry binding')
        checks, differences = {}, {}
        counterpart = matches[0] if len(matches) == 1 else None
        h = cameras.get((counterpart, role), {}).get(step)
        result = {'case': case, 'role': role, 'step': step, 'counterpart_case': counterpart, 'damaged_image': d['image'],
                  'healthy_image': h['image'] if h else None, 'checks': checks, 'differences': differences,
                  'observable_ns': None, 'surface_visibility_measured': False, 'gpu_analysis_admitted': False,
                  'metadata_snapshot_supplemented': bool(config['supplemental_metadata'])}
        def check(name, left, right):
            checks[name] = left is not None and right is not None and left == right
            if not checks[name]:
                differences[name] = {'damaged': left, 'healthy': right}
        if len(matches) != 1:
            result['status'] = 'counterpart_condition_unavailable_or_ambiguous'
        elif h is None:
            result['status'] = 'counterpart_delivered_view_unavailable'
        else:
            control = config['conditions'][counterpart]
            for field in ('cohort', 'family_id', 'plan_sha256', 'registry_sha256', 'split', 'identity'):
                check('condition.'+field, condition.get(field), control.get(field))
            for field in ('acquisition_ns', 'arrival_ns', 'decision_ns', 'max_age_ns', 'clock', 'renderer', 'resolution'):
                check(field, d.get(field), h.get(field))
            for name in ('renderer', 'mount'):
                check('settings.'+name, settings[(case, role)][name], settings[(counterpart, role)][name])
            for name in ('frame', 'source', 'receipt'):
                checks[name+'_present'] = d[name] is not None and h[name] is not None
            if checks['frame_present']:
                for name in ('camera_world_transform_gt', 'camera_calibration', 'camera_in_body_transform', 'camera_pose_source', 'capture_backend',
                             'coordinate_frame', 'quaternion_order', 'units', 'source_camera_prim', 'factory_sha256', 'seed', 'dt_s', 'control_step', 'scene', 'phase'):
                    check('frame.'+name, d['frame'].get(name), h['frame'].get(name))
            if checks['source_present']:
                check('source_identity', d['source'], h['source'])
            for label, view, state in (('damaged', d, condition), ('healthy', h, control)):
                checks[label+'_causal_camera'] = 0 <= view['acquisition_ns'] <= view['arrival_ns'] <= view['decision_ns'] and view['decision_ns']-view['acquisition_ns'] <= view['max_age_ns']
                if view['frame'] is not None and view['source'] is not None and view['receipt'] is not None:
                    receipt = view['receipt']
                    checks[label+'_source_bound'] = view['source'] == state['identity']['runtime']
                    checks[label+'_frame_bound'] = receipt['restricted_frame']['sha256'] == view['metadata']['frame']['sha256']
                    checks[label+'_source_receipt_bound'] = receipt['source']['sha256'] == view['metadata']['source']['sha256']
                    checks[label+'_image_bound'] = any(item['sha256'] == view['image']['sha256'] for item in receipt['images'].values())
                    checks[label+'_capture_frozen'] = view['frame'].get('freeze_check') == 'passed'
            result['status'] = 'recorded_metadata_compatible' if all(checks.values()) else 'recorded_metadata_unavailable_or_different'
        result['metadata_compatible'] = result['status'] == 'recorded_metadata_compatible'
        result['pending'] = ['per-acquisition target mount verification', 'original effective live-image calibration',
                             'complete effective renderer settings', 'depth and instance surface correspondence', 'paired image statistics']
        rows.append(result)
    resolver.unchanged()
    write(output/'pairs.json', {'schema': 'g2_damage_pairing_rows_v1', 'rows': rows})
    fields = ('case', 'role', 'step', 'counterpart_case', 'status', 'metadata_compatible', 'checks', 'differences', 'damaged_image', 'healthy_image')
    temporary = output/'pairs.csv.tmp'
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], sort_keys=True) if isinstance(row[key], (dict, list)) else row[key] for key in fields})
    temporary.replace(output/'pairs.csv')
    result = {'schema': 'g2_damage_pairing_receipt_v1', 'job': os.environ['SLURM_JOB_ID'], 'inputs': ref(inputs),
              'rows': len(rows), 'status_counts': dict(Counter(row['status'] for row in rows)), 'complete_damaged_view_census': True,
              'stream_census': [{key: row[key] for key in ('case', 'role', 'decisions')} | {'delivered_views': len(row['views'])} for row in config['streams']],
              'supplemental_metadata_files': len(config['supplemental_metadata']), 'supplemental_metadata_bytes': sum(row['bytes'] for row in config['supplemental_metadata'].values()),
              'retained_inputs_unchanged': True, 'runtime_private_producer_fallback': False, 'image_buffers_decoded': False,
              'visibility_measured': False, 'scientific_acceptance': False, 'gpu_analysis_admitted': False,
              'files': {name: ref(output/name) for name in ('pairs.json', 'pairs.csv')}, 'elapsed_s': time.monotonic()-started,
              'scope': 'Complete recorded-metadata pairing only; new supplemental sidecars do not retroactively enlarge sealed historical proof'}
    write(output/'receipt.json', result)
    print(f'Pairing audit complete job={result["job"]} rows={len(rows)} statuses={result["status_counts"]} output={output} elapsed_s={result["elapsed_s"]}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    for name in ('request', 'manifest-sha256', 'original-root', 'supplement-root', 'output'):
        prep.add_argument('--'+name, required=True)
    prep.add_argument('--retain-metadata', action='store_true')
    run = sub.add_parser('audit')
    run.add_argument('--inputs', required=True)
    run.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    (prepare if command == 'prepare' else audit)(**args)
