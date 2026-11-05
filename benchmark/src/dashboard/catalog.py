"""Index saved image counterparts without reading their pixels."""
import csv
from PIL import Image
from pathlib import Path
from .config import contained, digest, read_json
from .mask_mapping import gt_mapping_pin, integer_labels, validate_map_schema
from .splits import access

def records(dataset, root):
    if dataset['format'] == 'triplet_csv':
        index = contained(root / dataset.get('index', 'frames.csv'), [root])
        with index.open(newline='') as stream:
            for row in csv.DictReader(stream):
                yield str(row['frame_id']), {'raster': row.get('raster_display'), 'rt': row.get('rt'), 'pt': row.get('pt')}
    elif dataset['format'] == 'factory':
        identities = set()
        for prefix in ('rgb_rt_', 'rgb_pt_', 'semantic_segmentation_'):
            identities.update(path.stem.removeprefix(prefix) for path in root.glob(prefix+'*.png'))
        for frame in sorted(identities):
            yield frame, {'rt': f'rgb_rt_{frame}.png', 'pt': f'rgb_pt_{frame}.png', 'gt': f'semantic_segmentation_{frame}.png'}
    elif dataset['format'] == 'flight':
        for path in sorted(root.glob('step_*/frame.json')):
            yield path.parent.name, {slot: str(path.parent.relative_to(root) / name) for slot, name in {
                'rt': 'rgb_rt.png', 'pt': 'rgb_pt.png', 'gt': 'component_ids.png'}.items()}

def load_catalog(config, registries):
    items, summaries, errors = {}, [], []
    for dataset in config['datasets']:
        summary = {key: dataset.get(key) for key in ('id', 'label', 'format', 'scope', 'registry', 'family_id', 'prior_use', 'prior_use_evidence', 'policy', 'flight_id', 'split_file', 'split_sha256')}
        summary.update(frames=0, visible=0, missing=0, unassigned=0)
        try:
            root = contained(dataset['root'], config['data_roots'])
            if not root.is_dir():
                raise ValueError('Dataset directory is missing')
            splits, split_sha = {}, None
            if dataset.get('split_file'):
                path = contained(dataset['split_file'], config['data_roots'])
                split_sha = digest(path)
                if split_sha != dataset['split_sha256']:
                    raise ValueError('Split file hash mismatch')
                splits = read_json(path)
                if not isinstance(splits, dict):
                    raise ValueError('Legacy split file must map frame IDs to roles')
            if dataset.get('policy_manifest'):
                path = contained(dataset['policy_manifest'], config['data_roots'])
                if digest(path) != dataset['policy_manifest_sha256']:
                    raise ValueError('Policy manifest hash mismatch')
                allowed, _, _, _ = access(dataset, registries)
                if allowed:
                    record = read_json(path)
                    dataset = dict(dataset, policy={key: record.get(key) for key in ('config', 'mission', 'runtime', 'arguments')})
                    dataset['policy']['evidence_sha256'] = dataset['policy_manifest_sha256']
                    summary['policy'] = dataset['policy']
            raster = {}
            raster_source = dataset.get('raster_source')
            if raster_source:
                raster_root = contained(raster_source['root'], config['data_roots'])
                for key in ('index', 'display_contract', 'pairing_receipt'):
                    path = contained(raster_source[key], config['data_roots'])
                    if digest(path) != raster_source[key + '_sha256']:
                        raise ValueError(f'Raster {key} hash mismatch')
                pairing = read_json(raster_source['pairing_receipt'])
                if pairing.get('status') != 'matched' or Path(pairing.get('selected_root', '')).resolve() != root or pairing.get('index_sha256') != raster_source['index_sha256'] or Path(pairing.get('raster_root', '')).resolve() != raster_root:
                    raise ValueError('Raster pairing receipt does not bind this dataset root')
                with Path(raster_source['index']).open(newline='') as stream:
                    for row in csv.DictReader(stream):
                        frame_key = str(int(row['frame_index']))
                        if frame_key in raster:
                            raise ValueError('Duplicate Raster frame index')
                        raster[frame_key] = contained(raster_root / (row['archive_member_prefix'] + 'HdrColor.npy'), [raster_root])
                if set(raster) != set(map(str, pairing['frame_ids'])):
                    raise ValueError('Raster index does not match verified counterpart receipt')
            predictions = {}
            if dataset.get('prediction_index'):
                path = contained(dataset['prediction_index'], config['data_roots'])
                if digest(path) != dataset['prediction_sha256']:
                    raise ValueError('Prediction index hash mismatch')
                predictions = read_json(path)
                if not isinstance(predictions, dict):
                    raise ValueError('Prediction index must map capture IDs to image slots')
            canonical = list(records(dataset, root))
            if set(dataset.get('gt_class_mapping_sha256_by_frame', {})) - {frame for frame, _ in canonical}:
                raise ValueError('GT class-map pins reference unknown capture')
            native_paths = {contained(root / value, [root]) for _, row in canonical for value in row.values() if value}
            for frame_key, prediction_slots in predictions.items():
                if not isinstance(prediction_slots, dict) or set(prediction_slots) - {'prediction_rt','prediction_pt','prediction_raster'}:
                    raise ValueError('Prediction index may contain prediction slots only')
                for slot, binding in prediction_slots.items():
                    if not isinstance(binding, dict) or set(binding) != {'path','frame','renderer','sha256'}:
                        raise ValueError('Prediction requires path, frame, renderer and sha256 binding')
                    if binding['frame'] != frame_key or binding['renderer'] != slot.removeprefix('prediction_'):
                        raise ValueError('Prediction frame/renderer identity mismatch')
                    path = contained(root / binding['path'], [root])
                    expected = root / f'{slot}_{frame_key}.png'
                    if path != expected or path in native_paths or any(path.exists() and q.exists() and path.samefile(q) for q in native_paths):
                        raise ValueError('Prediction alias crosses canonical image identity')
                    if digest(path) != binding['sha256']:
                        raise ValueError('Prediction asset hash mismatch')
            if set(predictions) - {frame for frame, _ in canonical}:
                raise ValueError('Prediction index references unknown capture')
            seen = set()
            for frame, slots in canonical:
                if frame in seen:
                    raise ValueError(f'Duplicate capture identity: {frame}')
                seen.add(frame)
                split_role = splits.get(frame)
                if split_role is not None and split_role not in ('train', 'val', 'validation', 'test', 'final_hidden', 'quarantine', 'roman_quarantine'):
                    raise ValueError(f'Missing or invalid split membership for {frame}')
                permitted, reason, role, family = access(dataset, registries, split_role)
                if dataset.get('split_file') and split_role is None:
                    permitted, reason = False, 'Capture missing from selected split manifest; membership remains unknown'
                    summary['unassigned'] += 1
                slots.update({slot: binding['path'] for slot, binding in predictions.get(frame, {}).items()})
                if set(slots) - {'rt', 'pt', 'raster', 'gt', 'prediction_rt', 'prediction_pt', 'prediction_raster'}:
                    raise ValueError('Unknown image slot')
                assets, missing = {}, []
                if permitted:
                    for slot, relative in slots.items():
                        if not relative:
                            continue
                        path = contained(root / relative, [root])
                        if path.suffix.lower() != '.png':
                            raise ValueError('Image slots must reference PNG files')
                        if path.is_file():
                            assets[slot] = path
                        else:
                            missing.append(slot)
                raster_path = raster.get(str(int(frame))) if raster and frame.isdigit() else None
                if permitted and raster_source:
                    if raster_path and raster_path.is_file():
                        assets['raster'] = raster_path
                    else:
                        missing.append('raster')
                dimensions = {}
                if permitted:
                    for slot, path in assets.items():
                        if path.suffix == '.png':
                            with Image.open(path) as image: dimensions[slot] = list(image.size)
                        elif path.suffix == '.npy':
                            import numpy as np
                            array=np.load(path,mmap_mode='r',allow_pickle=False)
                            if array.ndim!=3 or array.shape[2]!=4:raise ValueError('Invalid raw Raster array shape')
                            dimensions[slot]=[array.shape[1],array.shape[0]]
                    if len({tuple(value) for slot,value in dimensions.items() if slot in ('rt','pt','raster')}) > 1:
                        raise ValueError(f'Renderer dimensions disagree for capture {frame}')
                ident = f"{dataset['id']}:{frame}"
                mapping_pin = gt_mapping_pin(dataset,frame)
                public = {'id': ident, 'dataset': dataset['id'], 'frame': frame, 'role': role,
                    'protected': not permitted, 'access_reason': reason, 'slots': list(assets), 'missing': missing,
                    'flight': dataset.get('flight_id'), 'family_id': family['family_id'] if family else dataset.get('family_id'),
                    'component_id': family['component_id'] if family else None, 'prior_use': dataset.get('prior_use', 'unknown'),
                    'prior_use_evidence': dataset.get('prior_use_evidence'), 'registry': dataset.get('registry'),
                    'split_sha256': split_sha, 'split_source': dataset.get('split_file'), 'policy': dataset.get('policy', {}),
                    'comparison_status': 'dimensions_checked_identity_unverified' if 'rt' in dimensions and 'pt' in dimensions else 'incomplete_or_unverified',
                    'dimensions': dimensions, 'overlay_status': 'class-map verification required',
                    'prediction_class_mapping_sha256': dataset.get('prediction_class_mapping_sha256'),
                    'gt_class_mapping_sha256': mapping_pin,
                    'raster_display': {'source': 'PR223 raw HDR', 'transform': 'fixed log1p then sRGB; qualitative display only', 'index_sha256': raster_source['index_sha256'], 'display_contract_sha256': raster_source['display_contract_sha256'], 'pairing_receipt_sha256': raster_source['pairing_receipt_sha256']} if raster_source else None}
                mapping = root / f'segmentation_classes_{frame}.json' if dataset['format'] == 'factory' else (root/frame/'component_labels.json' if dataset['format']=='flight' else None)
                if permitted and mapping: mapping=contained(mapping,[root])
                public['allowed_overlays'] = []
                if permitted and mapping and mapping.is_file() and 'gt' in assets:
                    with Image.open(assets['gt']) as mask:
                        if dataset['format']=='flight' and mask.mode not in ('L','I','I;16','P'):
                            raise ValueError('Native flight GT requires integer component IDs')
                        legacy_color = mask.mode in ('RGB','RGBA') and 'gt_class_mapping_sha256' not in dataset and 'gt_class_mapping_sha256_by_frame' not in dataset
                        if legacy_color or (mapping_pin and digest(mapping) == mapping_pin):
                            if mask.mode in ('RGB','RGBA'):
                                validate_map_schema(read_json(mapping),dataset['format'])
                            else:
                                integer_labels(read_json(mapping),mapping,frame,mask.size,dataset['format'])
                            public['allowed_overlays'].append('gt')
                    if mapping_pin == digest(mapping) == dataset.get('prediction_class_mapping_sha256'):
                        public['allowed_overlays'].extend(slot for slot in assets if slot.startswith('prediction_'))
                items[ident] = {'public': public, 'assets': assets, 'mapping': mapping, 'mapping_pin': mapping_pin, 'source_identity': (str(root), str(int(frame)) if frame.isdigit() else frame), 'raster_source': raster_source, 'prediction_bindings': predictions.get(frame, {})}
                summary['frames'] += 1
                summary['visible'] += int(permitted)
                summary['missing'] += len(missing)
            summary['withheld'] = summary['frames'] - summary['visible']
            summary['warning'] = 'No registered family binding; prior use and flight independence require evidence' if not dataset.get('registry') else None
        except (OSError, ValueError, KeyError, TypeError) as error:
            # Discard partial indexes when a dataset fails validation.
            items = {key: item for key, item in items.items() if item['public']['dataset'] != dataset['id']}
            summary.update(frames=0, visible=0, missing=0, error=str(error))
            errors.append(f"{dataset['id']}: {error}")
        summaries.append(summary)
    return items, summaries, errors
