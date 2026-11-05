"""Validate the nominal G1 dataset contract; not full temporal/sensor acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import jsonschema

SCHEMA = Path(__file__).resolve().parents[2] / 'interface/synthetic_schema_v2.json'

# Emitted in every sidecar and deliberately outside the class contract, so they are not
# unmatched names and must not be reported as such.
BACKGROUND_TOKENS = frozenset({'BACKGROUND', 'UNLABELLED'})

def validate(dataset, config, schema_path=SCHEMA, artifact_paths=None, original_dataset=None):
    dataset, config = Path(dataset), dict(config)
    schema = json.loads(Path(schema_path).read_text())
    jsonschema.Draft7Validator.check_schema(schema)
    failures = []
    expected = config['dataset_contract']
    artifact_paths = artifact_paths or {}
    contract_path = Path(artifact_paths.get('semantic_contract', expected['semantic_contract']))
    if hashlib.sha256(contract_path.read_bytes()).hexdigest() != expected['semantic_sha256']:
        failures.append('Semantic contract hash mismatch')
    if hashlib.sha256(Path(artifact_paths.get('source_scene', expected['source_scene'])).read_bytes()).hexdigest() != expected['scene_sha256']:
        failures.append('Source scene hash mismatch')
    material_path = Path(artifact_paths.get('material_library', expected['material_library']))
    if hashlib.sha256(material_path.read_bytes()).hexdigest() != expected['material_sha256']:
        failures.append('Material library hash mismatch')
    binding_path = dataset.parent / 'ingestion_live.json'
    binding_hash = hashlib.sha256(binding_path.read_bytes()).hexdigest()
    labels = json.loads(contract_path.read_text())
    if labels['schema_version'] != expected['semantic_version']:
        failures.append('Semantic version mismatch')
    def check(path, definition):
        try:
            record = json.loads(path.read_text())
            selected = dict(schema, **{'$ref': '#/definitions/' + definition})
            selected.pop('oneOf', None)
            jsonschema.Draft7Validator(selected, format_checker=jsonschema.FormatChecker()).validate(record)
            return record
        except (OSError, ValueError, jsonschema.ValidationError) as exc:
            failures.append(f'{path.name}: {exc}')
            return None
    library = check(material_path, 'MaterialLibrary')
    bindings = check(binding_path, 'MaterialBindings')
    source_bindings = json.loads((dataset.parent / 'ingestion_source.json').read_text())
    if bindings and bindings != source_bindings:
        # Semantic ingestion may add the equivalent renderer label; compare
        # authored material/geometry fields separately.
        if set(bindings) != set(source_bindings) or any(
            any(bindings[path][key] != source_bindings[path][key] for key in ('class','bindings','subset_indices','subset_family_type'))
            for path in set(bindings) & set(source_bindings)):
            failures.append('Material binding inventory differs from the source scene')
    manifest = check(dataset.parent / 'run_manifest.json', 'RunManifest')
    for i in range(config['dataset']['frames']):
        frame = check(dataset / f'frame_{i:04d}.json', 'FrameRecord')
        pair = check(dataset / f'counterfactual_pair_{i:04d}.json', 'CounterfactualPair')
        sidecar = check(dataset / f'segmentation_classes_{i:04d}.json', 'SegmentationClasses')
        if frame:
            if frame['material_bindings']['sha256'] != binding_hash:
                failures.append(f'{i}: material-binding inventory hash mismatch')
            if frame['dataset_contract'] != expected or frame['frame_id'] != i:
                failures.append(f'{i}: frame identity/contract mismatch')
            reseed = frame['frame_indexed_reseed']
            seed = config['randomization']['seed']
            if reseed['frame_index'] != i or reseed['frame_seed_base'] != seed + i * 10000:
                failures.append(f'{i}: incorrect per-frame seed provenance')
            if manifest and any(frame['experiment'][key] != manifest[key] for key in ('run_id','experiment_id','seed')):
                failures.append(f'{i}: run provenance mismatch')
        if pair:
            resolution = config['camera']['resolution']
            if pair['frame_id'] != i or pair['resolution'] != [resolution['width'],resolution['height']]:
                failures.append(f'{i}: pair identity/resolution mismatch')
            if frame and pair['camera'] != frame['experiment']['camera_path']:
                failures.append(f'{i}: pair camera mismatch')
            for mode, key in [('rt','realtime'),('pt','pathtraced')]:
                if Path(pair[key]['rgb']).resolve() != (Path(original_dataset or dataset) / f'rgb_{mode}_{i:04d}.png').resolve():
                    failures.append(f'{i}: pair RGB reference mismatch')
        if sidecar:
            for entry in sidecar['classes'].values():
                name = entry['class']
                if name in BACKGROUND_TOKENS:
                    continue
                declared = labels['classes'].get(name)
                if declared is None:
                    # A name the contract does not define has to fail here rather than
                    # pass unexamined. An unmatched label does not announce itself: it
                    # falls through to background, pixel accuracy stays high, and the
                    # result reads as a slightly weak model rather than as discarded
                    # labels. Skipping it silently is the one outcome this gate exists
                    # to prevent.
                    failures.append(f'{i}: class not in semantic contract: {name}')
                elif (entry['contract_id'] != declared['id']
                      or entry['group2_mask'] != declared['group2_mask']):
                    failures.append(f'{i}: component ID/family mismatch for {name}')
    return dict(status='fail' if failures else 'pass', schema_version='synthetic_schema_v2',
                expected_frames=config['dataset']['frames'], failures=failures,
                scope='Nominal G1 frame/pair/label/run contract; temporal sensor and GPU replay acceptance pending')

def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = validate(args.dataset, yaml.safe_load(args.config.read_text()))
    except Exception as exc:
        report = dict(status='fail', failures=[str(exc)])
    path = args.dataset.parent / 'schema_validation.json'
    path.write_text(json.dumps(report, indent=2))
    print(f'{report["status"]}: {path}')
    raise SystemExit(report['status'] != 'pass')

if __name__ == '__main__':
    main()
