"""Source-only accepted-input adapter; no scoring, inference, PDF, ZIP or browser."""
import argparse
import copy
import json
from pathlib import Path
import shutil

from contracts import SCHEMA, ACCEPTANCE_SCHEMA, sha, validate

HERE = Path(__file__).resolve().parent


def refs(value):
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256', 'bytes'}:
            yield value
        else:
            for item in value.values():
                yield from refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from refs(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-schema', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--root-acceptance', type=Path)
    parser.add_argument('--root-acceptance-sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.check_schema:
        from schema_check import check_schema
        check_schema(SCHEMA)
        check_schema(ACCEPTANCE_SCHEMA)
        print('Both strict schema subsets checked locally; no report or scientific results created.')
        return
    assert args.inputs and args.root_acceptance and args.root_acceptance_sha256, 'Accepted inputs plus pinned independent root receipt required'
    assert sha(args.root_acceptance) == args.root_acceptance_sha256
    data = json.loads(args.inputs.read_bytes())
    acceptance = json.loads(args.root_acceptance.read_bytes())
    validate(data, acceptance, args.inputs)
    sources = {}
    for document, base in [(data, args.inputs.resolve().parent), (acceptance, args.root_acceptance.resolve().parent)]:
        for ref in refs(document):
            path = Path(ref['path'])
            if not path.is_absolute():
                path = base / path
            assert path.is_file() and path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256'], path
            sources[ref['sha256']] = path
    if args.validate_only:
        print(json.dumps({'accepted_input_contract': True, 'all_source_hashes_verified': True, 'report_exported': False}))
        return
    assert args.output and args.output.resolve().is_relative_to(HERE.resolve()) and not args.output.exists(), 'Fresh owned output required'
    args.output.mkdir(parents=True)
    portable_assets = {}
    selected = [data['original_flight']['image'], data['original_flight']['movie']]
    for example in data['examples']:
        selected += [example['raster_RGB'], example['pt_RGB'], example['reference']['display_png']]
        selected += [prediction['prediction']['display_png'] for prediction in example['predictions']]
        selected += [example['region_comparison']['correct_regions_png'], example['region_comparison']['missed_or_confused_regions_png']]
    for ref in selected:
        source = sources[ref['sha256']]
        assert source.suffix.lower() in ['.png', '.jpg', '.jpeg', '.webp', '.mp4']
        relative = 'assets/' + ref['sha256'] + source.suffix.lower()
        target = args.output / relative
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        assert sha(target) == ref['sha256']
        portable_assets[ref['sha256']] = relative
    output = copy.deepcopy(data)
    output['component_color_legend'] = json.loads(sources[data['examples'][0]['reference']['class_map']['sha256']].read_bytes())
    for ref in refs(output):
        original = ref.pop('path')
        ref['name'] = Path(original).name
        ref['portable_path'] = portable_assets.get(ref['sha256'])
        ref['custody'] = 'bundled_display_image' if ref['portable_path'] else 'retained_external_source'
    output['root_accepted_inputs'] = True
    output['normalized_input_sha256'] = sha(args.inputs)
    output['root_acceptance_sha256'] = sha(args.root_acceptance)
    output['browser_rehearsal_verified'] = False
    for name in ['viewer.html', 'viewer.js', 'technical.html', 'technical.js', 'style.css']:
        shutil.copyfile(HERE / name, args.output / ('index.html' if name == 'viewer.html' else name))
    (args.output / 'report-data.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    (args.output / 'report-data.js').write_text('window.STUDY_REPORT=' + json.dumps(output, separators=(',', ':')).replace('</', '<\\/') + ';\n', encoding='utf-8')
    (args.output / 'SOURCE-PINS.json').write_text(json.dumps({'input_sha256': sha(args.inputs), 'root_acceptance_sha256': sha(args.root_acceptance), 'pins': [{'name': path.name, 'sha256': key, 'bytes': path.stat().st_size, 'portable_path': portable_assets.get(key)} for key, path in sources.items()], 'raw_arrays_and_models_not_duplicated': True}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'scientific_inputs_root_accepted': True, 'browser_rehearsal_verified': False, 'PDF_or_archive_created': False}))


if __name__ == '__main__':
    main()
