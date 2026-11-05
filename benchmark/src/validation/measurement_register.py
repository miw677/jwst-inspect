"""Build and verify the G2-16 field inventory from existing source contracts."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    'legacy': 'interface/measurement_register_v1.yaml',
    'observation': 'interface/observation_contract_v1.json',
    'temporal': 'interface/temporal_contract_v1.schema.json',
    'sensor': 'configs/g2_sensor_configuration.json',
    'privilege': 'interface/field_privilege_register_v2.json',
    'budget': 'docs/g2-16_uncertainty_error_budget.md',
    'annotations': 'interface/measurement_field_annotations_v2.json',
    'packet_validator': 'src/validation/validate_g2_16_contract.py',
}
FACETS = ('acquisition', 'arrival', 'sample_rate', 'range', 'error_budget')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def pointer(document, path):
    """Resolve an exact JSON pointer without accepting missing references."""
    if path == '':
        return document
    if not path.startswith('/'):
        raise ValueError(f'Invalid JSON pointer: {path}')
    for token in path[1:].split('/'):
        token = token.replace('~1', '/').replace('~0', '~')
        document = document[int(token)] if isinstance(document, list) else document[token]
    return document


def escape(token):
    return token.replace('~', '~0').replace('/', '~1')


def schema_fields(documents):
    """Enumerate scalar/vector packet fields, retaining structured timestamps as atomic values."""
    identifiers = {value['$id']: name for name, value in documents.items()}
    result = {}

    def visit(node, source, location, field, seen):
        if '$ref' in node:
            resource, fragment = node['$ref'].split('#', 1) if '#' in node['$ref'] else (node['$ref'], '')
            target = identifiers[resource] if resource else source
            key = (target, fragment)
            if key in seen:
                raise ValueError(f'Recursive packet schema: {key}')
            target_node = pointer(documents[target], fragment)
            if fragment.endswith(('/timestamp', '/nullable_timestamp')):
                result[field] = {'source': source, 'pointer': location}
            else:
                visit(target_node, target, fragment, field, seen | {key})
        elif node.get('type') == 'object' and 'properties' in node:
            for name, child in node['properties'].items():
                visit(child, source, location+'/properties/'+escape(name), '.'.join(filter(None, (field, name))), seen)
        elif node.get('type') == 'array' and node.get('items', {}).get('type') == 'object':
            visit(node['items'], source, location+'/items', field+'[]', seen)
        else:
            if field in result:
                raise ValueError(f'Duplicate packet field: {field}')
            result[field] = {'source': source, 'pointer': location}

    visit(documents['observation'], 'observation', '', '', set())
    return result


def numeric_schema(node):
    if node.get('type') in ('number', 'integer'):
        return True
    return any(numeric_schema(value) for value in node.values() if isinstance(value, dict)) or any(numeric_schema(value) for values in node.values() if isinstance(values, list) for value in values if isinstance(value, dict))


def ref(source, path=''):
    return {'source': source, 'pointer': path}


def facet(status, value, reason, *evidence):
    return {'status': status, 'value': copy.deepcopy(value), 'reason': reason, 'evidence': list(evidence)}


def build(root=ROOT):
    """Reconcile declared metadata without inventing sensor performance or changing runtime permissions."""
    root = Path(root).resolve()
    documents = {name: load(root/path) for name, path in SOURCES.items() if name not in ('budget', 'packet_validator')}
    legacy, sensor = documents['legacy'], documents['sensor']
    fields = schema_fields({key: documents[key] for key in ('observation', 'temporal')})
    old = {row['field']: (index, row) for index, row in enumerate(legacy['fields'])}
    if len(old) != len(legacy['fields']):
        raise ValueError('Legacy register contains duplicate field identities')
    if set(documents['annotations']['fields']) - set(fields):
        raise ValueError('Unit annotations refer to absent packet fields')
    inventory = []
    for name in sorted(set(fields) | set(old)):
        binding = fields.get(name)
        candidates = [key for key in old if name == key or name.startswith(key+'.') or name.startswith(key+'[]')]
        ancestor = max(candidates, key=len) if candidates else None
        evidence = ref('legacy', '/fields/'+str(old[ancestor][0])) if ancestor else binding
        original = old[ancestor][1] if ancestor else None
        node = pointer(documents[binding['source']], binding['pointer']) if binding else None
        row = copy.deepcopy(original) if original else {
            'type': 'schema-defined', 'units': 'none', 'coordinate_frame': 'not applicable',
            'source': 'observation contract metadata', 'provenance': 'pinned schema declaration',
            'availability': 'as declared by the packet schema', 'intended_use': 'contract identity and validation',
            'model_access': 'metadata_only',
        }
        if node is not None:
            row['type'] = node.get('type', 'union' if 'anyOf' in node else 'timestamp' if '$ref' in node else 'enum' if 'enum' in node else 'constant')
        if ancestor and ancestor != name:
            row['units'], row['coordinate_frame'] = 'none', 'not applicable'
        annotation = documents['annotations']['fields'].get(name)
        if annotation:
            row.update({key: annotation[key] for key in ('units', 'coordinate_frame')})
            row['unit_frame_evidence'] = ref('annotations', '/fields/'+escape(name))
        if node and numeric_schema(node) and (not original or ancestor != name) and annotation is None:
            raise ValueError(f'Numeric packet field requires explicit unit/frame annotation: {name}')
        row.update(field=name, definition=evidence, schema_binding=binding,
                   inventory_kind='legacy_declaration' if name in old else 'packet_field')
        observation = name.startswith(('camera_observation.', 'pose_estimate.', 'damage_estimates', 'temporal.channels.'))
        truth = name.startswith('simulator_truth.')
        row['source_kind'] = 'restricted_truth' if truth else 'model_estimate' if name.startswith(('pose_estimate.', 'damage_estimates')) else 'rendered_observation_proxy' if observation else 'contract_metadata'
        if truth:
            row['model_access'] = 'forbidden_at_sensor_conditioned_inference'
        if observation:
            row['acquisition'] = facet('declared', legacy['protocol']['capture_convention'], 'Preserve the source image acquisition epoch through reuse and estimation.', ref('legacy', '/protocol/capture_convention'), ref('temporal', '/definitions/channel_timing/properties/acquisition_time'))
            row['arrival'] = facet('declared', None, 'Use delivery at the perception boundary; estimate completion is a separate event, never a new capture.', ref('temporal', '/definitions/channel_timing/properties/arrival_time'), ref('temporal', '/definitions/channel_timing/properties/estimate_time'))
            row['sample_rate'] = facet('scenario_required', None, 'Declared hardware maximum is a ceiling, not an achieved capture or estimate rate.', ref('sensor', '/camera/maximum_rate_hz'), ref('sensor', '/camera/settings/camera.sample_period_ns'))
            row['sample_rate']['hardware_ceiling'] = copy.deepcopy(sensor['camera']['maximum_rate_hz'])
            row['sample_rate']['period_setting'] = copy.deepcopy(sensor['camera']['settings']['camera.sample_period_ns'])
            row['error_budget'] = facet('not_calibrated', None, 'Reference optics, representation checks and conditional freshness do not establish physical sensor or estimator error.', ref('sensor', '/camera/settings'), ref('budget'))
        else:
            for key in ('acquisition', 'arrival', 'sample_rate', 'error_budget'):
                row[key] = facet('not_applicable', None, 'Metadata or restricted evaluator truth is not a measured sensor channel.', evidence)
        row['range'] = facet('representation_only' if node else 'unresolved', node, 'Schema constraints describe representation; no calibrated physical operating range is asserted.', binding or evidence)
        row['range']['physical_range'] = None
        inventory.append(row)
    scopes = {'camera': {
        'availability': 'rendered_observation_candidate', 'source_kind': 'rendered_observation_proxy',
        'model_access': 'existing_observation_contract_only', 'evidence': ref('sensor', '/camera'),
        'units': 'encoded RGB pixels; see declared camera reference', 'coordinate_frame': sensor['frames']['native_pixel_convention'],
        'acquisition': facet('declared', sensor['clock']['exposure_model'], 'The native held-state exposure model is distinct from transport latency.', ref('sensor', '/clock')),
        'arrival': facet('runtime_event_required', None, 'Record actual delivery and its explicit mapping to simulation time.', ref('temporal', '/definitions/channel_timing/properties/arrival_time')),
        'sample_rate': facet('scenario_required', sensor['camera']['settings']['camera.sample_period_ns'], 'Do not replace operating cadence with the reference maximum.', ref('sensor', '/camera/settings/camera.sample_period_ns')),
        'range': facet('not_calibrated', None, 'Declared clipping planes do not certify a measurement range.', ref('sensor', '/camera/reference')),
        'error_budget': facet('not_calibrated', None, 'Sensor and estimator calibration remains separate from specification coverage.', ref('budget')),
    }}
    for name, channel in sensor['channels'].items():
        if channel['model_input'] or channel['availability'] != 'unavailable':
            raise ValueError('Default sensor profile changed; explicitly reconcile new channels before regenerating')
        evidence = ref('sensor', '/channels/'+escape(name))
        scopes[name] = {'availability': channel['availability'], 'source_kind': 'no_connected_measurement',
                        'model_access': 'not_permitted', 'units': None, 'coordinate_frame': None,
                        'reason': channel['reason'], 'evidence': evidence}
        for key in FACETS:
            scopes[name][key] = facet('unavailable', None, channel['reason'], evidence)
    return {'schema': 'g2_measurement_register_v2', 'task': 'G2-16',
            'sources': {name: {'path': path, 'sha256': digest(root/path)} for name, path in SOURCES.items()},
            'coverage_scope': 'Existing observation packet, legacy restricted-truth declarations and default sensor configuration; run-specific synthetic proxies require their own channel registries and evidence.',
            'protocol': copy.deepcopy(legacy['protocol']), 'fields': inventory, 'channel_scopes': scopes,
            'target_telemetry': {'enabled_by_default': sensor['target_enabled'], 'switch_evidence': ref('sensor', '/target_enabled'),
                                 'rule': 'Enabling a switch never grants hidden target state; a separately declared causal observable channel is required.'},
            'mission_priors': {'rule': 'Only explicitly declared routing/calibration metadata is carried; no additional model-feature permission is granted.',
                              'existing_policy': copy.deepcopy(documents['privilege']['privilege_policy']), 'evidence': ref('privilege', '/privilege_policy')},
            'baseline_exception': copy.deepcopy(legacy['baseline_exception']),
            'specification_coverage_complete': True, 'sensor_calibrated': False, 'operational_ready': False,
            'qualification': 'Source-bound specification inventory only; no new inference privilege, physical calibration, runtime acceptance or receiving-group approval.'}


def first_difference(actual, expected, path='$'):
    if type(actual) is not type(expected):
        return path
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return path+' keys'
        for key in expected:
            found = first_difference(actual[key], expected[key], path+'.'+key)
            if found:
                return found
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            return path+' length'
        for index, (a, b) in enumerate(zip(actual, expected)):
            found = first_difference(a, b, f'{path}[{index}]')
            if found:
                return found
    elif actual != expected:
        return path
    return None


def validate(document, root=ROOT):
    """Refuse omissions, privilege changes and source drift against the complete current derivation."""
    expected = build(root)
    difference = first_difference(document, expected)
    if difference:
        raise ValueError(f'Measurement register differs from source-backed specification at {difference}')
    names = [row['field'] for row in document['fields']]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate measurement field')
    required_scopes = {'camera', 'inspector', 'environment', 'target'}
    if set(document['channel_scopes']) != required_scopes or document['target_telemetry']['enabled_by_default'] is not False:
        raise ValueError('Measurement coverage or disabled target-telemetry default changed')
    packet = schema_fields({name: load(Path(root)/SOURCES[name]) for name in ('observation', 'temporal')})
    if not set(packet).issubset(names):
        raise ValueError('Observation schema fields are missing from the register')
    unresolved = [{'field': row['field'], 'facet': key, 'status': row[key]['status']} for row in document['fields'] for key in FACETS if row[key]['status'] in ('scenario_required', 'not_calibrated', 'unresolved')]
    return {'schema': 'g2_measurement_completeness_v1', 'fields': len(names), 'packet_fields': len(packet),
            'channel_scopes': sorted(document['channel_scopes']), 'unresolved': unresolved,
            'specification_coverage_complete': True, 'sensor_calibrated': False, 'operational_ready': False,
            'implementation_sha256': digest(__file__), 'sources': expected['sources']}


def verify_published(root=ROOT):
    """Check the actual immutable published inputs referenced by the sensor configuration."""
    sensor = load(Path(root)/SOURCES['sensor'])
    references = [sensor['camera']['source'], sensor['sources']['manifest'], *sensor['sources']['files'].values()]
    checked = []
    for reference in references:
        path = Path(reference['path']).resolve()
        if not path.is_relative_to('/data/shared/assets') or 'versions' not in path.parts or digest(path) != reference['sha256']:
            raise ValueError(f'Published source missing, changed or not version-pinned: {path}')
        checked.append({'path': str(path), 'sha256': reference['sha256'], 'bytes': path.stat().st_size})
    return checked


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--build', type=Path)
    group.add_argument('--check', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--verify-published', action='store_true')
    args = parser.parse_args()
    document = build(args.root) if args.build else load(args.check)
    report = validate(document, args.root)
    if args.verify_published:
        report['published_sources'] = verify_published(args.root)
    if args.build:
        write(args.build, document)
    if args.report:
        write(args.report, report)
    print(f'Measurement specification fields={report["fields"]} packet_fields={report["packet_fields"]} scopes={report["channel_scopes"]} unresolved={len(report["unresolved"])} coverage_complete={True} operational_ready={False}', flush=True)
