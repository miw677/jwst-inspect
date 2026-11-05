"""Verify the versioned G2-16 receiving map against current published metadata."""
import csv
import json
from pathlib import Path

import yaml

from reconcile_g2_handover import reconcile
from validate_g2_handover import digest


def published(path, current_index):
    """Verify current-version identity and manifest membership without reading scene buffers."""
    path = Path(path).resolve()
    rows = list(csv.DictReader(Path(current_index).open()))
    matches = [row for row in rows if path.is_relative_to(Path(row['pin_path']))]
    if len(matches) != 1:
        raise ValueError(f'Input is not in exactly one current publication: {path}')
    row = matches[0]
    version = Path(row['pin_path'])
    if Path(row['read_path']).resolve() != version or 'versions' not in version.parts:
        raise ValueError('Publication index and current pointer disagree')
    publication_path, manifest_path = version/'PUBLICATION.json', version/'PUBLICATION_MANIFEST.csv'
    publication = json.loads(publication_path.read_text())
    if publication['schema'] not in ('jwst-asset-publication-v1', 'jwst-asset-publication-v2'):
        raise ValueError('Unsupported publication schema')
    if (publication['schema'] == 'jwst-asset-publication-v2' and publication['candidate']) or publication['manifest_sha256'] != digest(manifest_path):
        raise ValueError('Publication manifest is changed or candidate-only')
    member = path.relative_to(version).as_posix()
    if member not in ('PUBLICATION.json', 'PUBLICATION_MANIFEST.csv'):
        found = [item for item in csv.DictReader(manifest_path.open()) if item['path'] == member]
        if len(found) != 1 or found[0]['sha256'] != digest(path) or int(found[0]['bytes']) != path.stat().st_size:
            raise ValueError(f'Published metadata differs from its manifest: {member}')
    return {'path': str(path), 'sha256': digest(path), 'version': str(version),
            'manifest_sha256': digest(manifest_path), 'publication_sha256': digest(publication_path)}


def verify(root, *, mapping=None, current_index=Path('/data/shared/assets/CURRENT.csv')):
    """Accept only enumerated register refinements and independently verified camera definitions."""
    root = Path(root).resolve()
    mapping = mapping or json.loads((root/'interface/g2_16_receiving_mapping_v1.json').read_text())
    if mapping['schema'] != 'g2_receiving_mapping_v1' or mapping['task'] != 'G2-16':
        raise ValueError('Unsupported receiving map')
    paths = {}
    for name, pin in mapping['inputs'].items():
        path = (root/pin['path']).resolve()
        if not path.is_relative_to(root) or digest(path) != pin['sha256']:
            raise ValueError(f'Receiving input changed: {name}')
        paths[name] = path
    report = reconcile(paths['handover'], paths['reference'], paths['register'], root.parent)
    changes = [{key: value for key, value in row.items() if key != 'receiving_rule'} for row in mapping['changes']]
    if changes != report['register_changes'] or mapping['historical_register'] != report['historical_register']:
        raise ValueError('Receiving map omits or changes historical register differences')
    if not all(row.get('receiving_rule', '').strip() for row in mapping['changes']):
        raise ValueError('Every changed field requires an explicit receiving rule')
    if not report['permissions_unchanged'] or not report['field_set_unchanged']:
        raise ValueError('Receiving refinement cannot change fields or inference privileges')
    checks = report['receiving']['checks']
    if not all(value for name, value in checks.items() if name not in ('frozen_register_digest', 'measurement_extends_inspector')):
        raise ValueError('A receiving check failed beyond the explicitly retained historical pins')
    reference, legacy, sensor = (json.loads(paths[key].read_text()) for key in ('reference', 'legacy_reference', 'sensor'))
    config = json.loads(paths['handover'].read_text())
    measurement = yaml.safe_load(Path(config['sources']['measurement']['path']).read_text())
    if legacy['source_sha256'] != measurement['extends']['sha256'] or legacy['spec'] != reference['spec']:
        raise ValueError('Frozen Inspector reference is not semantically preserved in the copied sensor sections')
    if sensor['camera']['reference'] != reference['spec']['camera'] or sensor['camera']['bindings'] != reference['camera_bindings']:
        raise ValueError('Sensor configuration changed camera definitions or bindings')
    register = yaml.safe_load(paths['register'].read_text())
    if any(sensor['frames'][key] != register['protocol'][key] for key in ('pose_semantics', 'position_semantics') if key in register['protocol']):
        raise ValueError('Sensor frame semantics differ from the observation register')
    if sensor['frames']['pose_semantics'] != register['protocol']['pose_transform']:
        raise ValueError('Sensor pose direction differs from the receiving register')
    pins = [*config['sources'].values(), mapping['frame_graph'], sensor['sources']['manifest'], *sensor['sources']['files'].values()]
    publications = {}
    for pin in pins:
        if digest(pin['path']) != pin['sha256']:
            raise ValueError(f'Published input hash changed: {pin["path"]}')
        publications[pin['path']] = published(pin['path'], current_index)
    graph = json.loads(Path(mapping['frame_graph']['path']).read_text())
    if graph['frame'] != reference['spec']['frame'] or sensor['frames']['body'] != reference['spec']['frame']:
        raise ValueError('Inspector frame declaration changed')
    mounts = {row['name']: row for row in reference['spec']['camera']['mounts']}
    if len(mounts) != len(reference['camera_bindings']):
        raise ValueError('Camera mount and binding counts differ')
    cameras = []
    for binding in reference['camera_bindings']:
        mount = mounts[binding['mount_name']]
        nodes = [row for row in graph['nodes'] if row['name'] == 'camera/'+mount['name']]
        if len(nodes) != 1:
            raise ValueError('Camera has no unique published frame node')
        node = nodes[0]
        if node['rotation_body'] != mount['camera_to_body_rotation'] or node['translation_body_m'] != mount['position_body_m'] or node['optical_axis_body'] != mount['optical_axis_body']:
            raise ValueError('Camera mount and frame graph disagree numerically')
        rotation = mount['camera_to_body_rotation']
        if [-axis[2] for axis in rotation] != mount['optical_axis_body'] or [axis[1] for axis in rotation] != mount['up_body']:
            raise ValueError('Published matrix no longer matches the documented USD-camera interpretation')
        cameras.append({'binding': binding, 'frame_node': node, 'numeric_mount_matches': True,
                        'source_description_conflict': True, 'declared_conversion': mapping['frame_interpretation']})
    return {'schema': 'g2_receiving_compatibility_v1', 'task': 'G2-16',
            'status': 'declared_metadata_verified_with_explicit_gaps', 'reconciliation': report,
            'mapped_changes': mapping['changes'], 'camera_bindings': cameras, 'publications': publications,
            'current_index_sha256': digest(current_index), 'mapping_sha256': digest(root/'interface/g2_16_receiving_mapping_v1.json'),
            'implementation_sha256': digest(__file__), 'legacy_copied_sensor_sections_unchanged': True,
            'upstream_realigned': False, 'native_geometry_verified': False, 'sensor_calibrated': False,
            'gaps': {'frame_graph_wording': mapping['frame_interpretation']['source_wording_conflict'],
                     'target_world_binding': sensor['frames']['target_transform'],
                     'native_transform_validation': sensor['frames']['numerical_transform_validated'],
                     'physical_error_budget': 'Unsupported sensor errors and uncertainty remain unavailable'},
            'operational_ready': False}
