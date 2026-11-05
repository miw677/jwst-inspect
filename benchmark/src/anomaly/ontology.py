"""Build a source-pinned G2-19 ontology and pilot planning tables."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import yaml

from pilot_review import review_pilot

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    """Hash a retained source without interpreting its payload."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_sources(lock_path):
    """Verify all pinned bytes before deriving the ontology."""
    lock = json.loads(Path(lock_path).read_text())
    if lock['version'] != 'g2_19_sources_v1':
        raise ValueError('Unsupported G2-19 source lock')
    if digest(lock['publication']) != lock['publication_sha256']:
        raise ValueError('Publication identity changed')
    loaded = {}
    for key, ref in lock['sources'].items():
        path = Path(ref['path'])
        if not path.is_absolute():
            path = ROOT / path
        if digest(path) != ref['sha256']:
            raise ValueError(f'Source hash mismatch: {key} {path}')
        if path.suffix == '.csv':
            with path.open() as stream:
                loaded[key] = list(csv.DictReader(stream))
        elif path.suffix in ('.yaml', '.json'):
            loaded[key] = yaml.safe_load(path.read_text())
    registry = loaded['registry']
    if registry['schema'] != 'fault_registry_v1':
        raise ValueError('Unsupported Group 1 registry')
    classes = loaded['semantic_labels']['classes']
    for family in registry['families']['visual'].values():
        if family['semantic_class'] not in classes:
            raise ValueError(f'Unmapped component: {family["semantic_class"]}')
    for row in loaded['footprint']:
        values = [float(row[key]) for key in ('range_m', 'ifov_rad', 'footprint_m', 'resolvable_m')]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('Footprint values must be finite and positive')
    for band in registry['severity_bands'].values():
        low, high = band['min_size_m'], band['max_size_m']
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
            raise ValueError('Severity bounds must be finite, positive and ordered')
    return lock, loaded


def reconcile_taxonomy(lock, sources):
    """Populate the owner's draft from published definitions without inventing pilot evidence."""
    taxonomy = copy.deepcopy(sources['owner_taxonomy'])
    registry = sources['registry']
    if taxonomy['task'] != 'G2-19' or taxonomy['schema_version'] != '1.0-draft':
        raise ValueError('Unsupported owner taxonomy')
    if taxonomy['anomalies'] or taxonomy['g1_24_mapping']['mappings'] or taxonomy['severity']['levels'] or taxonomy['controls']['confounders']:
        raise ValueError('Owner taxonomy is populated; reconcile its definitions explicitly before updating')
    if any(taxonomy['pilot_evidence'].values()):
        raise ValueError('Owner pilot evidence requires independent validation before adoption')
    mapping = taxonomy['interface_mapping']
    if mapping['ground_truth'] != registry['truth_access']['register_field']:
        raise ValueError('Owner truth mapping disagrees with Group 1')
    contract = json.loads((ROOT / 'interface/observation_contract_v1.json').read_text())
    for key in ('prediction', 'taxonomy_version'):
        container, field = mapping[key].split('.')
        if field not in contract['properties'][container]['items']['properties']:
            raise ValueError(f'Owner mapping is absent from G2-16: {mapping[key]}')
    if sources['label_contract']['taxonomy']['source_sha256'] != lock['sources']['semantic_labels']['sha256']:
        raise ValueError('Label contract and semantic source identities disagree')
    taxonomy.update(status='draft_reconciled_pending_pilot', task_complete=False)
    taxonomy['taxonomy_version'] = 'g2_19_' + hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
    taxonomy['provenance'] = {'owner_source': lock['sources']['owner_taxonomy'],
                              'publication': lock['publication'], 'publication_sha256': lock['publication_sha256'],
                              'registry': lock['sources']['registry'], 'label_contract': lock['sources']['label_contract']}
    taxonomy['severity'] = {'status': 'source_planning_not_measured_detection',
                            'levels': [{'id': key, 'unit': 'm', **value} for key, value in registry['severity_bands'].items()]}
    taxonomy['controls']['confounders'] = copy.deepcopy(registry['confounders'])
    taxonomy['controls']['conditions'] = copy.deepcopy(registry['controls'])
    taxonomy['observability']['status'] = 'planning_pending_measurement'
    taxonomy['observability']['rules'] = copy.deepcopy(registry['observability'])
    taxonomy['observability']['label_status_mapping'] = {state: 'visible' if state == 'observable' else state for state in taxonomy['observability']['states']}
    label_schema = json.loads((ROOT / 'interface/g2_19_label_v1.schema.json').read_text())
    statuses = label_schema['properties']['labels']['properties']['symptom']['properties']['status']['enum']
    if not set(taxonomy['observability']['label_status_mapping'].values()) <= set(statuses):
        raise ValueError('Owner observability states lack a G2-19 symptom mapping')
    for family_id, family in registry['families']['visual'].items():
        component = family['semantic_class']
        semantic = sources['semantic_labels']['classes'][component]
        taxonomy['anomalies'].append({
            'damage_type': family_id, 'display_name': family_id.replace('_', ' '),
            'anomaly_family': 'visual', 'affected_components': [component], 'group2_mask': semantic['group2_mask'],
            'semantic_class_id': semantic['id'], 'physical_definition': family['description'],
            'severity': {'parameter': family['parameter'], 'unit': 'm', 'bands': copy.deepcopy(registry['severity_bands']),
                         'representable_bands': family['representable_bands']},
            'observability': {'affected_measurements': family['affected_measurements'], 'evidence': 'planning_only'},
            'exclusions': {'truth_access': registry['truth_access'], 'representation_limits': family['representable_evidence']},
            'provenance': {'source_status': family['source_status'], 'registry_sha256': lock['sources']['registry']['sha256']},
            'g1_fault_id': family_id, 'status': family['injection']['status'],
            'representation': family['representation'], 'injection': family['injection']})
        taxonomy['g1_24_mapping']['mappings'].append({'g1_fault_id': family_id, 'damage_type': family_id,
                                                    'truth_fields': family['truth_fields']})
    taxonomy['g1_24_mapping']['status'] = 'visual_registry_reconciled_pending_pilot'
    taxonomy['temporal_families'] = copy.deepcopy(registry['families']['temporal'])
    taxonomy['owner_open_items'] = taxonomy.pop('open_items')
    taxonomy['open_items'] = {'pilot_status': 'not_generated', 'taxonomy_authority': registry['authority'],
                              'visibility_evidence': 'geometric_planning_only_not_measured_detection',
                              'historical_class_reconciliation': 'pending_owner_review'}
    return taxonomy


def build_ontology(lock_path):
    """Preserve source class meanings and expose incomplete delivery explicitly."""
    lock, sources = read_sources(lock_path)
    registry = sources['registry']
    actual_register = digest(ROOT / 'interface/measurement_register_v1.yaml')
    pinned_register = sources['sensor_spec']['aligned_with']['measurement_register_sha256']
    producer_review = None
    if 'pilot_review' in lock['sources']:
        review_path = Path(lock['sources']['pilot_review']['path'])
        if not review_path.is_absolute():
            review_path = ROOT / review_path
        producer_review = review_pilot(review_path, lock['sources']['registry']['sha256'])
    return {'version': 'g2_19_ontology_v1', 'status': 'draft_pending_pilot', 'task_complete': False,
            'source_lock': lock, 'source_authority': registry['authority'], 'target': registry['target'],
            'no_fault': registry['no_fault'], 'truth_access': registry['truth_access'],
            'families': registry['families'], 'severity_bands': registry['severity_bands'],
            'controls': registry['controls'], 'confounders': registry['confounders'],
            'observability_rules': registry['observability'], 'footprint': sources['footprint'],
            'surface_survey': sources['surface_survey'],
            'damage_taxonomy': reconcile_taxonomy(lock, sources),
            'register_alignment': {'status': 'match' if actual_register == pinned_register else 'requires_group1_realignment',
                                   'expected_sha256': pinned_register, 'actual_sha256': actual_register},
            'visibility_evidence': 'geometric_planning_only_not_measured_detection',
            'pilot_status': 'not_generated', 'pilot_status_scope': 'accepted_receiver_pilot',
            'producer_review': producer_review,
            'owner_reconciliation_proposal': sources.get('owner_reconciliation'),
            'owner_reconciliation_adopted': False}


def severity_rows(ontology):
    """Enumerate all delivered visual classes and severity bounds without omitting unsupported ones."""
    for family_id, family in ontology['families']['visual'].items():
        for band_id, band in ontology['severity_bands'].items():
            yield {'family': family_id, 'component': family['semantic_class'], 'severity': band_id,
                   'parameter': family['parameter']['name'], 'min_m': band['min_size_m'], 'max_m_exclusive': band['max_size_m'],
                   'injection_status': family['injection']['status'], 'representable': band_id in family['representable_bands'],
                   'source_status': family['source_status']}


def visibility_rows(ontology):
    """Calculate ideal frontal pixel spans from the delivered footprint without claiming visibility."""
    for severity in severity_rows(ontology):
        for footprint in ontology['footprint']:
            scale = float(footprint['footprint_m'])
            yield {**severity, 'range_m': float(footprint['range_m']), 'min_projected_px': severity['min_m'] / scale,
                   'max_projected_px_exclusive': severity['max_m_exclusive'] / scale,
                   'source_resolvable_m': float(footprint['resolvable_m']),
                   'status': 'planning_only', 'view_assumption': 'frontal_unoccluded_no_blur'}


def scenario_rows(ontology):
    """Enumerate matched controls and independent healthy confounders for every declared visual band."""
    for severity in severity_rows(ontology):
        common = {key: severity[key] for key in ('family', 'severity', 'injection_status', 'representable')}
        for condition in ('damaged_visible_candidate', *ontology['controls']):
            yield {**common, 'condition': condition, 'confounder': '', 'required': True,
                   'requirement_scope': 'planning_matrix_not_frozen_pilot_budget',
                   'readiness': 'needs_render_and_mask_validation' if severity['injection_status'] == 'implemented' and severity['representable'] else 'awaiting_variant'}
        for confounder in ontology['confounders']:
            yield {**common, 'condition': 'healthy_confounder', 'confounder': confounder['id'], 'required': True,
                   'requirement_scope': 'planning_matrix_not_frozen_pilot_budget',
                   'readiness': 'needs_matched_healthy_render'}


def write_json(path, value):
    """Write a complete JSON artifact atomically."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def write_csv(path, rows):
    """Write an atomic small metadata table."""
    rows = list(rows)
    if not rows:
        raise ValueError('Refusing an empty planning table')
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, newline='', delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return len(rows)


def export(lock_path, output):
    """Retain a complete metadata-only source audit and plan in a fresh attempt directory."""
    output = Path(output)
    ontology = build_ontology(lock_path)
    output.mkdir(parents=True, exist_ok=False)
    print(f'G2-19 source audit start lock={lock_path} output={output}', flush=True)
    write_json(output / 'ontology.json', ontology)
    write_json(output / 'damage_taxonomy_v1.json', ontology['damage_taxonomy'])
    if ontology['producer_review'] is not None:
        write_json(output / 'producer_pilot_review.json', ontology['producer_review'])
    counts = {}
    for name, rows in (('severity_ladder', severity_rows(ontology)), ('visibility_envelope', visibility_rows(ontology)), ('scenario_matrix', scenario_rows(ontology))):
        counts[name] = write_csv(output / f'{name}.csv', rows)
        print(f'G2-19 table path={output / (name + ".csv")} rows={counts[name]} evidence=planning_only', flush=True)
    families = ontology['families']['visual']
    summary = {'task_complete': False, 'source_validation': 'pass', 'rows': counts,
               'visual_classes': len(families), 'implemented_visual_classes': sum(item['injection']['status'] == 'implemented' for item in families.values()),
               'register_alignment': ontology['register_alignment'], 'pilot_status': ontology['pilot_status'],
               'pilot_status_scope': ontology['pilot_status_scope'],
               'producer_pilot_status': ontology['producer_review']['status'] if ontology['producer_review'] is not None else 'not_reviewed',
               'producer_status_counts': ontology['producer_review']['producer_status_counts'] if ontology['producer_review'] is not None else {},
               'owner_reconciliation_adopted': False,
               'source_lock_sha256': digest(lock_path), 'entrypoint_sha256': digest(__file__)}
    write_json(output / 'summary.json', summary)
    files = sorted(path for path in output.iterdir() if path.is_file())
    write_csv(output / 'manifest.csv', ({'path': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)} for path in files))
    print(f'G2-19 source audit finished summary={output / "summary.json"} task_complete={summary["task_complete"]}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=ROOT / 'config/g2_19_sources.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.sources, args.out)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f'G2-19 source audit failed: {error}\n')


if __name__ == '__main__':
    main()
