"""Validate G2-19 labels while separating hidden cause from observed symptom."""
import argparse
import copy
import json
import math
from pathlib import Path

import jsonschema

from ontology import ROOT, digest, read_sources


def finite(value):
    """Reject nonfinite numbers before schema comparisons."""
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, list):
        for child in value:
            finite(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite label value')


def validate(record, registry, registry_sha256):
    """Check declared label consistency without claiming a physical visibility measurement."""
    finite(record)
    schema = json.loads((ROOT / 'interface/g2_19_label_v1.schema.json').read_text())
    jsonschema.Draft7Validator(schema).validate(record)
    if record['provenance']['registry_sha256'] != registry_sha256:
        raise ValueError('Label registry fingerprint differs from the pinned registry')
    cause, symptom = record['labels']['cause'], record['labels']['symptom']
    identity = record['identity']
    present = cause['fault_present']
    healthy_condition = identity['condition'] in ('intact', 'healthy_confounder')
    if present == healthy_condition:
        raise ValueError('Control condition contradicts fault presence')
    confounders = {entry['id'] for entry in registry['confounders']}
    if identity['condition'] == 'healthy_confounder':
        if identity['confounder'] not in confounders:
            raise ValueError('Unknown healthy confounder')
    elif identity['confounder'] is not None:
        raise ValueError('First-version single-factor cases require null confounder outside healthy controls')
    if not present:
        if cause['family'] != registry['no_fault']['id'] or cause['severity'] is not None or cause['characteristic_size_m'] is not None:
            raise ValueError('Healthy truth must use the no-fault state and null severity/size')
        if symptom['status'] != 'healthy' or symptom['mask'] is not None:
            raise ValueError('Healthy controls cannot carry a damage mask or symptom')
    else:
        if symptom['status'] == 'healthy':
            raise ValueError('Hidden damage cannot be relabelled as a healthy negative')
        family = registry['families']['visual'].get(cause['family'])
        if family is None:
            if symptom['status'] != 'unknown' or cause['severity'] is not None or cause['characteristic_size_m'] is not None:
                raise ValueError('Unknown classes require unknown symptom and null severity/size')
        else:
            band = registry['severity_bands'].get(cause['severity'])
            size = cause['characteristic_size_m']
            if band is None or size is None or not band['min_size_m'] <= size < band['max_size_m']:
                raise ValueError('Achieved damage size is outside its declared severity band')
            supported = family['injection']['status'] == 'implemented' and cause['severity'] in family['representable_bands']
            if not supported and symptom['status'] != 'unsupported':
                raise ValueError('An unimplemented or unrepresentable variant cannot claim observable support')
        required_status = {'damaged_occluded': 'occluded', 'damaged_below_resolution': 'below_resolution'}.get(identity['condition'])
        if required_status and symptom['status'] not in (required_status, 'unknown', 'unsupported'):
            raise ValueError('Control condition contradicts the observed symptom')
    if symptom['status'] == 'visible' and (symptom['mask'] is None or symptom['assessment'] is None):
        raise ValueError('Visible damage requires a mask and measured visibility assessment')
    if symptom['status'] in ('occluded', 'below_resolution') and symptom['assessment'] is None:
        raise ValueError('An unobservable classification requires assessment evidence')
    if symptom['status'] != 'visible' and symptom['mask'] is not None:
        raise ValueError('Non-visible samples cannot provide an observable-positive mask')
    return {'structurally_valid': True, 'task_complete': False, 'physical_visibility_verified': False}


def observation_only(record, registry, registry_sha256):
    """Return only RGB artifact routing after validating the excluded supervision record."""
    validate(record, registry, registry_sha256)
    return copy.deepcopy(record['observations'])


def validate_pairs(records, registry, registry_sha256):
    """Check uniqueness, partition consistency and a matched intact control for each damaged capture."""
    if not records:
        raise ValueError('Pilot labels cannot be empty')
    identities, groups, owners = set(), {}, {}
    for record in records:
        validate(record, registry, registry_sha256)
        identity = record['identity']
        key = (identity['episode_id'], identity['frame_id'], record['provenance']['renderer'])
        if key in identities:
            raise ValueError('Duplicate episode/frame/renderer identity')
        identities.add(key)
        for category, value in (('episode', identity['episode_id']), ('realization', identity['realization_id']), ('pair', identity['pair_id']), ('image', record['observations']['rgb']['sha256'])):
            previous = owners.setdefault((category, value), identity['split'])
            if previous != identity['split']:
                raise ValueError(f'Cross-split {category} leakage')
        groups.setdefault((identity['pair_id'], record['provenance']['renderer']), []).append(record)
    for group in groups.values():
        controls = [record for record in group if record['identity']['condition'] == 'intact']
        if len(controls) != 1:
            raise ValueError('Every capture pair requires exactly one intact control')
        control = controls[0]
        for record in group:
            for key in ('scene', 'camera_calibration'):
                if record['provenance'][key] != control['provenance'][key]:
                    raise ValueError(f'Matched pair changed {key}')
            if record['identity']['paired_capture_config'] != control['identity']['paired_capture_config']:
                raise ValueError('Matched capture configuration differs')
    return {'structurally_valid': True, 'records': len(records), 'pairs': len(groups), 'task_complete': False}


def verify_artifacts(record, root):
    """Verify all supervision and observation references without interpreting image buffers."""
    references = [record['identity']['paired_capture_config'], record['provenance']['scene'], record['provenance']['camera_calibration'],
                  record['observations']['rgb'], record['labels']['cause']['truth_artifact']]
    references.extend(record['labels']['symptom'][key] for key in ('mask', 'assessment') if record['labels']['symptom'][key] is not None)
    root = Path(root).resolve()
    for reference in references:
        path = (root / reference['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Artifact reference escapes the input root')
        if not path.is_file() or path.stat().st_size == 0 or digest(path) != reference['sha256']:
            raise ValueError(f'Missing, empty or changed artifact: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--sources', type=Path, default=ROOT / 'config/g2_19_sources.json')
    parser.add_argument('--input-root', type=Path, required=True)
    args = parser.parse_args()
    try:
        lock, sources = read_sources(args.sources)
        records = json.loads(args.labels.read_text())
        result = validate_pairs(records, sources['registry'], lock['sources']['registry']['sha256'])
        for record in records:
            verify_artifacts(record, args.input_root)
        print(f'G2-19 label validation result={json.dumps(result)}', flush=True)
    except (OSError, ValueError, KeyError, TypeError, jsonschema.ValidationError) as error:
        parser.exit(1, f'G2-19 label validation failed: {error}\n')


if __name__ == '__main__':
    main()
