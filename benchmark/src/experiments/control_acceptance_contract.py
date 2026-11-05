"""Verify control enrollment metadata without importing native runtime dependencies."""
import hashlib
import itertools
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def hashed(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_reference(reference, retained):
    path = Path(reference['path']).resolve()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != reference['sha256']:
        raise ValueError(f'Control reference checksum mismatch: {path}')
    retained[str(path)] = data
    return json.loads(data)


def condition(enrollment, retained):
    """Bind each factorial condition to the same planned family and split."""
    if enrollment['schema'] != 'g2_native_temporal_enrollment_v1':
        raise ValueError('Unsupported enrollment schema')
    control = enrollment['controls']
    plan = read_reference(control['plan'], retained)
    if plan['schema'] != 'g2_independent_controls_v1':
        raise ValueError('Unsupported independent control schema')
    cases = plan['cases']
    pairs = []
    for name, factors in cases.items():
        if set(factors) != {'radiation', 'damage'} or any(type(v) is not bool for v in factors.values()):
            raise ValueError('Control factors must be explicit independent booleans')
        if name != f'r{int(factors["radiation"])}d{int(factors["damage"])}':
            raise ValueError('Case identifier differs from its factors')
        pairs.append((factors['radiation'], factors['damage']))
    expected = set(itertools.product((False, True), repeat=2))
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError('Plan does not contain the complete factorial conditions')
    if control['factors'] != cases[control['case']]:
        raise ValueError('Enrolled condition differs from plan')
    cohort = hashed({'plan': control['plan']['sha256'], 'profile': plan['sources']['profile']['sha256']})
    if control['cohort'] != cohort:
        raise ValueError('Control cohort identity differs')
    identity = enrollment['identity']
    if any(identity[key] != plan['sources'][key] for key in ('profile', 'protocol')) or identity['scene'] != plan['sources']['scene_manifest']:
        raise ValueError('Enrollment sources differ from control plan')
    content = {key: identity[key]['sha256'] for key in ('profile', 'protocol', 'scene')}
    content.update(runtime=identity['runtime'], seed=identity['seed'], control_cohort=cohort)
    if enrollment['family_id'] != 'native:'+hashed(content):
        raise ValueError('Enrolled family differs from source identity')
    registry = read_reference(enrollment['registry'], retained)
    matches = [row for row in registry['families'] if row['family_id']==enrollment['family_id']]
    if len(matches) != 1 or matches[0]['assignment_timing'] != 'pre_generation':
        raise ValueError('Enrollment needs one pre-generation split assignment')
    family = matches[0]
    if family['lineage']['anomaly_realization'] != cohort or family['lineage']['damage_history'] != cohort:
        raise ValueError('Control lineage differs from enrolled cohort')
    return {'case': control['case'], 'factors': control['factors'], 'cohort': cohort, 'family_id': enrollment['family_id'],
            'plan_sha256': control['plan']['sha256'], 'registry_sha256': enrollment['registry']['sha256'],
            'split': family['role'], 'lineage': family['lineage'], 'identity': identity, 'expected_cases': cases}
