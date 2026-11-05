"""Use G2-17 validation without allocating or editing splits."""
import sys
from pathlib import Path
from .config import ROOT, contained, digest, read_json

sys.path.insert(0, str(ROOT / 'src/generation'))
from split_registry import validate_registry

PROTECTED = frozenset(('final_hidden', 'test', 'quarantine', 'roman_quarantine'))

def load_registries(config):
    rows, lookup, errors = [], {}, []
    for source in config['registries']:
        try:
            path = contained(source['path'], config['data_roots'])
            sha = digest(path)
            if sha != source['sha256']:
                raise ValueError('Registry file hash mismatch')
            registry = validate_registry(read_json(path))
            lookup[source['id']] = registry
            for family in registry['families']:
                rows.append({key: family.get(key) for key in ('family_id', 'component_id', 'role', 'split_seed', 'lineage', 'eligibility')} | {
                    'registry': source['id'], 'registry_id': registry['registry_id'], 'registry_sha256': sha,
                    'policy_status': registry['policy']['status'], 'protected': family['role'] in PROTECTED,
                    'prior_use': 'unknown', 'prior_use_evidence': None})
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{source['id']}: {error}")
    return rows, lookup, errors

def access(dataset, registry, split_role=None):
    family = None
    if dataset.get('registry'):
        record = registry.get(dataset['registry'])
        family = next((f for f in record['families'] if f['family_id'] == dataset.get('family_id')), None) if record else None
        if family is None:
            return False, 'Unresolved or invalid registry/family binding', 'unknown', None
    normalize = lambda value: 'val' if value == 'validation' else value
    if family and split_role is not None and normalize(family['role']) != normalize(split_role):
        raise ValueError('Contradictory registry and frame split bindings')
    role = family['role'] if family else split_role or 'unknown'
    if role in PROTECTED or split_role in PROTECTED:
        return False, 'Protected or quarantined content: metadata only', role, family
    if dataset['access'] != 'development_review':
        return False, 'Dataset has not been enabled for development review', role, family
    return True, 'Development review; independence and acceptance are not implied', role, family
