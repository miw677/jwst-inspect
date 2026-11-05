"""Resolve G2-16 mission priors without granting hidden state or implicit model features."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = 'interface/mission_information_policy_v1.json'


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(document, pointer):
    if not pointer.startswith('/'):
        raise ValueError(f'Expected an absolute JSON pointer: {pointer}')
    for part in pointer[1:].split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        document = document[int(part)] if isinstance(document, list) else document[part]
    return document


def local_source(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Mission-prior source escapes the contract root: {name}')
    return path


def build(root=ROOT):
    """Bind the declared metadata priors to exact source values and existing permissions."""
    root = Path(root).resolve()
    policy = load(root/POLICY)
    if policy['schema'] != 'g2_mission_information_policy_v1' or policy['default_access'] != 'deny':
        raise ValueError('Mission-prior policy requires default-deny access')
    sensor = load(local_source(root, policy['source']))
    privileges = load(local_source(root, policy['privilege_source']))['privilege_policy']
    if privileges['default'] != 'deny':
        raise ValueError('Mission-prior declaration requires default-deny source privileges')
    priors = {}
    for entry in policy['priors']:
        name = entry['name']
        if name in priors or entry['access'] != 'metadata_only':
            raise ValueError(f'Duplicate or model-permitted mission prior: {name}')
        value = resolve(sensor, entry['pointer'])
        if value is None:
            raise ValueError(f'Unavailable source cannot be declared an available mission prior: {name}')
        priors[name] = {**copy.deepcopy(entry), 'value': copy.deepcopy(value),
                       'source': {'path': policy['source'], 'sha256': digest(root/policy['source']), 'pointer': entry['pointer']}}
    telemetry = policy['target_telemetry']
    enabled = resolve(sensor, telemetry['switch_pointer'])
    availability = resolve(sensor, telemetry['availability_pointer'])
    channels = resolve(sensor, telemetry['registry_pointer'])
    if enabled is not False or availability != 'unavailable' or channels['channels']:
        raise ValueError('Default sensor profile changed; explicitly reconcile the mission-information policy')
    return {'schema': 'g2_mission_information_v1',
            'sources': {name: {'sha256': digest(local_source(root, name))} for name in (POLICY, policy['source'], policy['privilege_source'])},
            'priors': priors, 'model_priors': {},
            'forbidden_features': copy.deepcopy(privileges['never_implicitly_policy_input']),
            'target_telemetry': {'enabled_by_default': enabled, 'availability': availability,
                                 'registered_channels': copy.deepcopy(channels), 'rule': telemetry['rule']},
            'qualification': policy['qualification'], 'operational_ready': False}


def validate(document, root=ROOT):
    """Reject stale values, changed permissions and unregistered mission information."""
    expected = build(root)
    if json.dumps(document, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError('Mission information differs from its source-bound declaration')
    return {'schema': 'g2_mission_information_check_v1', 'priors': len(expected['priors']),
            'model_priors': len(expected['model_priors']), 'target_enabled': False,
            'sources': expected['sources'], 'implementation_sha256': digest(__file__), 'operational_ready': False}


def consumer_context(document, *, target_enabled=False, model_priors=None, root=ROOT):
    """Return a separate metadata context after checking default-profile information access."""
    validate(document, root)
    if type(target_enabled) is not bool:
        raise ValueError('Target telemetry switch must be a boolean')
    if target_enabled:
        raise ValueError('Target telemetry is unavailable in this profile; a switch cannot create an observable channel')
    if model_priors is not None and (type(model_priors) is not dict or model_priors):
        raise ValueError('This profile grants no mission-prior model features; metadata is separate from inference')
    return {'metadata': {name: copy.deepcopy(prior['value']) for name, prior in document['priors'].items()},
            'model_priors': {}, 'target_telemetry_enabled': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--check', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    document = load(args.check) if args.check else build(args.root)
    report = validate(document, args.root)
    context = consumer_context(document, root=args.root)
    if args.output:
        temporary = args.output.with_suffix(args.output.suffix+'.tmp')
        temporary.write_text(json.dumps(document, indent=2, allow_nan=False)+'\n')
        temporary.replace(args.output)
    print(f'Mission information priors={report["priors"]} model_priors={report["model_priors"]} target_enabled={report["target_enabled"]} operational_ready={report["operational_ready"]}', flush=True)
