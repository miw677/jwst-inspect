"""Prepare source-bound factorial controls before generating either intervention."""
import argparse
import ast
import hashlib
import itertools
import os
from pathlib import Path

import yaml

from handoff import canonical, digest, install, load_json
from sensor_configuration import seconds_ns
from sensor_operating_profile import absolute_reference, read_operating_profile


def knob_source(path, name):
    matches = [ast.literal_eval(node.args[1]) for node in ast.walk(ast.parse(Path(path).read_text()))
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'knob'
               and len(node.args) > 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == name]
    if len(matches) != 1:
        raise ValueError(f'Control source knob is absent or ambiguous: {name}')
    return {'value': matches[0], 'source': absolute_reference(path), 'knob': name}


def checked(ref):
    path = Path(ref['path']).resolve()
    if digest(path) != ref['sha256']:
        raise ValueError(f'Control source changed: {path}')
    return path


def read_plan(path):
    plan = load_json(path)
    if plan['schema'] != 'g2_independent_controls_v1':
        raise ValueError('Unknown independent control plan')
    for ref in plan['sources'].values():
        checked(ref)
    if {(row['radiation'], row['damage']) for row in plan['cases'].values()} != set(itertools.product((False, True), repeat=2)) or len(plan['cases']) != 4:
        raise ValueError('Control plan must contain every factorial condition exactly once')
    for name, row in plan['cases'].items():
        if type(row['radiation']) is not bool or type(row['damage']) is not bool or name != f'r{int(row["radiation"])}d{int(row["damage"])}':
            raise ValueError('Control case identity changed')
    for name in ('seed', 'onset_ns', 'horizon_ns', 'sample_period_ns', 'duration_ns'):
        if type(plan[name]) is not int or plan[name] < 0:
            raise ValueError(f'Control parameter must be a nonnegative integer: {name}')
    if not 0 < plan['sample_period_ns'] <= plan['horizon_ns'] or not 0 < plan['duration_ns'] or not plan['onset_ns'] < plan['horizon_ns']:
        raise ValueError('Control timing lies outside its declared horizon')
    if plan['onset_ns']+plan['duration_ns'] > plan['horizon_ns']:
        raise ValueError('Control horizon must include the complete sourced radiation event')
    for name in ('background_cps', 'excess_cps'):
        if type(plan[name]['value']) not in (int, float) or not 0 < plan[name]['value'] < float('inf'):
            raise ValueError('Radiation proxy rates must be positive and finite')
    for name, source, knob in (('background_cps', 'sensor_source', 'PILOT_RAD_BG_CPS'), ('excess_cps', 'event_source', 'PILOT_SHOWER_RAD_CPS')):
        if plan[name] != knob_source(checked(plan['sources'][source]), knob):
            raise ValueError('Radiation rate differs from its declared source')
    registry = yaml.safe_load(checked(plan['sources']['registry']).read_text())
    damage = plan['damage']
    if damage['definition'] != registry['families']['visual'][damage['family']] or damage['band'] != registry['severity_bands'][damage['severity']]:
        raise ValueError('Damage definition differs from its published registry')
    return plan


def prepare(profile, protocol, registry, family, severity, sensor_source, event_source, horizon_ns, onset_ns, output, policy):
    """Derive source identities without authoring geometry, counts or observations."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Control planning requires a new directory before generation')
    operating = read_operating_profile(profile)
    admission = load_json(checked(operating['source_admission']))
    if load_json(protocol) != admission['protocol']:
        raise ValueError('Control protocol differs from the native operating profile')
    faults = yaml.safe_load(Path(registry).read_text())
    definition = faults['families']['visual'][family]
    if definition['injection']['status'] != 'implemented' or severity not in definition['representable_bands']:
        raise ValueError('Damage family/severity has no published implementation')
    if 'holeIndices' not in definition['representation']:
        raise ValueError('This control adapter requires the published face-hole representation')
    native = load_json(checked(operating['source_run']))
    horizons = {round(row['mission']['episode_length_steps']*operating['roles'][role]['binding']['dt_s']*1e9) for role, row in native['arms'].items()}
    if horizons != {horizon_ns}:
        raise ValueError('Controls must preserve the declared native mission horizon')
    sensor_period = seconds_ns(1/knob_source(sensor_source, 'PILOT_SENSOR_HZ')['value'])
    duration = seconds_ns(knob_source(event_source, 'PILOT_SHOWER_DURATION_S')['value'])
    scene = Path(admission['scene']['root'])/admission['protocol']['scene_file']
    plan = {'schema': 'g2_independent_controls_v1', 'sources': {
        'profile': absolute_reference(profile), 'protocol': absolute_reference(protocol),
        'registry': absolute_reference(registry), 'sensor_source': absolute_reference(sensor_source),
        'event_source': absolute_reference(event_source), 'scene': absolute_reference(scene),
        'scene_manifest': absolute_reference(scene.parent/'PUBLICATION_MANIFEST.csv')},
        'seed': int(os.environ.get('G2_CONTROL_SEED', '50')), 'horizon_ns': horizon_ns, 'onset_ns': onset_ns,
        'sample_period_ns': sensor_period, 'duration_ns': duration,
        'background_cps': knob_source(sensor_source, 'PILOT_RAD_BG_CPS'),
        'excess_cps': knob_source(event_source, 'PILOT_SHOWER_RAD_CPS'),
        'damage': {'family': family, 'severity': severity, 'definition': definition, 'band': faults['severity_bands'][severity]},
        'cases': {f'r{int(r)}d{int(d)}': {'radiation': r, 'damage': d} for r, d in itertools.product((False, True), repeat=2)},
        'qualification': 'Independent synthetic count-rate intervention and pre-existing visual face-hole damage; no physical radiation/impact causation, detector calibration or collision-change claim',
        'radiation_model': 'Poisson background plus independently gated excess, integrated over complete sample intervals; solar term intentionally absent from this declared diagnostic model',
        'observable_time_rule': 'Unknown until a separate observation-based analysis establishes observability; event onset is never substituted',
        'implementation_sha256': digest(__file__)}
    output.mkdir(parents=True)
    install(output/'plan.json', plan)
    read_plan(output/'plan.json')
    from native_temporal import enroll
    for case in plan['cases']:
        enroll(profile, protocol, output/case/'run/native', output/case/'enrollment', policy,
               controls=binding(output/'plan.json', case))
    print(f'Independent controls prepared cases={len(plan["cases"])} scene={scene} horizon_ns={horizon_ns} output={output}', flush=True)
    return plan


def binding(path, case):
    plan = read_plan(path)
    if case not in plan['cases']:
        raise ValueError('Unknown independent control case')
    identity = hashlib.sha256(canonical({'plan': digest(path), 'profile': plan['sources']['profile']['sha256']})).hexdigest()
    return {'plan': absolute_reference(path), 'case': case, 'cohort': identity,
            'factors': plan['cases'][case], 'qualification': plan['qualification']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('profile', 'protocol', 'registry', 'sensor-source', 'event-source', 'output', 'policy'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    for key in ('family', 'severity'):
        parser.add_argument(f'--{key}', required=True)
    for key in ('horizon-ns', 'onset-ns'):
        parser.add_argument(f'--{key}', type=int, required=True)
    args = parser.parse_args()
    prepare(args.profile, args.protocol, args.registry, args.family, args.severity, args.sensor_source, args.event_source, args.horizon_ns, args.onset_ns, args.output, args.policy)
