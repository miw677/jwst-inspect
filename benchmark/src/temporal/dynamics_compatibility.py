"""Compare verified native declarations with the sealed dynamics reference field by field."""
import argparse
import ast
from pathlib import Path

from dynamics_reference import audit_reference, digest
from handoff import install
from sensor_configuration import DEFAULT_SOURCES, NativeSources


def packet_fields(native, method="target_state"):
    tree = ast.parse(native.paths['solver'].read_text())
    methods = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == method]
    if len(methods) != 1:
        raise ValueError('Native target_state declaration is absent or ambiguous')
    returns = [node.value for node in ast.walk(methods[0]) if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)]
    if len(returns) != 1:
        raise ValueError('Native packet declaration is absent or ambiguous')
    return {ast.literal_eval(key): value for key, value in zip(returns[0].keys, returns[0].values) if key is not None}


def audit_compatibility(sources=DEFAULT_SOURCES):
    native, reference = NativeSources(sources), audit_reference()
    contract, fields = reference['contract'], packet_fields(native)
    conventions, forces = contract['conventions'], contract['force_model']
    model = native.document('encounter')['model']
    rows = []

    def add(field, expected, actual, status, reason, source='solver'):
        rows.append({'field': field, 'reference': expected, 'native': actual, 'status': status, 'reason': reason,
                     'reference_evidence': reference['reference'], 'native_evidence': native.config['files'][source]})

    axes, origin, units = (ast.literal_eval(fields[key]) for key in ('frame', 'origin', 'units'))
    add('time.scale', conventions['time_scale'], ast.unparse(fields.get('tdb_et_s')), 'matched_declaration' if conventions['time_scale'] == 'TDB' and ast.dump(fields['et']) == ast.dump(fields['tdb_et_s']) else 'unresolved', 'The packet declares ET and TDB from the same expression; this does not validate UTC conversion')
    add('frame.axes', conventions['inertial'], axes, 'matched_declaration' if axes == 'ECLIPJ2000' and 'J2000 mean ecliptic and equinox' in conventions['inertial'] else 'unresolved', 'Compare inertial axes separately from origin and numerical residuals')
    add('frame.origin', conventions['inertial'], origin, 'conversion_required' if origin == 'SSB' and 'sun-centred' in conventions['inertial'] else 'unresolved', 'Subtract a source-bound Sun state at the same epoch for absolute states; relative vectors cancel the common origin')
    add('units', conventions['units'], units, 'matched_declaration' if conventions['units'] == 'metres, seconds' and units == 'm,m/s,kg,s,rad' else 'unresolved', 'Native position and time declarations use SI units')
    add('frame.rotation', conventions['rotation_matrix'], ast.unparse(fields['body_to_inertial']), 'numerical_validation_required', 'Validate active column rotations, orthogonality and independently recorded camera mounting')
    add('frame.quaternion', conventions['quaternion'], None, 'conversion_required', 'Native packets supply matrices; any receiving quaternion must declare its ordering explicitly')
    add('state.origin', contract['relative_state'], ast.unparse(packet_fields(native, 'state')['relative_com_state']), 'numerical_validation_required', 'Keep body origin and COM separate, including moving COM and frame-rate terms')
    for field, expected, token, reference_token, reason in (
        ('force.srp', forces['inspector_radiation'], 'box-projected SRP', 'cannonball', 'Different projected-area models require a matched-model reference or quantified discrepancy'),
        ('force.thrust', forces['thrust'], 'finite cold gas', 'held inertially', 'Finite body-mounted actuator dynamics are not a held-inertial reference burn')):
        add(field, expected, model, 'different_model' if token in model and reference_token in expected else 'unresolved', reason, 'encounter')
    add('force.gravity', forces['gravity_form'], model, 'numerical_validation_required', 'Compare source centers, gravity constants and differential-force residuals on matched states', 'encounter')
    add('force.target_acceleration', forces['target_non_gravitational'], None, 'unresolved', 'Native target acceleration must be reconciled with each reference window; a declaration alone cannot establish equivalence')
    unresolved = [row['field'] for row in rows if row['status'] != 'matched_declaration']
    status = 'different_models' if any(row['status'] == 'different_model' for row in rows) else 'unresolved' if unresolved else 'declarations_compatible'
    return {'schema': 'g2_dynamics_compatibility_v1', 'reference': reference['reference'], 'sources': native.identity,
            'implementation_sha256': digest(__file__), 'rows': rows, 'status': status, 'unresolved': unresolved,
            'receiver_dynamics_validated': False, 'native_executed': False,
            'qualification': 'Verified source declarations only; no receiving binding, trajectory convergence or safety acceptance is granted'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=DEFAULT_SOURCES)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit_compatibility(args.sources)
    install(args.output, report)
    print(f'Compatibility status={report["status"]} unresolved={report["unresolved"]} output={args.output}', flush=True)


if __name__ == '__main__':
    main()
