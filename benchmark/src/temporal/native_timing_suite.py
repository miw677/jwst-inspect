"""Prepare source-bound timing controls and execute them in one native scene owner."""
import argparse
import copy
import os
from pathlib import Path
import time
import traceback

from camera_events import reference
from handoff import digest, install, keys, load_json, verify_reference
from sensor_configuration import read_settings
from sensor_effects import delivery_parameters


def adapt_suite(name, source):
    """Replace only the pinned paired-arm loop; retain native startup and controller gates."""
    from prepare_live_delivery import replace
    if name == 'run_group3_pilot.py':
        source = replace(source, '    uuid, budget = allocation()', '    from native_timing_suite import admit_cases\n    admit_cases(args)\n    uuid, budget = allocation()')
        source = replace(source, '        stack.callback(application.close)', '        from native_timing_suite import native_shutdown\n        stack.push(native_shutdown(application, args.output))')
        begin, end = '        outcomes = {}\n', '        return report\n'
        if source.count(begin) != 1 or source.count(end) != 1:
            raise ValueError('Pinned native suite integration point changed')
        left, rest = source.split(begin)
        _, right = rest.split(end)
        source = left + '        from native_timing_suite import execute_cases\n        return execute_cases(args, admission, native, environment, controller, capture, model, stage, exposure, monitor, run_arm)\n' + right
        source = replace(source, 'input_root=args.output,', "input_root=getattr(args, 'capture_input_root', args.output),")
    return source


def native_shutdown(application, output):
    """Retain the original error before Kit shutdown and preserve its exit status."""
    def close(kind, error, trace):
        if error is not None:
            install(output / 'native-failure.json', {'type': kind.__name__, 'error': str(error), 'traceback': ''.join(traceback.format_exception(kind, error, trace))})
            traceback.print_exception(kind, error, trace)
        application.close(exit_code=1 if error is not None else 0)
    return close


def admit_cases(args):
    """Run each unchanged admission gate before Kit alters package discovery paths."""
    from group3_pilot_inputs import inspect_inputs
    plan_path = Path(os.environ['G2_TIMING_SUITE']).resolve()
    plan = read_plan(plan_path)
    directory = args.output / 'case-admissions'
    directory.mkdir()
    for name, configuration in plan['cases'].items():
        case_args = copy.copy(args)
        case_args.output = args.output / name
        case_args.protocol = verify_reference(configuration['protocol'], plan_path.parent)
        report = inspect_inputs(case_args)
        install(directory / f'{name}.json', report)
        if report['problems']:
            raise ValueError(f'Timing case admission failed: {report["problems"]}')
    install(directory / 'identity.json', {'plan_sha256': digest(plan_path), 'reports': {name: digest(directory / f'{name}.json') for name in plan['cases']}})


def sourced(path, pointer, value, units, reason):
    return {'value': value, 'source': 'protocol', 'evidence': {'path': str(path), 'sha256': digest(path)},
            'pointer': pointer, 'units': units, 'reason': reason}


def prepare(protocol_path, specification, output):
    """Bind control values to explicit benchmark assumptions without claiming sensor calibration."""
    protocol_path, specification, output = map(lambda p: Path(p).resolve(), (protocol_path, specification, output))
    output.mkdir(parents=True, exist_ok=True)
    protocol, spec = load_json(protocol_path), load_json(specification)
    if digest(spec['settings']['path']) != spec['settings']['sha256']:
        raise ValueError('Timing source settings changed')
    original = read_settings(protocol_path.parent / protocol['settings'])
    timing = read_settings(spec['settings']['path'])
    values = delivery_parameters(timing)
    gap = int(os.environ.get('G2_TIMING_CAPTURE_MULTIPLIER', '2'))
    if gap <= 1 or original['capture_every']['value'] != 1:
        raise ValueError('Capture-gap control needs a dense original stream and a multiplier above one')
    normal = {**values, 'latency_ns': 0, 'latency_jitter_ns': 0, 'dropout_probability': 0.0}
    cases = {'normal': {'timing': normal, 'capture_every': original['capture_every']['value']},
             'jitter_loss': {'timing': values, 'capture_every': original['capture_every']['value']},
             'all_loss': {'timing': {**normal, 'dropout_probability': 1.0}, 'capture_every': original['capture_every']['value']},
             'capture_gap': {'timing': normal, 'capture_every': original['capture_every']['value']*gap}}
    assumptions = {'schema': 'g2_native_timing_controls_v1', 'cases': cases,
                   'source_protocol': {'path': str(protocol_path), 'sha256': digest(protocol_path)},
                   'source_specification': {'path': str(specification), 'sha256': digest(specification)},
                   'capture_multiplier': gap, 'endpoint_controls': 'Zero delay/jitter/loss and total loss are arithmetic endpoints, not detector estimates',
                   'qualification': 'development_native_probe', 'alignment_budget_frozen': False}
    assumptions_path = output / 'assumptions.json'
    install(assumptions_path, assumptions)
    rows = {}
    for name, case in cases.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        settings = copy.deepcopy(original)
        settings['capture_every'] = sourced(assumptions_path, f'/cases/{name}/capture_every', case['capture_every'], 'control_steps', 'Declared capture-gap stimulus; unchanged fidelity on every acquired frame')
        install(directory / 'settings.json', {'schema': 'g2_resolved_settings_v1', 'settings': settings})
        selection = load_json(verify_reference(protocol['view_selection_evidence'], protocol_path.parent))
        install(directory / 'view-selection.json', selection)
        configured = {**protocol, 'settings': 'settings.json', 'view_selection_evidence': reference(directory / 'view-selection.json', directory)}
        install(directory / 'protocol.json', configured)
        effects = {key: sourced(assumptions_path, f'/cases/{name}/timing/{key}', value, timing[key]['units'], 'Source-derived diagnostic stimulus or explicit endpoint; no operating sensor claim') for key, value in case['timing'].items()}
        install(directory / 'delivery.json', {'schema': 'g2_resolved_settings_v1', 'settings': effects})
        configured_spec = {**spec, 'settings': {'path': str(directory / 'delivery.json'), 'sha256': digest(directory / 'delivery.json')}}
        install(directory / 'spec.json', configured_spec)
        rows[name] = {'protocol': reference(directory / 'protocol.json', output), 'specification': reference(directory / 'spec.json', output)}
    plan = {'schema': 'g2_native_timing_suite_v1', 'assumptions': reference(assumptions_path, output), 'cases': rows}
    install(output / 'suite.json', plan)
    print(f'Timing cases prepared cases={list(rows)} source_protocol={protocol_path} calibration_frozen={False}', flush=True)
    return plan


def read_plan(path):
    path = Path(path).resolve()
    plan = load_json(path)
    keys(plan, ('schema', 'assumptions', 'cases'), 'native timing plan')
    if plan['schema'] != 'g2_native_timing_suite_v1':
        raise ValueError('Unknown native timing plan')
    assumptions = load_json(verify_reference(plan['assumptions'], path.parent))
    if set(plan['cases']) != set(assumptions['cases']):
        raise ValueError('Timing suite omitted a declared control')
    for ref in (assumptions['source_protocol'], assumptions['source_specification']):
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Timing suite source changed')
    for row in plan['cases'].values():
        for ref in row.values():
            verify_reference(ref, path.parent)
    source_spec = load_json(assumptions['source_specification']['path'])
    for name, row in plan['cases'].items():
        if not name.isidentifier():
            raise ValueError('Timing case needs a simple identifier')
        protocol_path = verify_reference(row['protocol'], path.parent)
        settings = read_settings(protocol_path.parent / load_json(protocol_path)['settings'])
        spec = load_json(verify_reference(row['specification'], path.parent))
        if digest(spec['settings']['path']) != spec['settings']['sha256']:
            raise ValueError('Case delivery settings changed')
        expected = assumptions['cases'][name]
        if settings['capture_every']['value'] != expected['capture_every'] or delivery_parameters(read_settings(spec['settings']['path'])) != expected['timing']:
            raise ValueError('Timing case differs from its declared stimulus')
        if any(spec[key] != source_spec[key] for key in source_spec if key != 'settings'):
            raise ValueError('Timing case changed sensor qualification or age budgets')
    return plan


def execute_cases(args, admission, native, environment, controller, capture, model, stage, exposure, monitor, run_arm):
    """Reuse one real native context while resetting each declared case and arm."""
    from group3_pilot_inputs import read_protocol
    from group3_pilot_review import review, write_review
    from group3_pilot_scene import apply_condition, build_views
    plan_path = Path(os.environ['G2_TIMING_SUITE']).resolve()
    plan = read_plan(plan_path)
    admitted = load_json(args.output / 'case-admissions/identity.json')
    if admitted['plan_sha256'] != digest(plan_path):
        raise ValueError('Timing plan changed after native admission')
    started = time.monotonic()
    summaries = {}
    for name, configuration in plan['cases'].items():
        case_args = copy.copy(args)
        case_args.output, case_args.capture_input_root = args.output / name, args.output
        case_args.protocol = verify_reference(configuration['protocol'], plan_path.parent)
        case_args.output.mkdir()
        protocol, values, policy = read_protocol(case_args.protocol, args.scene)
        original = admission['settings']
        if any(values[key] != original[key] for key in original if key != 'capture_every'):
            raise ValueError('Timing case changed a non-timing workload parameter')
        admission_path = args.output / 'case-admissions' / f'{name}.json'
        if digest(admission_path) != admitted['reports'][name]:
            raise ValueError('Case admission changed after native startup')
        case_admission = load_json(admission_path)
        if case_admission['problems']:
            raise ValueError(f'Timing case admission failed: {case_admission["problems"]}')
        install(case_args.output / 'admission.json', case_admission)
        install(case_args.output / 'started.json', {**load_json(args.output / 'started.json'), 'timing_case': name})
        os.environ['G2_LIVE_DELIVERY_SPEC'] = str(verify_reference(configuration['specification'], plan_path.parent))
        native.group2_capture_every = values['capture_every']
        model.ledger_directory = case_args.output / 'model-ledger'
        model.ledger_directory.mkdir()
        outcomes, case_started = {}, time.monotonic()
        for role, preset in protocol['arms'].items():
            monitor.check_budget()
            root = case_args.output / role
            root.mkdir()
            native.out_dir, native.run_id = str(root / 'native'), f'{args.output.name}-{name}-{role}'
            condition = apply_condition(stage, native.scene_metadata, preset, exposure[preset])
            views = build_views(stage, native.scene_metadata, protocol, args.scene, root, case_args.protocol)
            install(root / 'condition.json', condition)
            print(f'Timing case start case={name} role={role} capture_every={native.group2_capture_every} persistent_scene={True}', flush=True)
            outcomes[role] = run_arm(native, environment, controller, capture, model, case_args, root, views, policy, protocol, monitor)
        report = {'schema': 'g2_group3_pilot_run_v1', 'arms': outcomes, 'elapsed_s': time.monotonic()-case_started,
                  'probe_steps': args.probe_steps, 'full_episode_steps': values['max_steps'], 'runtime_executed': True,
                  'pilot_accepted': False, 'dynamics_validated': False, 'timing_case': name}
        install(case_args.output / 'result.json', report)
        write_review(case_args.output / 'review', review(case_args.output))
        summaries[name] = reference(case_args.output / 'result.json', args.output)
        install(case_args.output / 'completed.json', {'result': summaries[name], 'plan_sha256': digest(plan_path), 'implementation_sha256': digest(__file__)})
        print(f'Timing case complete case={name} elapsed_s={report["elapsed_s"]} full_flight={False}', flush=True)
    report = {'schema': 'g2_native_timing_suite_run_v1', 'cases': summaries, 'plan': str(plan_path), 'plan_sha256': digest(plan_path),
              'elapsed_s': time.monotonic()-started, 'implementation_sha256': digest(__file__), 'persistent_native_owners': 1,
              'runtime_executed': True, 'sensor_calibrated': False, 'alignment_budget_frozen': False, 'pilot_accepted': False}
    install(args.output / 'result.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--specification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.protocol, args.specification, args.output)
