"""Execute one enrolled arm without presenting it as a completed pair."""
import os
from pathlib import Path

from handoff import digest, install, load_json


def select(protocol):
    """Require an explicit enrolled role for the separate-arm harness."""
    role = os.environ.get('G2_NATIVE_ARM')
    if role not in protocol['arms']:
        raise ValueError('G2_NATIVE_ARM must name one enrolled protocol arm')
    return (role,)


def record(args, report):
    """Persist the native outcome separately from paired scientific acceptance."""
    role, = select(load_json(args.protocol))
    if set(report['arms']) != {role}:
        raise ValueError('Separate-arm outcome differs from selected role')
    root = Path(args.output)
    status = load_json(root/role/'native/status.json')
    callbacks = load_json(root/role/'factorial-activity/receipt.json')
    controls = load_json(root/role/'controls/result.json')
    expected = args.probe_steps if args.probe_steps is not None else report['full_episode_steps']
    if status['saved_rows'] != expected or controls['decisions'] != expected or callbacks['spans'] != expected or callbacks['failed']:
        raise ValueError('Separate-arm execution omitted required decisions or failed callbacks')
    if callbacks['trace_sha256'] != digest(root/role/'factorial-activity/spans.jsonl'):
        raise ValueError('Separate-arm callback evidence changed')
    install(root/'arm-result.json', {'schema':'g2_separate_arm_capture_v1', 'role':role,
        'native_outcome':report, 'decisions':expected, 'full_horizon':args.probe_steps is None,
        'paired_acceptance':False, 'mission_success':status['latest']['task_success'],
        'implementation_sha256':digest(__file__), 'enrollment_sha256':digest(os.environ['G2_TEMPORAL_ENROLLMENT']),
        'status_sha256':digest(root/role/'native/status.json'), 'callback_sha256':digest(root/role/'factorial-activity/receipt.json')})
    print(f'Separate arm captured role={role} decisions={expected} paired_acceptance={False}', flush=True)


def adapt(source):
    """Keep paired execution unchanged and bind a distinct capture-only endpoint."""
    from prepare_live_delivery import replace
    source = replace(source, "        for role in ('challenge', 'healthy_control'):",
                     '        from native_separate_arm import select, record\n        for role in select(protocol):')
    source = replace(source, "        install(args.output / 'result.json', report)\n        from group3_pilot_review import review, write_review\n        write_review(args.output / 'review', review(args.output))", '        record(args, report)')
    start = "            if args.probe_steps is None:\n                review = json.loads((args.output / 'review/report.json').read_text())"
    end = "                    return 2"
    begin = source.index(start)
    finish = source.index(end, begin) + len(end)
    source = replace(source, source[begin:finish], "            if not (args.output / 'arm-result.json').exists():\n                raise ValueError('Separate-arm capture receipt missing')")
    return source
