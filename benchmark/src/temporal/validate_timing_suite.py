"""Measure native timing controls, fresh reuse and matched input conditions."""
import csv
from pathlib import Path
import tempfile

from camera_events import read_camera_receipt, reference
from group3_frame_timing import journal
from handoff import digest, install, load_json, verify_reference
from native_timing_suite import read_plan
from validate_live_delivery import run as audit_delivery


def frames(root):
    """Read restricted source poses only for the matched-input audit."""
    clock = load_json(root / 'source_camera/identity.json')['clock']
    rows = {}
    for path in (root / 'source_camera').glob('capture_*.json'):
        receipt = read_camera_receipt(reference(path, root), root=root, clock=clock)
        event = load_json(verify_reference(receipt['events'][0], root))
        callback = load_json(verify_reference(event['evidence'], root))
        pair = load_json(verify_reference(callback['capture'], root))
        frame = load_json(verify_reference(pair['restricted_frame'], root))
        step = frame['control_step']
        if step in rows:
            raise ValueError('Timing case duplicated a source step')
        rows[step] = {'frame': frame, 'acquisition_ns': receipt['acquisition_ns']}
    return rows


def check_coverage(case, report, rows):
    """Require actual native execution of the declared causal paths."""
    if case == 'normal' and (report['inferences'] != report['captures'] or report['decision_status'] != {'available': report['decisions']}):
        raise ValueError('Normal control did not consume every current image')
    if case == 'all_loss' and (report['inferences'] or report['packet_status'] != {'dropped': report['captures']} or any(row['received'] for row in rows)):
        raise ValueError('Total-loss control exposed an image or omitted a drop')
    if case == 'capture_gap' and (report['reused'] == 0 or not any(not row['captured'] and row['reused'] for row in rows)):
        raise ValueError('Capture-gap control did not exercise real fresh-image reuse')
    if case == 'jitter_loss' and (not report['delayed_inferences'] or not report['packet_status'].get('dropped') or not report['decision_status'].get('stale')):
        raise ValueError('Timing stimulus did not exercise delayed inference, loss and stale rejection')


def run(root, output):
    """Audit every native case and compare all shared acquisition poses on CUDA."""
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Native timing comparison requires one scheduled CUDA device')
    root, output = Path(root).resolve(), Path(output).resolve()
    completed = load_json(root / 'result.json')
    if completed['schema'] != 'g2_native_timing_suite_run_v1' or not completed['runtime_executed']:
        raise ValueError('Timing suite has no completed native execution')
    plan_path = Path(completed['plan'])
    if digest(plan_path) != completed['plan_sha256']:
        raise ValueError('Timing suite plan changed since execution')
    plan = read_plan(plan_path)
    if set(completed['cases']) != set(plan['cases']):
        raise ValueError('Native timing suite omitted a declared case')
    output.mkdir(parents=True, exist_ok=True)
    reports, rows, pose_sets, matched = {}, [], {}, {}
    for case, result_ref in completed['cases'].items():
        native = load_json(verify_reference(result_ref, root))
        case_root = root / case
        reports[case] = audit_delivery(case_root, output / case, require_inference=case != 'all_loss')
        pose_sets[case] = {}
        settings = load_json(case_root / 'admission.json')['settings']
        for role, report in reports[case]['roles'].items():
            arm = case_root / role
            decisions, progress = journal(arm / 'delivery/decisions'), journal(arm / 'progress')
            policy = load_json(arm / 'delivery/policy.json')
            case_rows = []
            for decision, event in zip(decisions, progress, strict=True):
                expected_capture = decision['step'] % settings['capture_every'] == 0
                if event['captured'] != expected_capture:
                    raise ValueError('Actual capture cadence differs from its declared case')
                age = decision['selection']['age_ns']
                row = {'case': case, 'role': role, 'step': decision['step'], 'status': decision['selection']['status'],
                       'captured': event['captured'], 'received': decision['received_image_id'] is not None,
                       'inference': decision['model_called'], 'reused': decision['received_image_id'] is not None and not decision['model_called'],
                       'age_ns': age, 'max_age_ns': policy['max_age_ns']['value'],
                       'alignment_budget_ns': policy['alignment_budget_ns'], 'alignment_qualified': False}
                if row['received'] and (age is None or age > row['max_age_ns']):
                    raise ValueError('Controller consumed a source outside its declared freshness limit')
                case_rows.append(row)
            if len(case_rows) != native['probe_steps']:
                raise ValueError('Timing case ended before its declared full prefix')
            check_coverage(case, report, case_rows)
            rows.extend(case_rows)
            packets = load_json(arm / 'delivery/outcomes.json')['packets']
            residual = torch.tensor([p['delivery_ns']-p['scheduled_arrival_ns'] for p in packets if p['delivery_ns'] is not None], dtype=torch.int64, device='cuda')
            if residual.numel() and bool((residual < 0).any()):
                raise ValueError('Native delivery preceded its scheduled time')
            report['queue_overshoot_ns'] = {'minimum': residual.min().item(), 'maximum': residual.max().item()} if residual.numel() else None
            report['missing_captures'] = sum(not row['captured'] for row in case_rows)
            report['fresh_reuse_during_gap'] = sum(not row['captured'] and row['reused'] for row in case_rows)
            pose_sets[case][role] = frames(arm)
        print(f'Timing control audited case={case} counts={reports[case]["roles"]}', flush=True)
    baseline = pose_sets['normal']
    for case, roles in pose_sets.items():
        matched[case] = {}
        for role, samples in roles.items():
            original = baseline[role]
            left, right = [], []
            for step, sample in samples.items():
                reference_sample = original[step]
                for key in ('seed', 'dt_s', 'camera_calibration', 'camera_in_body_transform', 'source_camera_prim', 'scene', 'factory_sha256', 'phase'):
                    if sample['frame'][key] != reference_sample['frame'][key]:
                        raise ValueError(f'Timing comparison changed a matched source: {case}/{role}/{key}')
                if sample['acquisition_ns'] != reference_sample['acquisition_ns']:
                    raise ValueError('Timing case changed the acquisition clock grid')
                left.append(sample['frame']['camera_world_transform_gt'])
                right.append(reference_sample['frame']['camera_world_transform_gt'])
            residual = (torch.tensor(left, device='cuda', dtype=torch.float64)-torch.tensor(right, device='cuda', dtype=torch.float64)).abs()
            matched[case][role] = {'shared_captures': len(left), 'max_camera_transform_difference': residual.max().item(), 'identical': bool((residual == 0).all())}
    result = {'schema': 'g2_native_timing_qualification_v1', 'cases': reports, 'matched': matched,
              'passed': all(row['identical'] for case in matched.values() for row in case.values()),
              'implementation_sha256': digest(__file__), 'native_result': reference(root / 'result.json', root),
              'plan_sha256': completed['plan_sha256'], 'sensor_calibrated': False, 'alignment_budget_frozen': False,
              'operational_ready': False, 'scope': 'Native software timing controls; operating sensor assumptions remain unqualified'}
    with tempfile.NamedTemporaryFile(mode='w', dir=output, delete=False, newline='') as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    target = output / 'decisions.csv'
    if target.exists() and digest(target) != digest(temporary):
        temporary.unlink()
        raise ValueError('Native timing comparison changed on resume')
    temporary.replace(target)
    install(output / 'summary.json', result)
    print(f'Timing suite passed={result["passed"]} cases={len(reports)} decisions={len(rows)} output={output}', flush=True)
    return result
