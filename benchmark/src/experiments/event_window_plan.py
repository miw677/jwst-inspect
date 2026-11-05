"""Size unchanged-fidelity event-window probes from matching native evidence."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

from full_flight_launch import load, digest, write, refusal, matching_case, control_evidence


def prepare(cohort, case, probe, output):
    cohort, probe, output = map(lambda p: Path(p).resolve(), (cohort, probe, output))
    reason = refusal(output)
    if reason or output.exists() or output.is_relative_to(cohort) or cohort.is_relative_to(output):
        raise ValueError(reason or 'Event sizing output must be new and separate from the cohort')
    bound = matching_case(cohort, case, probe, probe)
    enrollment = load(probe/'enrollment/enrollment.json')
    control_evidence(probe, enrollment['controls'])
    job = (probe/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Invalid measurement job id')
    accounting = subprocess.check_output(['sacct','-j',job,'--parsable2','--format=JobID,State%40,ExitCode,ElapsedRaw'],text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    exact = [row for row in rows if row['JobID'] == job]
    if len(exact) != 1 or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in rows):
        raise ValueError('Event sizing requires completed successful measurement steps')
    native = load(probe/'run/native/result.json')
    audit = load(probe/'run/audit/summary.json')
    safety = load(probe/'run/safety/summary.json')
    identity = load(probe/'run/audit/identity.json')
    actual = {str(path.relative_to(probe/'run/native')): digest(path) for path in (probe/'run/native').rglob('*') if path.is_file()}
    if actual != identity['source_files'] or not audit['retrospective_policy_passed'] or not safety['all_state_checks_passed'] or safety['native_result_sha256'] != digest(probe/'run/native/result.json'):
        raise ValueError('Measurement integrity or recorded-state audit failed')
    plan = load(cohort/'plan.json')
    for ref in plan['sources'].values():
        if digest(ref['path']) != ref['sha256']:
            raise ValueError('Cohort source changed')
    submission = load(probe/'submission.json')
    repo = Path(submission['environment']['G2_OPERATING_REPO'])
    for name, checksum in load(probe/'run/native-inputs.json')['source'].items():
        if digest(repo/'benchmark/src/temporal'/name) != checksum:
            raise ValueError('Measured native implementation changed')
    size = load(submission['environment']['G2_OPERATING_SIZING'])
    if digest(size['native_harness']['path']) != size['native_harness']['sha256']:
        raise ValueError('Measured harness changed')
    intervals = int(os.environ.get('G2_EVENT_POST_INTERVALS', '1'))
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC','0.10'))
    warmup = float(os.environ.get('GPU_PREFLIGHT_WARMUP_S','60'))
    wall_headroom = float(os.environ.get('G2_OPERATING_WALL_HEADROOM','0.50'))
    if intervals <= 0 or not 0 < headroom < 1 or not math.isfinite(warmup) or warmup < 0 or not math.isfinite(wall_headroom) or wall_headroom <= 0:
        raise ValueError('Invalid event sizing parameters')
    period_floor = min(row['acquisition_period_ns']['minimum'] for row in audit['roles'].values())
    if period_floor <= 0:
        raise ValueError('Measured camera epoch increments must be positive')
    end = plan['onset_ns']+plan['duration_ns']
    target = end+intervals*plan['sample_period_ns']
    steps = math.ceil(target/period_floor)+1
    if target >= plan['horizon_ns'] or any(steps > row['mission']['episode_length_steps'] for row in native['arms'].values()):
        raise ValueError('Requested post-event coverage exceeds the original mission')
    samples = [json.loads(line) for line in (probe/'run/native/gpu_samples.jsonl').read_text().splitlines()]
    peaks = [int(fields[1]) for row in samples for line in row['device_processes'].splitlines() if len(fields := line.split(',')) == 2 and fields[0].strip() == str(row['parent_pid']) and fields[1].strip().isdigit()]
    steady = [row for row in samples if row['monotonic_ns']-samples[0]['monotonic_ns'] >= warmup*1e9]
    if not peaks or not steady:
        raise ValueError('Measurement lacks process-memory or post-warmup samples')
    observed_peak = max(peaks)
    peak = observed_peak
    memory_bootstrap = probe/'configuration/memory-bootstrap.json'
    if memory_bootstrap.exists():
        from event_memory_bootstrap import measure
        retained = load(memory_bootstrap)
        for ref in retained['evidence'].values():
            if digest(ref['path']) != ref['sha256']:
                raise ValueError('Retained memory failure evidence changed')
        failed = Path(retained['evidence']['submission.json']['path']).parent
        verified = measure(failed, probe, cohort, case, size)
        if verified != retained:
            raise ValueError('Retained memory bootstrap no longer verifies')
        peak = max(peak, verified['peak_process_vram_mib'])
    shards = math.ceil(peak/(1-headroom)/size['slice_budget_mib'])
    measured_shards = int(size['gres'].rsplit(':',1)[-1])
    max_shards = int(os.environ.get('GPU_SHARD_MAX_PER_JOB','6'))
    owners = math.floor(max_shards*size['slice_budget_mib']*(1-headroom)/peak)
    total_decisions = sum(row['decisions'] for row in audit['native_execution']['roles'].values())
    if total_decisions != len(native['arms'])*native['probe_steps']:
        raise ValueError('Measured native decision census differs')
    expected_native = native['elapsed_s']*steps/native['probe_steps']
    expected_total = max(float(exact[0]['ElapsedRaw']),native['elapsed_s'])*steps/native['probe_steps']
    reasons = []
    if shards != measured_shards:
        reasons.append('Confirm the calculated grant with a bounded same-case probe before the event-window run')
    if owners != 1 or shards > max_shards:
        reasons.append('Measure a worker ladder or resolve the memory grant before event-window submission')
    output.mkdir(parents=True)
    evidence = {name: {'path': str(probe/name), 'sha256': digest(probe/name)} for name in ('run/native/result.json','run/native/gpu_samples.jsonl','run/audit/summary.json','run/audit/identity.json','run/safety/summary.json','run/controls-audit/summary.json','enrollment/enrollment.json')}
    if memory_bootstrap.exists():
        evidence['configuration/memory-bootstrap.json'] = {'path':str(memory_bootstrap), 'sha256':digest(memory_bootstrap)}
    report = {'schema':'g2_event_window_sizing_v1','case':case,'condition':bound,'measurement_job':job,'evidence':evidence,
              'plan_sha256':digest(cohort/'plan.json'),'implementation_sha256':digest(__file__),
              'event_onset_ns':plan['onset_ns'],'event_end_ns':end,'target_ns':target,'post_intervals':intervals,
              'measured_period_floor_ns':period_floor,'probe_steps':steps,'declared_horizon_ns':plan['horizon_ns'],
              'expected_native_s':expected_native,'expected_total_s':expected_total,'scheduler_minutes':math.ceil(expected_total*(1+wall_headroom)/60),
              'wall_headroom_fraction':wall_headroom,'peak_process_vram_mib':peak,'memory_headroom_fraction':headroom,
              'observed_peak_process_vram_mib':observed_peak,'memory_rule':'Maximum verified same-case native PID peak, including a retained budget failure when present',
              'selected_shards':shards,'measured_shards':measured_shards,'feasible_owners_at_user_ceiling':owners,
              'shared_device_util_median':statistics.median(float(row['sample'].split(',')[1]) for row in steady),
              'sizing_prerequisites_met':not reasons,'blockers':reasons,'submitted':False,
              'acceptance_required':'Both arms must retain before, during and complete post-event samples, exact control counts, restored damage state, and passing temporal/state audits; estimated steps alone do not prove coverage',
              'qualification':'Case-specific extrapolation from a bounded prefix; shared device utilization includes co-tenants, and no full-flight or observability claim'}
    write(output/'report.json',report)
    (output/'accounting.txt').write_text(accounting)
    print(f'Event sizing case={case} steps={steps} grant_shards={shards} measured_shards={measured_shards} expected_total_s={expected_total} blockers={reasons} output={output}',flush=True)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('cohort','probe','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--case',required=True)
    args=parser.parse_args()
    prepare(args.cohort,args.case,args.probe,args.output)
