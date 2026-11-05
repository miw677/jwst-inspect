"""Use a retained native budget failure only to size a confirmation probe."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess

from full_flight_launch import digest, load, matching_case


def measure(attempt, prior, cohort, case, size):
    """Verify failed-run identity and derive a larger bounded-probe grant."""
    attempt = Path(attempt).resolve()
    matching_case(cohort, case, prior, attempt)
    identity = load(attempt/'launch-identity.json')
    spec = load(attempt/'submission.json')
    old = load(prior/'submission.json')
    for path in (attempt/'submission.json', attempt/'configuration/sizing.json', attempt/'enrollment/enrollment.json'):
        if identity['files'].get(str(path)) != digest(path):
            raise ValueError('Failed measurement configuration changed')
    failed_size = load(attempt/'configuration/sizing.json')
    for key in ('code_sha', 'source_tree', 'native_harness', 'device_uuid', 'slice_budget_mib', 'resolution', 'samples_per_pixel'):
        if failed_size[key] != size[key]:
            raise ValueError(f'Failed measurement identity differs: {key}')
    for key in ('G2_OPERATING_CONTAINER', 'G2_OPERATING_HARNESS', 'G2_OPERATING_RUNTIME', 'G2_OPERATING_FACTORY', 'G2_OPERATING_SCENE', 'G2_OPERATING_PROTOCOL', 'G2_OPERATING_PROFILE', 'G2_SCHEMA_CACHE_ENTRIES'):
        if spec['environment'].get(key) != old['environment'].get(key):
            raise ValueError(f'Failed measurement environment differs: {key}')
    inputs = load(attempt/'run/native-inputs.json')
    for key in ('source', 'harness_sha256', 'profile_sha256'):
        if inputs[key] != load(prior/'run/native-inputs.json')[key]:
            raise ValueError(f'Failed native input differs: {key}')
    job = (attempt/'job_id.txt').read_text().strip()
    if not job.isdecimal():
        raise ValueError('Invalid failed measurement job')
    accounting = subprocess.check_output(['sacct', '-j', job, '--parsable2', '--format=JobID,State%40,ExitCode,ElapsedRaw'], text=True)
    rows = list(csv.DictReader(accounting.splitlines(), delimiter='|'))
    exact = [row for row in rows if row['JobID'] == job]
    if len(exact) != 1 or exact[0]['State'] != 'FAILED' or exact[0]['ExitCode'] == '0:0':
        raise ValueError('Memory bootstrap requires a terminal failed job')
    breach = load(attempt/'run/native/gpu-budget-exceeded.json')
    samples = [json.loads(line) for line in (attempt/'run/native/gpu_samples.jsonl').read_text().splitlines()]
    match = [row for row in samples if row['monotonic_ns'] == breach['monotonic_ns'] and row['parent_pid'] == breach['parent_pid'] and row['device_processes'] == breach['device_processes']]
    peaks = [float(fields[1]) for row in samples for line in row['device_processes'].splitlines() if len(fields := line.split(',')) == 2 and fields[0].strip() == str(row['parent_pid']) and fields[1].strip().isdigit()]
    budget = int(failed_size['gres'].rsplit(':', 1)[-1])*size['slice_budget_mib']
    if len(match) != 1 or not peaks or breach['budget_mib'] != budget or not breach['process_mib'] > budget or any(row['sample'].split(',')[0].strip() != size['device_uuid'] for row in samples):
        raise ValueError('Budget failure lacks matching native PID and device telemetry')
    peak = max(peaks)
    headroom = float(os.environ.get('GPU_PREFLIGHT_VRAM_HEADROOM_FRAC', '0.10'))
    ceiling = int(os.environ.get('GPU_SHARD_MAX_PER_JOB', '6'))
    if not 0 < headroom < 1:
        raise ValueError('Invalid memory headroom')
    shards = math.ceil(peak/(1-headroom)/size['slice_budget_mib'])
    if not int(failed_size['gres'].rsplit(':', 1)[-1]) < shards <= ceiling:
        raise ValueError('Measured memory cannot support a larger member confirmation grant')
    refs = ('launch-identity.json', 'submission.json', 'configuration/sizing.json', 'enrollment/enrollment.json', 'run/native-inputs.json', 'run/native/gpu-budget-exceeded.json', 'run/native/gpu_samples.jsonl', 'run/native/native-failure.json')
    return {'schema':'g2_event_memory_bootstrap_v1', 'job_id':job, 'peak_process_vram_mib':peak, 'selected_shards':shards,
            'memory_headroom_fraction':headroom, 'accounting':accounting, 'confirmation_required':True,
            'evidence':{name:{'path':str(attempt/name), 'sha256':digest(attempt/name)} for name in refs}}
