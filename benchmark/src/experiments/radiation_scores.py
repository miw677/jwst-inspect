"""Fit and apply an observation-only radiation threshold on an allocated CUDA device."""
import argparse
import csv
import fcntl
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import tempfile
import subprocess

import radiation_runtime

from observability_admission import assess, read_bound
from flight_acceptance import sha, write, refusal


def checked_admission(path):
    report = json.loads(Path(path).read_bytes())
    if report.get('schema') != 'g2_observability_admission_v1' or report.get('modality') != 'radiation':
        raise ValueError('Radiation scoring requires its calibration admission report')
    if report.get('input_admitted') is not True or report.get('integrity_errors') or report.get('reasons'):
        raise ValueError('Radiation scoring refuses ineligible calibration/evaluation inputs')
    return report


def protocol(path):
    data = Path(path).read_bytes()
    value = json.loads(data)
    if value.get('schema') != 'g2_radiation_score_protocol_v1' or value.get('statistic') != 'causal_window_mean':
        raise ValueError('Unsupported radiation score protocol')
    if value.get('comparison') != 'strictly_greater' or value.get('quantile_interpolation') != 'higher':
        raise ValueError('Protocol must specify strict exceedance of the higher empirical quantile')
    if not isinstance(value.get('channel'), str) or not value['channel']:
        raise ValueError('Protocol requires a declared observation channel')
    for key in ('tail_probability', 'minimum_valid_history'):
        row = value[key]
        if row.get('source') != 'protocol' or not isinstance(row.get('rationale'), str) or not row['rationale'].strip():
            raise ValueError(f'{key} requires an explicit protocol rationale')
    alpha = value['tail_probability']['value']
    count = value['minimum_valid_history']['value']
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('Tail probability must be finite and between zero and one')
    if type(count) is not int or count <= 0:
        raise ValueError('Minimum valid history must be a positive integer')
    from detector_protocol_freeze import verify
    verify(value)
    return value, sha(data)


def device():
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Radiation scoring requires a measured Slurm GPU allocation')
    subprocess.run(['jwst-gpu-preflight', 'check', '--record', os.environ['G2_RAD_SIZING'],
                    '--identity', f'scorer_sha256={sha(Path(__file__).read_bytes())}',
                    '--identity', f'runtime_sha256={sha(Path(radiation_runtime.__file__).read_bytes())}'], check=True)
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError(f'Radiation scoring requires one visible CUDA device; detected={torch.cuda.device_count()}')
    batch = int(os.environ['G2_RAD_BATCH_ROWS'])
    if batch <= 0:
        raise ValueError('G2_RAD_BATCH_ROWS must be positive and selected by the workload probe')
    gpu = torch.cuda.get_device_properties(0)
    print(f'Radiation device name={gpu.name} vram_bytes={gpu.total_memory} cuda={torch.version.cuda} batch_rows={batch} job={os.environ["SLURM_JOB_ID"]}', flush=True)
    return torch, batch, radiation_runtime.allocation(torch)


def validate_window(record, channel_name):
    """Validate observation metadata without fitting or computing a score."""
    if type(record.get('decision_ns')) is not int or record['decision_ns'] < 0:
        raise ValueError('Decision time must be a nonnegative integer')
    observations, history = record.get('observations'), record.get('history_mask')
    if not isinstance(observations, list) or not observations or not isinstance(history, list) or len(history) != len(observations):
        raise ValueError('History mask and observations require matching nonempty lists')
    for present, slot in zip(history, observations, strict=True):
        if type(present) is not bool or present != (slot is not None):
            raise ValueError('History mask must be boolean and match observation padding')
        if slot is None:
            continue
        if not isinstance(slot, dict) or not isinstance(slot.get('telemetry'), dict):
            raise ValueError('Observation telemetry must be an object')
        channel = slot['telemetry'].get(channel_name)
        if not isinstance(channel, dict) or type(channel.get('valid')) is not bool:
            raise ValueError('Protocol channel requires an explicit boolean validity flag')
        values = channel.get('values')
        if not channel['valid']:
            if values is not None:
                raise ValueError('Invalid radiation observations must carry null values')
        elif not isinstance(values, list) or len(values) != 1 or type(values[0]) not in (int, float) or not math.isfinite(values[0]) or values[0] < 0:
            raise ValueError('Radiation observations must be finite nonnegative numeric scalars')


def score_batch(torch, records, spec):
    values, masks = [], []
    for record in records:
        validate_window(record, spec['channel'])
        observed, valid = [], []
        for slot in record['observations']:
            channel = slot['telemetry'][spec['channel']] if slot is not None else None
            usable = channel is not None and channel['valid']
            observed.append(channel['values'][0] if usable else 0)
            valid.append(usable)
        values.append(observed)
        masks.append(valid)
    widths = {len(row) for row in values}
    if len(widths) != 1 or next(iter(widths)) < spec['minimum_valid_history']['value']:
        raise ValueError('Protocol history exceeds the exported window or window sizes differ')
    x = torch.tensor(values, device='cuda', dtype=torch.float64)
    mask = torch.tensor(masks, device='cuda', dtype=torch.bool)
    counts = mask.sum(dim=1)
    valid = counts >= spec['minimum_valid_history']['value']
    means = x.sum(dim=1)/counts.clamp_min(1)
    return means, valid, counts


def checked_rows(result, selected, source_index, role, start, spec):
    """Bind checkpoint metadata to the admitted windows without recomputing scores."""
    if not isinstance(result, list) or len(result) != len(selected):
        raise ValueError('Radiation checkpoint decision census differs')
    for offset, (saved, record) in enumerate(zip(result, selected, strict=True)):
        validate_window(record, spec['channel'])
        if len(record['observations']) < spec['minimum_valid_history']['value']:
            raise ValueError('Protocol history exceeds the exported window')
        expected = {'source': source_index, 'role': role, 'decision_index': start+offset, 'decision_ns': record['decision_ns']}
        if not isinstance(saved, dict) or set(saved) != set(expected) | {'valid', 'valid_history', 'score_cps'} or any(type(saved.get(key)) is not type(value) or saved[key] != value for key, value in expected.items()):
            raise ValueError('Radiation checkpoint decision identity differs')
        count = sum(slot is not None and slot['telemetry'][spec['channel']]['valid'] for slot in record['observations'])
        valid = count >= spec['minimum_valid_history']['value']
        if type(saved.get('valid_history')) is not int or saved['valid_history'] != count or type(saved.get('valid')) is not bool or saved['valid'] != valid:
            raise ValueError('Radiation checkpoint validity differs from observations')
        score = saved.get('score_cps')
        if 'score_cps' not in saved or (not valid and score is not None) or (valid and (type(score) not in (int, float) or not math.isfinite(score) or score < 0)):
            raise ValueError('Radiation checkpoint score violates validity or numeric constraints')
    return result


def collect(torch, batch, inputs, spec, output, identity, counters, runtime, phase):
    scores = []
    for source_index, entry in enumerate(inputs):
        root = Path(entry['root']).resolve()
        data = (root/'receipt.json').read_bytes()
        if sha(data) != entry['receipt_sha256']:
            raise ValueError('Observation export changed since admission')
        receipt = json.loads(data)
        for role, ref in receipt['roles'].items():
            rows = [json.loads(line) for line in read_bound(root, ref['path'], ref['sha256']).decode().splitlines()]
            if len(rows) != ref['decisions'] or not rows:
                raise ValueError('Observation decision census changed or is empty')
            for start in range(0, len(rows), batch):
                runtime.event(phase)
                selected = rows[start:start+batch]
                key = sha(json.dumps({'identity': identity, 'input': entry['receipt_sha256'], 'role': role, 'source': source_index, 'windows_sha256': ref['sha256'], 'start': start, 'batch': batch}, sort_keys=True).encode())
                cache = output/'chunks'/f'{key}.json'
                cache.parent.mkdir(parents=True, exist_ok=True)
                if cache.exists():
                    retained = json.loads(cache.read_bytes())
                    if retained.get('schema') != 'g2_radiation_score_chunk_v1' or retained['key'] != key or retained['rows_sha256'] != sha(json.dumps(retained['rows'], sort_keys=True).encode()):
                        raise ValueError('Radiation score checkpoint checksum differs')
                    counters['cache_hits'] += 1
                    result = checked_rows(retained['rows'], selected, source_index, role, start, spec)
                    print(f'Radiation cache hit path={cache} records={len(result)}', flush=True)
                else:
                    counters['computed_chunks'] += 1
                    mean, valid, counts = score_batch(torch, selected, spec)
                    means, flags, sizes = mean.tolist(), valid.tolist(), counts.tolist()
                    result = [{'source': source_index, 'role': role, 'decision_index': start+i, 'decision_ns': row['decision_ns'],
                               'valid': flags[i], 'valid_history': sizes[i], 'score_cps': means[i] if flags[i] else None} for i, row in enumerate(selected)]
                    checked_rows(result, selected, source_index, role, start, spec)
                    write(cache, (json.dumps({'schema': 'g2_radiation_score_chunk_v1', 'key': key, 'rows': result, 'rows_sha256': sha(json.dumps(result, sort_keys=True).encode())}, sort_keys=True)+'\n').encode())
                    print(f'Radiation cache miss path={cache} records={len(result)}', flush=True)
                scores.extend(result)
                runtime.event(phase, len(result))
    return scores


@contextmanager
def output_lock(output):
    """Keep one writer across identity checks, scoring and checkpoint persistence."""
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.scoring.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f'Radiation score output already has an active writer: {output}') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run(admission_path, protocol_path, output):
    admission = checked_admission(admission_path)
    spec, protocol_sha = protocol(protocol_path)
    from detector_protocol_freeze import verify
    verify(spec, admission['inputs'])
    output = Path(output).resolve()
    roots = [Path(row['root']).resolve() for group in admission['inputs'].values() for row in group]
    reason = refusal(output)
    if reason or any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError(reason or 'Score output overlaps observation inputs')
    with output_lock(output):
        return score_admitted(admission_path, admission, spec, protocol_sha, output)


def score_admitted(admission_path, admission, spec, protocol_sha, output):
    torch, batch, grant = device()
    runtime_root = Path(tempfile.mkdtemp(prefix='runtime_', dir=output))
    with radiation_runtime.termination_guard(), radiation_runtime.Runtime(torch, runtime_root, grant) as runtime:
        receipt = compute(admission_path, admission, spec, protocol_sha, output, torch, batch, runtime)
    receipt['runtime'] = runtime.receipt()
    radiation_runtime.verify_receipt(output, receipt['runtime'])
    write(output/'receipt.json', (json.dumps(receipt, sort_keys=True)+'\n').encode())
    return receipt


def compute(admission_path, admission, spec, protocol_sha, output, torch, batch, runtime):
    identity = {'admission_sha256': sha(Path(admission_path).read_bytes()), 'protocol_sha256': protocol_sha,
                'implementation_sha256': sha(Path(__file__).read_bytes()), 'runtime_sha256': sha(Path(radiation_runtime.__file__).read_bytes()), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'batch_rows': batch}
    identity_path = output/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_bytes()) != identity:
        raise ValueError('Score output belongs to different inputs or implementation')
    if not identity_path.exists():
        write(identity_path, (json.dumps(identity, sort_keys=True)+'\n').encode())
    runtime.event('admission')
    check_output = Path(tempfile.mkdtemp(prefix='admission_', dir=output))/'check'
    current = assess([row['root'] for row in admission['inputs']['calibration']], [row['root'] for row in admission['inputs']['evaluation']], 'radiation', check_output)
    if not current['input_admitted']:
        raise ValueError('Calibration admission no longer passes')
    counters = {'cache_hits': 0, 'computed_chunks': 0}
    calibration = collect(torch, batch, admission['inputs']['calibration'], spec, output, identity, counters, runtime, 'calibration')
    threshold_path = output/'threshold.json'
    usable = [row['score_cps'] for row in calibration if row['valid']]
    alpha = spec['tail_probability']['value']
    if not usable or alpha < 1/(len(usable)+1):
        raise ValueError('Healthy calibration observations do not resolve the declared tail probability')
    runtime.event('threshold')
    threshold = float(torch.quantile(torch.tensor(usable, device='cuda', dtype=torch.float64), 1-alpha, interpolation='higher'))
    frozen = {'schema': 'g2_radiation_threshold_v1', 'identity': identity, 'threshold_cps': threshold, 'calibration_valid_decisions': len(usable),
              'tail_probability': alpha, 'qualification': 'Empirical calibration-window quantile; no independent-window assumption or held-out false-alert guarantee'}
    if threshold_path.exists():
        if json.loads(threshold_path.read_bytes()) != frozen:
            raise ValueError('Frozen threshold differs from healthy calibration evidence')
    else:
        write(threshold_path, (json.dumps(frozen, sort_keys=True, allow_nan=False)+'\n').encode())
    evaluation = collect(torch, batch, admission['inputs']['evaluation'], spec, output, identity, counters, runtime, 'evaluation')
    for group, rows in (('calibration', calibration), ('evaluation', evaluation)):
        runtime.event(f'{group}_alerts')
        for start in range(0, len(rows), batch):
            selected = rows[start:start+batch]
            flags = (torch.tensor([row['score_cps'] if row['valid'] else 0 for row in selected], device='cuda', dtype=torch.float64) > frozen['threshold_cps']).tolist()
            runtime.event(f'{group}_alerts')
            for row, flag in zip(selected, flags, strict=True):
                row['alert'] = flag if row['valid'] else None
        runtime.event(f'{group}_persistence')
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        write(output/f'{group}.csv', stream.getvalue().encode())
    receipt = {'schema': 'g2_radiation_scores_v1', 'identity': identity, 'checkpoint_counts': counters, 'threshold_sha256': sha(threshold_path.read_bytes()),
               'calibration_sha256': sha((output/'calibration.csv').read_bytes()), 'evaluation_sha256': sha((output/'evaluation.csv').read_bytes()),
               'torch': torch.__version__, 'cuda': torch.version.cuda, 'batch_rows': batch,
               'gpu_peak_bytes': torch.cuda.max_memory_allocated(), 'job_id': os.environ['SLURM_JOB_ID'],
               'observable_ns': None, 'observability_measured': False, 'scientific_acceptance': False}
    runtime.event('scores_complete')
    print(f'Radiation scores complete calibration={len(calibration)} evaluation={len(evaluation)} output={output}', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.admission, args.protocol, args.output)
