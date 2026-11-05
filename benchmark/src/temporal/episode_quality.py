"""Report verified compiled-episode missingness and timing without certifying sensor accuracy."""
import argparse
import csv
import io
import os
from pathlib import Path
import subprocess
import time

import jsonschema

from dataset import audit_splits, load_dataset, ns, select_telemetry
from handoff import EventJournal, digest, install, load_json


def decision_rows(dataset):
    """Expose the loader's causal selection metadata without exporting observation values."""
    for episode_index, episode in enumerate(dataset.episodes):
        lineage = episode['lineage']
        for packet in episode['packets']:
            decision = ns(packet['temporal']['decision_time'])
            base = {key: lineage[key] for key in ('episode_id', 'renderer', 'split')}
            base.update(step_index=packet['temporal']['step_index'], decision_ns=decision)
            timing = packet['temporal']['channels']['camera_rgb']
            age = decision - ns(timing['acquisition_time']) if timing['acquisition_time'] is not None else None
            yield {**base, 'channel': 'camera_rgb', 'model_input': True, 'status': timing['availability'],
                   'valid': timing['availability'] == 'available', 'age_ns': age,
                   'delivery_delay_ns': timing['delivery_latency_ns'],
                   'stale': timing['availability'] == 'stale', 'alignment_exceeded': None,
                   'causal_violation': any(timing[key] is not None and ns(timing[key]) > decision
                                           for key in ('acquisition_time', 'arrival_time', 'estimate_time'))}
            for name, channel in dataset.channels['channels'].items():
                selection = select_telemetry(dataset.telemetry[episode_index], name, channel, episode['telemetry']['target_enabled'], decision)
                sample = selection['sample']
                yield {**base, 'channel': name, 'model_input': channel['model_input'], 'status': selection['status'],
                       'valid': selection['valid'], 'age_ns': selection['age_ns'],
                       'delivery_delay_ns': sample['arrival_ns'] - sample['acquisition_ns'] if sample else None,
                       'stale': selection['stale'], 'alignment_exceeded': selection['alignment_exceeded'],
                       'causal_violation': sample is not None and (sample['arrival_ns'] > decision or sample['acquisition_ns'] > decision)}


def inspect_inputs(episodes, sensor, channels, registry, root):
    """Retain every admission failure and audit leakage across all admitted episodes."""
    accepted, reports = [], []
    for path in episodes:
        row = {'path': str(Path(path).resolve())}
        try:
            row['sha256'] = digest(path)
            dataset = load_dataset([path], sensor, channels, None, root, registry_path=registry)
            accepted.append(dataset)
            row.update(admitted=True, lineage=dataset.episodes[0]['lineage'],
                       timing_budget_status=dataset.episodes[0]['provenance']['timing_budget']['status'])
        except (ValueError, KeyError, TypeError, OSError, jsonschema.ValidationError) as error:
            row.update(admitted=False, error_type=type(error).__name__, error=str(error))
        reports.append(row)
        print(f'Episode admission path={path} admitted={row["admitted"]}', flush=True)
    leakage = {'passed': None, 'error': None, 'scope': 'Caller-supplied admitted collection only; omitted partitions are not audited'}
    if accepted:
        try:
            audit_splits([dataset.episodes[0] for dataset in accepted])
            leakage['passed'] = True
        except ValueError as error:
            leakage.update(passed=False, error=str(error))
    return accepted, reports, leakage


def summarize(rows):
    """Batch timing and mask reductions on the scheduled device."""
    import torch
    from retained_quality import distribution
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Episode quality reductions require one Slurm-granted CUDA device')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    budget = int(subprocess.check_output([os.environ.get('G2_GPU_BUDGET_HELPER', '/data/shared/bin/jwst-gpu-budget'), '--mib'], text=True).strip())
    groups = {}
    for row in rows:
        groups.setdefault((row['episode_id'], row['renderer'], row['channel']), []).append(row)
    metrics = []
    for key, values in groups.items():
        flags = ('valid', 'stale', 'alignment_exceeded', 'causal_violation')
        counts = torch.tensor([[value[flag] is True for flag in flags] for value in values], device='cuda', dtype=torch.int64).sum(0).tolist()
        metrics.append({'episode_id': key[0], 'renderer': key[1], 'channel': key[2], 'decisions': len(values),
                        'counts': dict(zip(flags, counts)),
                        'status_counts': {status: int(torch.tensor([value['status'] == status for value in values], device='cuda').sum().item())
                                          for status in sorted({value['status'] for value in values})},
                        **{name: distribution(torch.tensor([value[name] for value in values if value[name] is not None], device='cuda', dtype=torch.int64))
                           for name in ('age_ns', 'delivery_delay_ns')},
                        'decision_age_alignment_checked': any(value['alignment_exceeded'] is not None for value in values)})
    if budget <= 0 or torch.cuda.max_memory_reserved() > budget * 2**20:
        raise ValueError('Episode quality reductions exceed the allocated memory budget')
    return metrics, {'name': props.name, 'uuid': str(props.uuid), 'vram_bytes': props.total_memory, 'budget_mib': budget,
                     'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'job': os.environ['SLURM_JOB_ID']}


def run(episodes, sensor, channels, registry, root, output):
    started = time.monotonic()
    datasets, inputs, leakage = inspect_inputs(episodes, sensor, channels, registry, root)
    identity = {'schema': 'g2_episode_quality_identity_v2', 'episodes': inputs,
                'inputs': {str(Path(path).resolve()): digest(path) for path in (sensor, channels, registry)},
                'root': str(Path(root).resolve()), 'quantile': os.environ.get('G2_QUALITY_QUANTILE', '0.95'),
                'code': {str(path): digest(path) for path in [
                    *[Path(__file__).with_name(name) for name in ('episode_quality.py', 'dataset.py', 'retained_quality.py')],
                    Path(__file__).parents[1] / 'validation/validate_g2_16_contract.py',
                    Path(__file__).parents[1] / 'generation/split_registry.py',
                    *sorted((Path(__file__).parents[2] / 'interface').glob('*.json'))]},
                'validator_environment': {key: value for key, value in os.environ.items() if key.startswith('G2_16_')}}
    output = Path(output)
    with EventJournal(output, identity):
        report_path = output / 'report.json'
        if report_path.exists():
            report = load_json(report_path)
            if report['inputs'] != inputs or report['split_leakage'] != leakage or digest(output / 'decisions.csv') != report['decisions_sha256']:
                raise ValueError('Quality report input or output evidence changed')
            print(f'Cache hit path={output} age_s={time.time() - report_path.stat().st_mtime} saved_s={report["elapsed_s"]}', flush=True)
            return report
        rows = [row for dataset in datasets for row in decision_rows(dataset)]
        metrics, device = summarize(rows) if rows else ([], None)
        stream = io.StringIO()
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        else:
            stream.write('episode_id,renderer,channel,status\n')
        path = output / 'decisions.csv'
        if path.exists() and path.read_text() != stream.getvalue():
            raise ValueError('Partial quality output differs from current inputs')
        temporary = output / 'decisions.csv.tmp'
        temporary.write_text(stream.getvalue())
        temporary.replace(path)
        report = {'schema': 'g2_episode_quality_v1', 'inputs': inputs, 'split_leakage': leakage, 'metrics': metrics,
                  'data_checks_pass': bool(datasets) and all(row['admitted'] for row in inputs) and leakage['passed'] is True,
                  'sensor_alignment_residual_ns': None, 'sensor_calibrated': False, 'pilot_accepted': False,
                  'operational_ready': False, 'device': device, 'elapsed_s': time.monotonic() - started,
                  'decisions_sha256': digest(path), 'identity_sha256': digest(output / 'identity.json'),
                  'qualification': 'Decision-age alignment budget checks only; no physical alignment residual or sensor calibration. Invalid episodes are retained as admission failures.'}
        install(report_path, report)
    print(f'Episode quality output={output} data_checks_pass={report["data_checks_pass"]} elapsed_s={report["elapsed_s"]}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', nargs='+', type=Path)
    for name in ('sensor-reference', 'channels', 'registry', 'input-root', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.episodes, args.sensor_reference, args.channels, args.registry, args.input_root, args.output)
    return 0 if report['data_checks_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
