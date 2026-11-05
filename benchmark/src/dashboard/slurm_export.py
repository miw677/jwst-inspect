"""Export and submit bounded, checkpointed workstation capture campaigns."""
import argparse
import copy
import fcntl
import getpass
import io
import json
from pathlib import Path
import shlex
import subprocess
import uuid
import zipfile
from .capture import DatasetCapture
from .config import ROOT, digest


def normalize(request, config):
    if not isinstance(request, dict):
        raise ValueError('Expected capture settings')
    total = request.get('budget')
    maximum = config['max_campaign_frames']
    if type(total) is not int or not 1 <= total <= maximum:
        raise ValueError(f'Slurm exports support 1–{maximum} views')
    chunk = config['max_raster_frames'] if 'raster' in request.get('renderers', []) else config['max_frames']
    result = DatasetCapture(config).validate(dict(request, budget=min(total, chunk)))
    result['budget'] = total
    return result


def chunks(request, config):
    request = normalize(request, config)
    size = config['max_raster_frames'] if 'raster' in request['renderers'] else config['max_frames']
    result = []
    for start in range(0, request['budget'], size):
        index = len(result)
        result.append(dict(request, budget=min(size, request['budget'] - start), seed=(request['seed'] + index) % 4294967296))
    return result


def code_pins():
    return {str(p.relative_to(ROOT.parent)): digest(p) for p in sorted((ROOT / 'src').rglob('*.py'))}


def export_bundle(request, config, settings=None):
    request = normalize(request, config)
    package = {'schema': 'g2_slurm_campaign_v1', 'request': request, 'runtime': config,
               'source_sha256': code_pins(), 'resource_scope': 'Per-job bounded envelope; campaign throughput and 10K scale are not qualified'}
    python = shlex.quote(config['host_python'])
    script = '#!/bin/bash\nset -euo pipefail\nbundle="$(cd -- "$(dirname -- "$0")" && pwd)"\nrepo="${G2_REPO:-$HOME/jwst_inspect}"\nexport PYTHONPATH="$repo/benchmark/src${PYTHONPATH:+:$PYTHONPATH}"\nexec ' + python + ' -m dashboard.slurm_export --bundle "$bundle" "$@"\n'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('campaign.json', json.dumps(package, indent=2, allow_nan=False))
        archive.writestr('settings.json', json.dumps(settings or request, indent=2, allow_nan=False))
        archive.writestr('submit.sh', script)
        archive.writestr('README.txt', INSTRUCTIONS)
    return buffer.getvalue()


INSTRUCTIONS = '''Group 2 workstation Slurm capture export

Copy and extract this ZIP into your own workstation directory. Keep all files together.
Use your personal checkout containing the matching dashboard implementation; the default
is $HOME/jwst_inspect. Set G2_REPO if it is elsewhere. No credentials are included.

bash submit.sh --plan       Validate code/assets/runtime access and print the chunk plan.
bash submit.sh --submit     Submit the plan through sbatch; the browser may close.
bash submit.sh --status     Read scheduler states, verified output counts and dataset paths.
bash submit.sh --resume     Explicitly retry unfinished chunks after previous jobs terminate.

The launcher performs submissions only; rendering runs inside GPU Slurm allocations.
Each chunk gets its own immutable source snapshot, logs, telemetry, native checkpoints
and resource-plan receipt. Chunks are linked afterok, one at a time, and downstream jobs
are cancelled if a dependency fails. Resume skips verified complete chunks, preserves
partial attempts and starts unfinished chunks in fresh folders. It does not resume a
partial native frame stream or automatically retry jobs. Concurrent launcher calls lock.
Use squeue -j JOB_ID, sacct -j JOB_ID and scancel JOB_ID for scheduler inspection/cancel.

A campaign uses the selected seed for chunk zero and seed + chunk index (uint32 wrap)
for subsequent chunks. Local frame numbers restart per chunk; use chunk index plus frame
number as identity. This is not the same random sequence as one monolithic Factory run.
RT/PT counterparts and optional Raster remain together within each chunk. No train/val/test
split is allocated. Do not treat chunk boundaries as independent flights or test splits.

Large runs reuse the existing per-job limits and resource plan. The current sizing is
projected from small real captures; a completed 10K campaign has not been qualified.
Review the first chunk's timings/checkpoints before allowing a long campaign to continue;
use Slurm hold/release or cancel downstream IDs shown in submission.json as appropriate.
No flight capture or training is enabled. Resolution and source-exposure restrictions apply.

Runtime paths and scene pins are workstation references, not portable bundled assets.
Other accounts need read/execute access to every listed input and the configured Python
runtimes (including the Raster interpreter when Raster is selected). Preflight fails on
missing or changed inputs. Ask the owner to enroll shared runtime paths instead of editing
hashes to bypass failures. The manifest records the complete selected runtime configuration.

Outputs use /data/scratch/<actual-user>/benchmark/scene_check/<experiment>/slurm_campaign_<id>/.
submission.json in this export folder records job IDs, requests, attempts and output paths.
Status also writes datasets.json with the verified chunk datasets. Retain this alongside
the experiment. Compare currently loads enrolled datasets through a dashboard data overlay;
provide datasets.json to that enrollment workflow. Results do not automatically appear in
Compare, allocate a split, or promote a dataset. Do not move/delete this folder mid-campaign.
If submission returns an uncertain outcome, inspect the recorded attempt and Slurm before
reconciliation; the launcher refuses blind resubmission.
'''


def read_package(bundle):
    package = json.loads((bundle / 'campaign.json').read_text())
    if package.get('schema') != 'g2_slurm_campaign_v1':
        raise ValueError('Unsupported campaign schema')
    for relative, expected in package['source_sha256'].items():
        path = (ROOT.parent / relative).resolve()
        if not path.is_relative_to(ROOT.parent.resolve()) or digest(path) != expected:
            raise ValueError(f'Checkout differs from export: {relative}; export again from this checkout')
    config = package['runtime']
    for pin in config['pins']:
        if digest(pin['path']) != pin['sha256']:
            raise ValueError(f'Input pin changed: {pin["path"]}')
    for key in ('host_python', 'raster_python'):
        if key == 'raster_python' and 'raster' not in package['request']['renderers']:
            continue
        import os
        if not os.access(config[key], os.X_OK):
            raise ValueError(f'Runtime is not executable: {config[key]}')
    for path in config['worker_inputs'].values():
        with Path(path).open('rb') as stream:
            stream.read(1)
    normalize(package['request'], config)
    return package


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def completed(attempt, request):
    result_path = Path(attempt['directory']) / 'result.json'
    if not result_path.is_file():
        return None
    result = json.loads(result_path.read_text())
    if result['frames'] != request['budget'] or result['request']['seed'] != request['seed']:
        raise ValueError('Completed chunk metadata does not match campaign')
    from generation.factory.checkpoints import complete_frame
    if not all(complete_frame(Path(result['dataset']), i) for i in range(request['budget'])):
        raise ValueError('Completed chunk checkpoints failed revalidation')
    if 'raster' in request['renderers']:
        for i in range(request['budget']):
            if not (Path(attempt['directory']) / 'packets' / f'raster_packet_{i:04d}' / 'triplet_complete.json').is_file():
                raise ValueError('Completed chunk is missing held Raster receipt')
    return result


def inspect_attempt(attempt, request):
    result = completed(attempt, request)
    if result:
        return {'state': 'completed', 'frames': result['frames'], 'dataset': result['dataset']}
    manager = DatasetCapture({'output_root': str(Path(attempt['directory']).parent / 'tracking')})
    manager.current = attempt
    return manager.status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ('plan', 'submit', 'status', 'resume'):
        action.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    with (bundle / '.launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, bundle)


def execute(args, bundle):
    package = read_package(bundle)
    config = package['runtime']; requests = chunks(package['request'], config)
    receipt = bundle / 'submission.json'
    ledger = json.loads(receipt.read_text()) if receipt.is_file() else None
    if args.plan:
        print(json.dumps({'total_views': package['request']['budget'], 'jobs': len(requests), 'chunks': requests,
                          'per_job_resource_plan': config['resource_plan'], 'scope': package['resource_scope']}, indent=2))
        return
    if args.status:
        if not ledger:
            print('No Slurm jobs submitted from this export.'); return
        datasets = []
        for i, item in enumerate(ledger['chunks']):
            state = inspect_attempt(item['attempts'][-1], requests[i]) if item['attempts'] else {'state': 'not_submitted'}
            print(json.dumps({'chunk': i, **state}))
            if state['state'] == 'completed':
                datasets.append({'chunk': i, 'seed': requests[i]['seed'], 'frames': state['frames'], 'dataset': state['dataset']})
        write_json(bundle / 'datasets.json', {'schema': 'g2_campaign_datasets_v1', 'chunks': datasets})
        return
    if ledger and ledger.get('manifest_sha256') != digest(bundle / 'campaign.json'):
        raise ValueError('Campaign manifest changed after submission; keep the original export')
    if ledger and not args.resume:
        raise ValueError('Already submitted; use --status or explicit --resume')
    if ledger and ledger.get('submission_uncertain'):
        raise ValueError('A submission outcome is uncertain; reconcile the saved attempt with Slurm before retrying')
    if not ledger:
        root = Path('/data/scratch') / getpass.getuser() / 'benchmark/scene_check' / package['request']['experiment'] / ('slurm_campaign_' + uuid.uuid4().hex)
        root.mkdir(parents=True)
        ledger = {'manifest_sha256': digest(bundle / 'campaign.json'), 'root': str(root), 'chunks': [{'request': r, 'attempts': []} for r in requests]}
    pending = []
    for i, item in enumerate(ledger['chunks']):
        if item['attempts']:
            state = inspect_attempt(item['attempts'][-1], requests[i])
            if state['state'] in {'queued', 'running'}:
                raise ValueError('Campaign still has queued/running jobs; use --status and Slurm controls first')
            if state['state'] == 'completed':
                continue
        pending.append(i)
    write_json(receipt, ledger)
    dependency = None
    for i in pending:
        local = copy.deepcopy(config)
        local['output_root'] = str(Path(ledger['root']) / 'tracking')
        manager = DatasetCapture(local, enabled=True); manager.current = None
        ledger['submission_uncertain'] = True
        write_json(receipt, ledger)
        try:
            status = manager.submit(requests[i], dependency=dependency)
        except BaseException:
            ledger['uncertain_chunk'] = i
            write_json(receipt, ledger)
            raise
        attempt = {'id': status['id'], 'job_id': status['job_id'], 'directory': status['output']}
        ledger['chunks'][i]['attempts'].append(attempt)
        ledger['submission_uncertain'] = False
        write_json(receipt, ledger)
        dependency = status['job_id']
        print(f'Chunk {i}: job {dependency}, views {requests[i]["budget"]}, seed {requests[i]["seed"]}, outputs {status["output"]}', flush=True)
    print(f'Submission receipt: {receipt}; verify via bash submit.sh --status', flush=True)


if __name__ == '__main__':
    main()
