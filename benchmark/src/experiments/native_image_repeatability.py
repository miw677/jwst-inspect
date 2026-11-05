"""Measure retained native image differences on the allocated CUDA device."""
import csv
import itertools
import os
import subprocess
from pathlib import Path
import time

from full_flight_launch import digest, load, write


def compare(baseline, cached, repeat, output):
    import torch
    from PIL import Image
    from tqdm.auto import tqdm
    from native_projection_telemetry import NativeTelemetry

    started = time.monotonic()
    roots = dict(baseline=Path(baseline), cached=Path(cached), repeat=Path(repeat))
    output = Path(output)
    if output.exists():
        raise ValueError('Image comparison requires a new output directory')
    references = load(os.environ['G2_IMAGE_REFERENCES'])
    for name, checksum in references['files'].items():
        if digest(name) != checksum:
            raise ValueError('Host-verified reference evidence changed')
    before, candidate = references['baseline'], references['cached']
    if before['attempt'] != str(roots['baseline']) or candidate['attempt'] != str(roots['cached']):
        raise ValueError('Host verification names different reference attempts')
    for key in ('source', 'controls', 'harness_sha256', 'resources', 'decisions'):
        if before[key] != candidate[key]:
            raise ValueError(f'Compared workload differs: {key}')
    if before['cache_entries'] or candidate['cache_entries'] <= 0 or load(roots['repeat']/'submission.json')['schema_cache_entries']:
        raise ValueError('Expected disabled baseline and repeat, enabled cache candidate')
    size = load(roots['repeat']/'configuration/sizing.json')
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise ValueError('Image reductions require one scheduled CUDA device')
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if 'GPU-'+str(device.uuid).removeprefix('GPU-') != size['device_uuid']:
        raise ValueError('Image comparison device differs from measured allocation')
    captures, bindings = {}, {}
    for label, root in roots.items():
        native = root/'run/native'
        inputs = load(root/'run/native-inputs.json')
        if inputs['source'] != before['source'] or inputs['harness_sha256'] != before['harness_sha256']:
            raise ValueError('Repeat native implementation differs')
        if load(root/'enrollment/enrollment.json')['controls'] != before['controls']:
            raise ValueError('Repeat controls differ')
        if {k:load(root/'configuration/sizing.json')[k] for k in before['resources']} != before['resources']:
            raise ValueError('Repeat fidelity or allocation differs')
        audit = load(root/'run/audit/summary.json')
        if not audit['retrospective_policy_passed'] or not load(root/'run/safety/summary.json')['all_state_checks_passed'] or not load(root/'run/controls-audit/summary.json')['exact_count_agreement']:
            raise ValueError('Native audit failed')
        inventory = {str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()}
        if inventory != load(root/'run/audit/identity.json')['source_files']:
            raise ValueError('Native evidence changed after audit')
        captures[label] = {}
        for role, arm in load(native/'result.json')['arms'].items():
            if digest(arm['telemetry_path']) != before['roles'][role]['telemetry_sha256']:
                raise ValueError('Native trajectories differ')
            for receipt in sorted((native/role/'source_camera').glob('capture_*.json')):
                row = load(receipt)
                key = (role, row['acquisition_ns'])
                path = (native/role/row['asset']['path']).resolve()
                if not path.is_relative_to(native.resolve()) or key in captures[label] or digest(path) != row['asset']['sha256']:
                    raise ValueError('Invalid capture identity')
                captures[label][key] = path
        bindings[label] = {'attempt':str(root), 'job_id':(root/'job_id.txt').read_text().strip(), 'native_inventory_sha256':digest(root/'run/audit/identity.json'), 'submission_sha256':digest(root/'submission.json')}
    if not captures['baseline'] or any(set(value) != set(captures['baseline']) for value in captures.values()):
        raise ValueError('Capture acquisition epochs differ')
    pairs = list(itertools.combinations(roots, 2))
    output.mkdir(parents=True)
    budget = int(subprocess.check_output(['jwst-gpu-budget', '--mib'], text=True).strip())
    rows = []
    torch.cuda.reset_peak_memory_stats()
    print(f'Image comparison start captures={len(captures["baseline"])} pairs={pairs} device={device.name} budget_mib={budget}', flush=True)
    with NativeTelemetry(size['device_uuid'], output/'gpu_samples.jsonl', budget):
        for role, epoch in tqdm(sorted(captures['baseline']), desc='Native captures'):
            tensors, formats = {}, []
            for label in roots:
                path = captures[label][role, epoch]
                with Image.open(path) as image:
                    image.load()
                    if image.mode not in ('RGB', 'RGBA'):
                        raise ValueError(f'Unsupported lossless capture mode: {image.mode}')
                    formats.append((image.mode, image.size))
                    tensors[label] = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).to('cuda').float()
            if len(set(formats)) != 1:
                raise ValueError('Capture dimensions or channels differ')
            differences = torch.stack([tensors[a]-tensors[b] for a,b in pairs])
            values = torch.stack((differences.abs().mean(1), differences.square().mean(1).sqrt(), differences.abs().amax(1), differences.ne(0).float().mean(1)), dim=1).cpu().tolist()
            for (a,b), (mae,rmse,maximum,fraction) in zip(pairs, values, strict=True):
                rows.append(dict(role=role, acquisition_ns=epoch, left=a, right=b, left_sha256=digest(captures[a][role,epoch]), right_sha256=digest(captures[b][role,epoch]), mode=formats[0][0], width=formats[0][1][0], height=formats[0][1][1], mae=mae, rmse=rmse, maximum=maximum, changed_channel_fraction=fraction))
            del differences, tensors
            print(f'Image comparison progress role={role} acquisition_ns={epoch} rows={len(rows)} elapsed_s={time.monotonic()-started}', flush=True)
    temporary = output/'pixels.csv.tmp'
    with temporary.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(output/'pixels.csv')
    summary = {'schema':'g2_native_image_repeatability_v1', 'sources':bindings, 'rows':len(rows), 'pixels_sha256':digest(output/'pixels.csv'), 'telemetry_sha256':digest(output/'gpu_samples.jsonl'), 'source_sha256':digest(__file__), 'elapsed_s':time.monotonic()-started, 'peak_reserved_bytes':torch.cuda.max_memory_reserved(), 'pairs':{}, 'cache_equivalence_established':False, 'scope':'One baseline repeat diagnoses variability; no statistical equivalence or long-run qualification'}
    for a,b in pairs:
        selected = [r for r in rows if r['left']==a and r['right']==b]
        summary['pairs'][a+'_'+b] = {'images':len(selected), 'pixel_identical_images':sum(r['maximum']==0 for r in selected), 'mean_image_mae':sum(r['mae'] for r in selected)/len(selected), 'maximum_channel_difference':max(r['maximum'] for r in selected)}
    write(output/'summary.json', summary)
    print(f'Image comparison completed summary={summary}', flush=True)
    return summary
