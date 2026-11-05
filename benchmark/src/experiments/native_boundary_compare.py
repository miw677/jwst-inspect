"""Compare every retained renderer image from matched boundary experiments on CUDA."""
import csv
import os
from pathlib import Path
import subprocess
import time

from full_flight_launch import digest, load, write


def inventory(root):
    root = Path(root)
    native = root/'run/native'
    actual = {str(p.relative_to(native)):digest(p) for p in native.rglob('*') if p.is_file()}
    if actual != load(root/'run/audit/identity.json')['source_files']:
        raise ValueError('Native capture inventory changed')
    if not load(root/'run/audit/summary.json')['retrospective_policy_passed'] or not load(root/'run/safety/summary.json')['all_state_checks_passed']:
        raise ValueError('Native audit failed')
    boundary = load(root/'readback-boundary/summary.json')
    if not boundary['frame_held']:
        raise ValueError('Boundary did not hold the captured frame')
    for name, checksum in boundary['sources'].items():
        if digest(root/'readback-boundary'/name) != checksum:
            raise ValueError('Boundary evidence changed')
    images = {}
    trajectories = {}
    for role, arm in load(native/'result.json')['arms'].items():
        trajectories[role] = digest(arm['telemetry_path'])
        for receipt in (native/role/'source_camera').glob('capture_*.json'):
            row = load(receipt)
            original = (native/role/row['asset']['path']).resolve()
            if not original.is_relative_to(native.resolve()) or digest(original) != row['asset']['sha256']:
                raise ValueError('Camera asset identity changed')
            for path in original.parent.glob('*.png'):
                key = (role,row['acquisition_ns'],path.stem)
                if key in images:
                    raise ValueError('Duplicate capture epoch')
                images[key] = path
    return images,trajectories


def compare(first, second, output):
    import torch
    from PIL import Image
    from tqdm.auto import tqdm
    from native_projection_telemetry import NativeTelemetry

    first,second,output = map(Path,(first,second,output))
    if output.exists():
        raise ValueError('Comparison output must be fresh')
    reference = load(first/'render-verification.json')
    for name,checksum in reference['files'].items():
        if digest(first/name) != checksum:
            raise ValueError('Host-verified first proof changed')
    for name in ('source','harness_sha256'):
        if load(first/'run/native-inputs.json')[name] != load(second/'run/native-inputs.json')[name]:
            raise ValueError('Native implementations differ')
    if load(first/'enrollment/enrollment.json')['controls'] != load(second/'enrollment/enrollment.json')['controls']:
        raise ValueError('Native controls differ')
    a,ta = inventory(first)
    b,tb = inventory(second)
    if not a or set(a)!=set(b) or ta!=tb:
        raise ValueError('Capture epochs or trajectories differ')
    size = load(second/'configuration/sizing.json')
    for key in ('gres','device_uuid','resolution','samples_per_pixel','torch_budget_mib'):
        if load(first/'configuration/sizing.json')[key] != size[key]:
            raise ValueError('Capture resources or fidelity differ')
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:
        raise ValueError('Comparison requires one scheduled GPU')
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if 'GPU-'+str(device.uuid).removeprefix('GPU-') != size['device_uuid']:
        raise ValueError('Comparison GPU differs from allocation')
    budget = int(subprocess.check_output(['jwst-gpu-budget','--mib'],text=True).strip())
    output.mkdir(parents=True)
    rows=[]
    started=time.monotonic()
    print(f'Boundary comparison start images={len(a)} device={device.name}',flush=True)
    with NativeTelemetry(size['device_uuid'],output/'gpu_samples.jsonl',budget):
        for key in tqdm(sorted(a),desc='Paired renderer images'):
            tensors=[]
            shapes=[]
            for path in (a[key],b[key]):
                with Image.open(path) as image:
                    image.load()
                    if image.mode not in ('RGB','RGBA'):
                        raise ValueError('Unsupported capture channel encoding')
                    shapes.append((image.mode,image.size))
                    tensors.append(torch.frombuffer(bytearray(image.tobytes()),dtype=torch.uint8).to('cuda').float())
            if shapes[0]!=shapes[1]:
                raise ValueError('Capture format changed')
            delta=tensors[0]-tensors[1]
            values=torch.stack((delta.abs().mean(),delta.square().mean().sqrt(),delta.abs().max(),delta.ne(0).float().mean())).cpu().tolist()
            rows.append(dict(role=key[0],acquisition_ns=key[1],renderer=key[2],mae=values[0],rmse=values[1],maximum=values[2],changed_channel_fraction=values[3],left_sha256=digest(a[key]),right_sha256=digest(b[key])))
            del tensors,delta
            print(f'Boundary comparison progress images={len(rows)} total={len(a)} elapsed_s={time.monotonic()-started}',flush=True)
    temporary=output/'pixels.csv.tmp'
    with temporary.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output/'pixels.csv')
    result={'images':len(rows),'pixel_identical_images':sum(r['maximum']==0 for r in rows),'by_renderer':{},'elapsed_s':time.monotonic()-started,'production_enabled':False,'source_sha256':digest(__file__),'pixels_sha256':digest(output/'pixels.csv'),'telemetry_sha256':digest(output/'gpu_samples.jsonl'),'first':str(first),'second':str(second)}
    for mode in sorted({r['renderer'] for r in rows}):
        selected=[r for r in rows if r['renderer']==mode]
        result['by_renderer'][mode]={'images':len(selected),'identical':sum(r['maximum']==0 for r in selected),'mean_image_mae':sum(r['mae'] for r in selected)/len(selected)}
    write(output/'summary.json',result)
    print(f'Boundary comparison completed result={result}',flush=True)
    return result
