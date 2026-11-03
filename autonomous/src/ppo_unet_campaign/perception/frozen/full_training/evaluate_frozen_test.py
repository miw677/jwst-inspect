"""One-time selected-unit test scoring. Real execution requires CUDA; no training/resume."""
import argparse
import datetime as dt
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

from freeze_validation import PREPROCESSING, checked_file, sha, validate_manifest


def preflight(freeze, freeze_sha256, unit_id):
    freeze = Path(freeze)
    if not freeze.is_file():
        raise FileNotFoundError('An existing immutable validation freeze is required')
    if sha(freeze) != freeze_sha256:
        raise ValueError('Freeze differs from the independently retained SHA256 anchor')
    manifest = json.loads(freeze.read_text(encoding='utf-8'))
    units = [unit for unit in manifest.get('units', []) if unit.get('unit_id') == unit_id]
    if len(units) != 1:
        raise ValueError('Selected unit is absent or duplicated in the freeze')
    unit = units[0]
    output = Path(unit['output'])
    if output.exists() or (output/'test-receipt.json').exists():
        raise FileExistsError('This frozen unit already has an output/receipt; test cannot be repeated')
    validate_manifest(manifest)  # All checkpoint/source/selection/split hashes before dataset reads.
    return manifest, unit


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def strict_class(raw, pb, allowed_parent_tokens):
    tokens = [token.strip() for token in str(raw).split(',') if token.strip()]
    if not tokens:
        raise ValueError('Empty semantic class label')
    recognized = set(pb.NAME2ID) | set(pb.ALIASES) | set(pb.BG_LABELS) | set(allowed_parent_tokens)
    unknown = set(tokens) - recognized
    if unknown:
        raise ValueError(f'Unknown semantic taxonomy token(s): {sorted(unknown)}')
    families = {token if token in pb.NAME2ID else pb.ALIASES.get(token) for token in tokens}
    families = {name for name in families if name in pb.NAME2ID and pb.NAME2ID[name] != 0}
    specific = families - set(pb.GENERIC_CLASSES)
    families = specific or families
    if len(families) > 1:
        raise ValueError(f'Ambiguous semantic families: {sorted(families)}')
    if not families and not any(token in pb.BG_LABELS for token in tokens):
        raise ValueError('A parent-only label must not silently become background')
    value = pb.resolve_class(raw)
    if pb._UNRESOLVED:
        raise ValueError('Source resolver reported unresolved taxonomy labels')
    return value


def strict_target(segmentation, labels, pb, device, allowed_parent_tokens):
    """Decode prep on CPU; all per-pixel mapping/unknown-color checks on device."""
    import numpy as np
    import torch
    raw = labels.get('classes', labels)
    if not isinstance(raw, dict) or not raw:
        raise ValueError('Missing native color-label map')
    colors = {}
    for color, info in raw.items():
        if not isinstance(info, dict) or 'class' not in info:
            raise ValueError('Every semantic color needs an explicit class')
        parts = color.strip('()[]').replace(' ','').split(',')
        if len(parts) not in (3,4):
            raise ValueError('Expected RGB or RGBA semantic color')
        rgb = tuple(int(part) for part in parts[:3])
        if any(part < 0 or part > 255 for part in rgb):
            raise ValueError('Semantic RGB values must be uint8')
        packed = (rgb[0]<<16) | (rgb[1]<<8) | rgb[2]
        cid = strict_class(info['class'], pb, allowed_parent_tokens)
        if packed in colors and colors[packed] != cid:
            raise ValueError('One RGB semantic color maps to conflicting families')
        colors[packed] = cid
    rgb = torch.as_tensor(np.array(segmentation, copy=True), device=device, dtype=torch.int64)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Expected native RGB semantic mask')
    packed = (rgb[:,:,0]<<16) | (rgb[:,:,1]<<8) | rgb[:,:,2]
    target = torch.full(packed.shape, -1, device=device, dtype=torch.long)
    for color,cid in colors.items():
        target[packed == color] = cid
    if bool((target < 0).any()):
        raise ValueError('Native GT contains semantic colors absent from the frozen vocabulary')
    return target


def load_frame_payload(root, frame_id, renderer):
    """Each of RGB, GT and label payloads is opened once for this selected unit."""
    import hashlib
    paths = {'rgb':root/f'rgb_{renderer}_{frame_id}.png',
             'GT':root/f'semantic_segmentation_{frame_id}.png',
             'labels':root/f'segmentation_classes_{frame_id}.json'}
    payloads = {name:path.read_bytes() for name,path in paths.items()}
    records = {name:{'filename':path.name, 'sha256':hashlib.sha256(payloads[name]).hexdigest(),
                     'bytes':len(payloads[name])} for name,path in paths.items()}
    return payloads, records


def persist(path, value):
    pending = path.with_suffix('.pending')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def current_backend_flags(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    return {'matmul_allow_tf32':torch_module.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32':torch_module.backends.cudnn.allow_tf32,
            'cudnn_benchmark':torch_module.backends.cudnn.benchmark}


def apply_backend_contract(contract, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if (set(contract) != {'matmul_allow_tf32','cudnn_allow_tf32','cudnn_benchmark'}
            or any(not isinstance(value,bool) for value in contract.values())):
        raise ValueError('Explicit boolean backend contract required')
    torch_module.backends.cuda.matmul.allow_tf32 = contract['matmul_allow_tf32']
    torch_module.backends.cudnn.allow_tf32 = contract['cudnn_allow_tf32']
    torch_module.backends.cudnn.benchmark = contract['cudnn_benchmark']
    actual = current_backend_flags(torch_module)
    if actual != contract:
        raise RuntimeError('PyTorch backend flags did not match the frozen contract')
    return actual


def initialize_cuda(manifest, unit, purpose='test'):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, __version__ as pillow_version
    if not torch.cuda.is_available():
        raise RuntimeError('Real selected-unit test execution requires an owned CUDA allocation')
    if purpose not in ('validation','test'):
        raise ValueError('Unknown evaluation purpose')
    if os.environ.get('NVIDIA_TF32_OVERRIDE') is not None:
        raise ValueError('Frozen observed backend contract requires NVIDIA_TF32_OVERRIDE unset')
    contract = unit['validation_backend'] if purpose=='validation' else unit['final_test_backend']
    apply_backend_contract(contract,torch)
    fraction = os.environ.get('JWST_GPU_MEM_FRACTION')
    if fraction:
        fraction = float(fraction)
        if not 0 < fraction <= 1:
            raise ValueError('Invalid official GPU allocator budget fraction')
        torch.cuda.set_per_process_memory_fraction(fraction)
    sources = manifest['sources']
    trainer = checked_file(sources['trainer'])
    metrics = checked_file(sources['metrics'])
    configured = dict(DATASET=str(Path(unit['output'])/'no_import_dataset'), OUT=unit['output'],
                      SPLITS=str(checked_file(manifest['data']['splits'])), B3_MANIFEST='',
                      CONTRACT_PATH=str(checked_file(sources['contract'])), TAXONOMY='group2',
                      DATASET_LAYOUT='factory', MODEL='unet', MLFLOW_ENABLED='0', DEV_ONLY='1',
                      RESUME='0', SCREEN_MANIFEST='', RUN_STAGE='screen', FINAL_EVAL_SPLIT='val',
                      TRAIN_FRACTION='1', IMG_W='1920', IMG_H='1080', AMP='off', TF32='0',
                      CUDNN_BENCHMARK='0', CHANNELS_LAST='0', UNET_NORM=unit['normalization'],
                      GN_GROUPS=str(unit['gn_groups']), EMA_DECAY='0', SELECT_WEIGHTS='raw')
    for key in ('UNET_GROUPS','NORM','EMA_ENABLED'):
        os.environ.pop(key, None)
    os.environ.update(configured)
    sys.path.insert(0, str(trainer.parent))
    M = load_module('metrics', metrics)
    pb = load_module('frozen_test_perception_baseline', trainer)
    if pb.NAME2ID != manifest['taxonomy']['classes'] or pb.CORE_CLASSES != manifest['taxonomy']['core']:
        raise ValueError('Imported model taxonomy differs from immutable freeze')
    pb._UNRESOLVED.clear()
    net = pb.UNet(pb.NUM_CLASSES).float()
    if unit['channels_last']:
        net = net.to(memory_format=torch.channels_last)
    checkpoint = checked_file(unit['checkpoint'])
    checkpoint_bytes = checkpoint.read_bytes()
    import hashlib
    if hashlib.sha256(checkpoint_bytes).hexdigest() != unit['checkpoint']['sha256']:
        raise ValueError('Checkpoint changed between preflight and inference load')
    state = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not state or not all(isinstance(value,torch.Tensor) for value in state.values()):
        raise ValueError('Expected plain inference state dict, never resume/optimizer state')
    net.load_state_dict(state, strict=True)
    net.to('cuda').eval()
    del state, checkpoint_bytes
    runtime = dict(torch=torch.__version__, numpy=np.__version__, Pillow=pillow_version,
                   CUDA=torch.version.cuda, GPU=torch.cuda.get_device_name())
    return pb, M, net, runtime


def source_collated_rgb(image, size=(1920,1080)):
    """Exact SegDS RGB preparation plus batch1 default_collate/torch.stack layout.

    The CHW sample is noncontiguous after permute. Source DataLoader stacking
    makes its batch contiguous NCHW before evaluate() calls x.to(device).
    Model CHANNELS_LAST does not change this input batching contract.
    """
    import numpy as np
    import torch
    rgb = image.convert('RGB')
    if rgb.size != size:
        rgb = rgb.resize(size)
    rgb = np.asarray(rgb).astype(np.float32) / 255.0
    chw = torch.from_numpy(rgb).permute(2,0,1)
    return torch.stack([chw], dim=0)


def score_frame(manifest, frame_id, pb, M, net):
    """One payload read per file; used by validation verification and final test."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    root = Path(manifest['data']['dataset_root'])
    payloads, bindings = load_frame_payload(root, frame_id, manifest['data']['renderer'])
    with Image.open(io.BytesIO(payloads['rgb'])) as original:
        native_size = original.size
        x = source_collated_rgb(original).to('cuda')
    with Image.open(io.BytesIO(payloads['GT'])) as original:
        if original.size != native_size:
            raise ValueError('RGB and untouched native GT dimensions differ')
        target = strict_target(original.convert('RGB'), json.loads(payloads['labels']), pb,
                               'cuda', manifest['allowed_parent_tokens'])
    logits = net(x).float()
    if tuple(logits.shape[-2:]) != tuple(target.shape):
        logits = F.interpolate(logits, size=tuple(target.shape), mode='bilinear', align_corners=False)
    pred = logits.argmax(1)[0]
    conf = pb.device_confusion(pred, target, pb.NUM_CLASSES)
    id2name = {value:name for name,value in pb.NAME2ID.items()}
    row = dict(frame_id=frame_id, files=bindings, native_GT_size=[target.shape[1],target.shape[0]],
               confusion=conf.m, summary=M.summarize(conf,id2name,pb.CORE_CLASSES))
    return conf, row


def _execute_cuda(manifest, unit, freeze_sha256):
    import torch
    pb, M, net, runtime = initialize_cuda(manifest,unit)
    binding = json.loads(checked_file(unit['checkpoint_binding']).read_text())
    if runtime != binding['runtime']:
        raise ValueError('Test runtime differs from exact validation-replay runtime; no test payload opened')
    # Exclusive directory claim is the one-time consumption boundary. Any error after
    # this point leaves a consumed receipt; no automatic retry or alternate output.
    output = Path(unit['output'])
    output.mkdir(parents=False, exist_ok=False)
    receipt_path = output/'test-receipt.json'
    receipt = dict(schema='unet-selected-unit-test-receipt-v1', status='consumed', completed=False,
                   unit_id=unit['unit_id'], run_id=unit['run_id'], view=unit['view'],
                   selected_epoch=unit['selected_epoch'], freeze_sha256=freeze_sha256,
                   checkpoint_sha256=unit['checkpoint']['sha256'], evaluator_sha256=sha(__file__),
                   preprocessing=PREPROCESSING, classes=pb.NAME2ID, core_classes=pb.CORE_CLASSES,
                   runtime=runtime, channels_last=unit['channels_last'],
                   validation_backend=unit['validation_backend'], final_test_backend_actual=current_backend_flags(),
                   NVIDIA_TF32_OVERRIDE=os.environ.get('NVIDIA_TF32_OVERRIDE'),
                   started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), frames_completed=0)
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    total = M.Confusion(pb.NUM_CLASSES)
    id2name = {value:name for name,value in pb.NAME2ID.items()}
    started = time.monotonic()
    try:
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            with (output/'per-frame.jsonl').open('x', encoding='utf-8') as records:
                for frame_id in manifest['data']['test_ids']:
                    conf, row = score_frame(manifest,frame_id,pb,M,net)
                    total.merge(conf)
                    records.write(json.dumps(row,allow_nan=False)+'\n'); records.flush()
                    receipt.update(frames_completed=receipt['frames_completed']+1,
                                   wall_seconds=time.monotonic()-started)
                    persist(receipt_path,receipt)
                    print(json.dumps({'phase':'frozen_test_progress','unit_id':unit['unit_id'],
                                      'frames':receipt['frames_completed'],'total':len(manifest['data']['test_ids'])}),flush=True)
        result = dict(unit_id=unit['unit_id'], freeze_sha256=freeze_sha256,
                      checkpoint_sha256=unit['checkpoint']['sha256'], split_sha256=manifest['data']['splits']['sha256'],
                      confusion=total.m, confusion_axes='rows=truth,cols=prediction',
                      summary=M.summarize(total,id2name,pb.CORE_CLASSES), frames=receipt['frames_completed'])
        persist(output/'test_metrics.json',result)
        receipt.update(status='complete',completed=True, test_metrics_sha256=sha(output/'test_metrics.json'),
                       finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                       wall_seconds=time.monotonic()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        persist(receipt_path,receipt)
        return result
    except BaseException as exc:
        receipt.update(status='failed_consumed',error=f'{type(exc).__name__}: {exc}',
                       wall_seconds=time.monotonic()-started)
        persist(receipt_path,receipt)
        raise


def run_selected(freeze, freeze_sha256, unit_id):
    manifest, unit = preflight(freeze, freeze_sha256, unit_id)
    return _execute_cuda(manifest, unit, freeze_sha256)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--freeze-sha256', required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args()
    run_selected(args.freeze,args.freeze_sha256,args.unit)
