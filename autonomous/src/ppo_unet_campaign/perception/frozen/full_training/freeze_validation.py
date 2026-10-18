"""Seal an explicitly declared validation-only selection; never open image data."""
import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re

SCHEMA = 'unet-validation-freeze-v1'
CORE = ['sunshield', 'mirror', 'bus']
REFERENCE_SPLIT_SHA256 = '5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd'
SOURCE_VALIDATION_BACKEND = {'matmul_allow_tf32':False,'cudnn_allow_tf32':True,'cudnn_benchmark':False}
FINAL_TEST_BACKEND = {'matmul_allow_tf32':False,'cudnn_allow_tf32':False,'cudnn_benchmark':False}
PREPROCESSING = {
    'input_width': 1920, 'input_height': 1080,
    'RGB': 'PIL.convert RGB; PIL.resize default if needed; numpy.astype float32 /255; CHW; torch.stack batch1',
    'input_memory_format': 'contiguous NCHW, equivalent to source DataLoader default_collate, before x.to(cuda)',
    'GT': 'native RGB semantic colors; strict frozen family mapping; never resized',
    'logits': 'float32; bilinear to native GT with align_corners=False; argmax',
    'AMP': False, 'TF32': False, 'model_memory_format': 'match_frozen_source_run_channels_last',
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_file(binding):
    if not isinstance(binding, dict) or set(binding) != {'path', 'sha256'}:
        raise ValueError('File bindings require exactly path and sha256')
    path = Path(binding['path']).resolve(strict=True)
    if not path.is_file() or sha(path) != binding['sha256']:
        raise ValueError(f'File hash mismatch: {path.name}')
    return path


def checked_json(binding):
    return json.loads(checked_file(binding).read_text(encoding='utf-8'))


def class_contract(contract_binding, alias_binding):
    contract, aliases = checked_json(contract_binding), checked_json(alias_binding)
    raw = contract['classes']
    if not isinstance(raw, dict) or not all('group2_mask' in row for row in raw.values()):
        raise ValueError('The frozen v1 semantic contract must declare every group2_mask')
    ordered = sorted(raw.items(), key=lambda pair: pair[1]['id'])
    families = list(dict.fromkeys(row['group2_mask'] for _, row in ordered))
    classes = {'background': 0, **{family: i+1 for i, family in enumerate(families)}}
    core = aliases.get('group2_core_classes')
    if core != CORE or any(name not in classes for name in CORE):
        raise ValueError('Frozen group2 core must be sunshield, mirror, bus')
    if sorted(classes.values()) != list(range(len(classes))):
        raise ValueError('Frozen family IDs must be contiguous, background zero')
    return classes, core


def validation_choice(rows, view, window=(1,30)):
    if [row['epoch'] for row in rows] != list(range(1,31)):
        raise ValueError('Exactly one completed validation record for epochs 1..30 is required')
    candidates = []
    for row in rows[window[0]-1:window[1]]:
        summary = row['validation'][view]
        if summary['core_classes'] != CORE or summary['core_classes_missing']:
            raise ValueError('Validation selection requires all frozen core classes')
        value = summary['mIoU_core']
        if not isinstance(value, (int, float)) or not __import__('math').isfinite(value):
            raise ValueError('Invalid core validation score')
        candidates.append((row['epoch'], value))
    # max returns the first occurrence, matching strict-improvement checkpoint saves.
    epoch, score = max(candidates, key=lambda pair: pair[1])
    return epoch, score


def validate_manifest(manifest, require_checkpoint_binding=True):
    """Pure metadata/hash preflight. Does not stat/glob/open the dataset root."""
    if manifest.get('schema') != SCHEMA or manifest.get('preprocessing') != PREPROCESSING:
        raise ValueError('Wrong freeze schema or inference preprocessing contract')
    policy = manifest['selection_policy']
    if (policy.get('window') != [11,30] or policy.get('domain') != 'validation'
            or policy.get('checkpoint_rule') != 'max_core_miou_earliest_epoch'
            or policy.get('checkpoint_window') != [1,30]
            or policy.get('test_data_used') is not False
            or not isinstance(policy.get('recipe_rule'), str) or not policy['recipe_rule'].strip()):
        raise ValueError('Explicit validation-only epochs11..30 selection policy required')
    checked_file(policy['predeclared_record'])
    tools = manifest['evaluation_tools']
    expected_tools = {'freezer':Path(__file__), 'evaluator':Path(__file__).with_name('evaluate_frozen_test.py'),
                      'validation_verifier':Path(__file__).with_name('verify_checkpoint_validation.py')}
    if set(tools) != set(expected_tools):
        raise ValueError('Freeze must also bind its evaluation and verification tools')
    for name,path in expected_tools.items():
        if checked_file(tools[name]) != path.resolve():
            raise ValueError('Executing evaluation tool differs from its frozen source binding')
    sources = manifest['sources']
    if set(sources) != {'trainer', 'metrics', 'contract', 'aliases'}:
        raise ValueError('Freeze must bind trainer, metrics, semantic contract, aliases')
    for binding in sources.values():
        checked_file(binding)
    trainer = checked_file(sources['trainer'])
    expected_alias = (trainer.parent/'../../interface/class_alias_map.json').resolve()
    if expected_alias != checked_file(sources['aliases']):
        raise ValueError('Alias binding must match the trainer import location')
    classes, core = class_contract(sources['contract'], sources['aliases'])
    if manifest['taxonomy'] != {'name': 'group2', 'classes': classes, 'core': core}:
        raise ValueError('Frozen taxonomy differs from pinned semantic/alias sources')
    data = manifest['data']
    if data['layout'] != 'factory' or data['renderer'] != 'rt':
        raise ValueError('This evaluator supports the frozen RT factory test set only')
    splits = checked_json(data['splits'])
    if data['splits']['sha256'] != REFERENCE_SPLIT_SHA256:
        raise ValueError('Frozen splits must be the exact published reference split bytes')
    if any(value not in ('train','val','test') for value in splits.values()):
        raise ValueError('Unknown published split label')
    counts = {split: sum(value == split for value in splits.values()) for split in ('train','val','test')}
    if counts != {'train':7038, 'val':1455, 'test':1480}:
        raise ValueError('Only the full reference 7038/1455/1480 split is eligible')
    if data['test_ids'] != sorted(key for key,value in splits.items() if value == 'test'):
        raise ValueError('Frozen test IDs must exactly match the published split')
    if any(not re.fullmatch(r'\d{4}', key) for key in splits):
        raise ValueError('Factory split IDs must be canonical four-digit frame IDs')
    if not isinstance(data['dataset_root'], str) or not Path(data['dataset_root']).is_absolute():
        raise ValueError('Inject an explicit absolute dataset root')
    if 'roman_quarantine' in data['dataset_root'].lower():
        raise ValueError('Roman quarantine payloads are prohibited for this campaign')
    parent_tokens = manifest['taxonomy'].get('allowed_parent_tokens', [])
    # Parent-token exceptions live separately so class table equality is strict.
    if parent_tokens:
        raise ValueError('Use top-level allowed_parent_tokens for explicit reviewed exceptions')
    if any(not isinstance(token,str) or not token.strip() for token in manifest['allowed_parent_tokens']):
        raise ValueError('Parent token exceptions must be explicit nonempty strings')
    units = manifest['units']
    ids = [unit['unit_id'] for unit in units]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', item) for item in ids):
        raise ValueError('Unit IDs must be unique safe identifiers')
    if policy['unit_ids'] != ids:
        raise ValueError('Selected unit list differs from declared policy')
    outputs = [str(Path(unit['output']).resolve()) for unit in units]
    if len(set(outputs)) != len(outputs):
        raise ValueError('Each selected unit needs its own canonical output directory')
    for unit in units:
        if (unit['normalization'], unit['view'], unit['gn_groups']) not in (
                ('batch','raw',8), ('batch','ema',8), ('group','raw',8)):
            raise ValueError('Supported selected units are BN raw, BN EMA, GN8 raw')
        if not Path(unit['output']).is_absolute():
            raise ValueError('One-time output paths must be absolute and frozen')
        checked_file(unit['checkpoint'])
        rm = checked_json(unit['run_manifest'])
        tp = checked_json(unit['throughput'])
        pm = checked_json(unit['perception_metrics'])
        probe = checked_json(unit['backend_probe'])
        if (unit['validation_backend'] != SOURCE_VALIDATION_BACKEND
                or unit['final_test_backend'] != FINAL_TEST_BACKEND
                or probe.get('after_source_TF32_false') != unit['validation_backend']
                or probe.get('source_sha256') != sources['trainer']['sha256']
                or probe.get('NVIDIA_TF32_OVERRIDE') is not None):
            raise ValueError('Historical-validation and final-test backends need separate explicit, probed contracts')
        if (pm.get('dataset_seed') != 50 or pm.get('seed') != unit['seed']
                or pm.get('taxonomy') != 'group2' or pm.get('renderer') != 'rt'
                or pm.get('model') != 'unet' or pm.get('img') != '1920x1080'
                or pm.get('evaluation_split') != 'val' or pm.get('test_mIoU') is not None):
            raise ValueError('Source perception_metrics dataset/model/split contract differs')
        training_log = checked_file(unit['training_log']).read_text(encoding='utf-8')
        sampled_counts = re.findall(r'class weights \(median_freq over (\d+) train frames\):',training_log)
        if not sampled_counts or set(sampled_counts) != {'300'}:
            raise ValueError('Hashed source training log must record median_freq over 300 train frames')
        rows = [json.loads(line) for line in checked_file(unit['validation_log']).read_text().splitlines() if line]
        epoch, score = validation_choice(rows, unit['view'])
        expected = dict(run_id=unit['run_id'], view=unit['view'], normalization=unit['normalization'],
                        gn_groups=unit['gn_groups'], epoch=epoch,
                        checkpoint_sha256=unit['checkpoint']['sha256'],
                        validation_log_sha256=unit['validation_log']['sha256'], selection_domain='validation')
        if require_checkpoint_binding:
            binding = checked_json(unit['checkpoint_binding'])
            if (any(binding.get(key) != value for key,value in expected.items())
                    or binding.get('verification_kind') != 'native_validation_confusion_exact'
                    or binding.get('confusion_exact') is not True
                    or binding.get('validation_confusion') != rows[epoch-1]['validation'][unit['view']]['confusion']
                    or binding.get('source_sha256') != {key:value['sha256'] for key,value in sources.items()}
                    or binding.get('split_sha256') != data['splits']['sha256']
                    or binding.get('evaluator_sha256') != tools['evaluator']['sha256']
                    or binding.get('validation_verifier_sha256') != tools['validation_verifier']['sha256']
                    or binding.get('channels_last') != unit['channels_last']
                    or binding.get('validation_backend_actual') != unit['validation_backend']
                    or binding.get('backend_probe_sha256') != unit['backend_probe']['sha256']
                    or binding.get('test_payloads_opened') is not False
                    or set(binding.get('runtime',{})) != {'torch','numpy','Pillow','CUDA','GPU'}
                    or binding['runtime']['torch'] != probe.get('torch')
                    or binding['runtime']['CUDA'] != probe.get('CUDA')):
                raise ValueError('Checkpoint lacks exact native validation-confusion verification for selected epoch/view/hash')
        if unit['selected_epoch'] != epoch or unit['selected_validation_core_miou'] != score:
            raise ValueError('Declared checkpoint differs from source best-checkpoint bookkeeping over epochs1..30')
        if (rm['run_stage'] != 'screen' or rm['test_payloads_accessed'] is not False
                or rm['final_eval_split'] != 'val' or len(rm['train_ids']) != 7038 or len(rm['val_ids']) != 1455):
            raise ValueError('Only full-data runs with unopened test payloads can be frozen')
        for split, field in [('train','train_ids'), ('val','val_ids')]:
            expected_names = {f'rgb_rt_{key}.png' for key,value in splits.items() if value == split}
            if set(rm[field]) != expected_names:
                raise ValueError('Source run frame identities differ from frozen authoritative splits')
        expected_tp = dict(epochs_completed=30, epochs_requested=30, test_evaluated=False,
                           img='1920x1080', train_frames=7038, train_frames_full=7038, batch=1,
                           amp='bf16', lr_schedule='cosine', warmup_epochs=1.0,
                           class_weights='median_freq', aug='none', unet_norm=unit['normalization'],
                           seed=unit['seed'], lr=0.001, accum_steps=1)
        if any(tp.get(key) != value for key,value in expected_tp.items()):
            raise ValueError('Native full-reference recipe confirmation metadata is required')
        if (unit['channels_last'] != tp['channels_last'] or tp['tf32'] is not False
                or tp['cudnn_benchmark'] is not False or rm.get('gn_groups') != 8):
            raise ValueError('Freeze must preserve model memory format/GN8 and nominal reference precision knobs')
        if unit['view'] == 'ema' and not 0 < tp['ema_decay'] < 1:
            raise ValueError('EMA weights require an EMA-enabled source run')
        unit['selected_epoch'] = epoch
    return manifest


def create_freeze(declaration, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('A freeze file already exists')
    frozen = copy.deepcopy(declaration)
    frozen['schema'] = SCHEMA
    frozen['preprocessing'] = copy.deepcopy(PREPROCESSING)
    frozen['created_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    validate_manifest(frozen)
    if any(Path(unit['output']).exists() for unit in frozen['units']):
        raise FileExistsError('A selected unit output already exists')
    with output.open('x', encoding='utf-8') as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    output.chmod(0o444)
    return sha(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    digest = create_freeze(json.loads(args.declaration.read_text()), args.output)
    print(json.dumps({'freeze': str(args.output), 'sha256': digest, 'test_payloads_opened': False}))
