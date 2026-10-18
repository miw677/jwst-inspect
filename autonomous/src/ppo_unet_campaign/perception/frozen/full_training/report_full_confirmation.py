"""Verify retained full confirmations and report validation trajectories; never select a model.

Only archive hashes and metadata are consumed. Checkpoints are streamed into SHA256,
never deserialized; no dataset paths are followed and no archive code is executed.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import tarfile

TRAINER_SHA = '5b7dab53b58d1e60bfb8794ba29d5179876e83899ead76a74fb111acbf564310'
SPLIT_SHA = '5db78ca4dac899739acae856d61b264964f5f2fabba490ddfa4bf9bba29490fd'
POLICY_SHA = '70b404eebcf46cd43d7d44c3a8bd5aa8d13d4f1cddcaff44fa8666716709b6bd'
PREREQUISITE = 'ef756010d2ef9de8eda5308c72dae6ace8fd937d'
CORE = ['sunshield', 'mirror', 'bus']
CLASSES = ['background', 'mirror', 'structure', 'sunshield', 'bus',
           'solar_array', 'antenna', 'sensor', 'mli', 'inspector']
RUNS = {'full-bn-ema-seed1-001': ('batch', 0.99, ['raw', 'ema'], 'full-seed1-job.json'),
        'full-gn-seed1-001': ('group', 0.0, ['raw'], 'full-gn-seed1-job.json')}
SOURCE_PATHS = {'trainer': 'code/benchmark/src/perception/perception_baseline.py',
                'metrics': 'code/benchmark/src/perception/metrics.py',
                'aliases': 'code/benchmark/interface/class_alias_map.json',
                'contract': 'code/digital_twin/interface/v1/semantic_labels_v1.json',
                'splits': 'code/splits.json'}
SOURCE_HASH_PINS = {'metrics':'ca0274b8654876d510a3ac5f8b9a0e5533d96f3c2f9a59603f55298fd33655d9',
                    'aliases':'06151e6a215797bfd628a93179955749248dfdd1346bc51f069c043aca58b852',
                    'contract':'58feaa1e7f8aa4f2cd492dcc7df38e5661e5e09b466c7dc8f888cd89d34ed2f0'}
BACKEND = {'matmul_allow_tf32': False, 'cudnn_allow_tf32': True, 'cudnn_benchmark': False}
MAX_PIXELS = 1455 * 1920 * 1080


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def same(actual, expected, label):
    """Strict recursive identity, with 1e-12 absolute tolerance for stored ratios.

    Integers, labels, missing-class semantics and support counts remain exact.
    This tolerance is far below displayed rounding and does not permit metric drift.
    """
    if isinstance(expected, float):
        require(type(actual) in (float, int) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), label)
    elif isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), label)
        for key in expected:
            same(actual[key], expected[key], label + '.' + key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), label)
        for a, b in zip(actual, expected):
            same(a, b, label)
    else:
        require(type(actual) is type(expected) and actual == expected, label)


def canonical_summary(cm):
    """Small independent verifier of shared metrics.py, truth rows/prediction columns.

    Union-zero classes are absent, FP-only classes have IoU zero, background is
    excluded from object means. No archived Python is imported or executed.
    """
    require(isinstance(cm, list) and len(cm) == 10
            and all(isinstance(row, list) and len(row) == 10 for row in cm)
            and all(type(x) is int and x >= 0 for row in cm for x in row), 'Invalid 10x10 confusion')
    support = list(map(sum, cm))
    total = sum(support)
    require(0 < total <= MAX_PIXELS, 'Confusion pixel count exceeds native validation or is empty')
    per = {}
    for c, name in enumerate(CLASSES):
        predicted = sum(row[c] for row in cm)
        tp = cm[c][c]
        union = support[c] + predicted - tp
        if not union:
            continue
        precision = tp / predicted if predicted else None
        recall = tp / support[c] if support[c] else None
        f1 = (2 * precision * recall / (precision + recall) if precision and recall else
              0.0 if precision is not None and recall is not None else None)
        per[name] = dict(IoU=tp / union, precision=precision, recall=recall,
                         f1=f1, support_px=support[c])
    require(all(name in per for name in CORE), 'All three core classes must be scored')
    objects = [name for name in CLASSES[1:] if name in per]
    summary = dict(mIoU_core=sum(per[name]['IoU'] for name in CORE) / 3,
                   mIoU_all=sum(per[name]['IoU'] for name in objects) / len(objects),
                   background_IoU=per.get('background', {}).get('IoU'),
                   pixel_accuracy=sum(cm[c][c] for c in range(10)) / total,
                   core_classes=CORE, core_classes_missing=[], classes_scored=sorted(per),
                   n_classes_scored=len(per), per_class=per)
    return summary, support


def validate_record(record):
    require(record['frames'] == 1455 and record['confusion_axes'] == 'rows=truth,cols=prediction',
            'Validation must use 1455 native frames and declared confusion axes')
    summary, support = canonical_summary(record['confusion'])
    same({key: record[key] for key in summary}, summary, 'CM-derived summary mismatch')
    same(record['mIoU_core_selection'], summary['mIoU_core'], 'Selection score differs from CM')
    return summary, support


def verify_archive(receipt_path, archives):
    receipt_path = Path(receipt_path)
    raw_receipt = receipt_path.read_bytes()
    receipt = read_json(raw_receipt)
    run = receipt.get('run')
    require(run in RUNS, 'Only predeclared full seed1 confirmations are supported')
    require(receipt.get('schema') == 'unet-owned-full-unit-receipt-v1'
            and receipt.get('local_recovery_verified') is True
            and receipt.get('all_members_hash_verified') is True
            and receipt.get('custodian_seal') is False,
            'Require an owned-custody verify_full_recovery.py receipt')
    archive = Path(archives) / (run + '-v1.tar.gz')
    require(PurePosixPath(receipt['local_archive']).name == archive.name
            and PurePosixPath(receipt['archive']).name == archive.name, 'Archive receipt identity mismatch')
    require(archive.stat().st_size == receipt['archive_bytes']
            and file_sha(archive) == receipt['archive_sha256'], 'Archive hash/size mismatch')
    prefix = 'runs/' + run + '/'
    required = {prefix + name for name in ['run_manifest.json', 'throughput.json',
                'perception_metrics.json', 'epoch_metrics.jsonl', 'selection.json', 'training.log']}
    required |= set(SOURCE_PATHS.values()) | {RUNS[run][3], 'backend-default-probe.json'}
    selected = {}
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        require(len(names) == len(set(names)), 'Duplicate archive members')
        for m in members:
            path = PurePosixPath(m.name)
            require(m.isfile() and not path.is_absolute() and '..' not in path.parts
                    and '\\' not in m.name and ':' not in m.name, 'Unsafe archive member')
            require(path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp', '.npy', '.npz'},
                    'Payload/image arrays are outside metadata reporting')
        require('MANIFEST.json' in names, 'Missing archive manifest')
        manifest_data = tar.extractfile('MANIFEST.json').read()
        require(digest(manifest_data) == receipt['manifest_sha256'], 'Manifest hash mismatch')
        manifest = read_json(manifest_data)
        for key, value in dict(schema='unet-completed-full-unit-retention-v1', run=run,
                               epochs=30, train_frames=7038, val_frames=1455,
                               test_opened=False, custodian_seal=False).items():
            same(manifest[key], value, 'Retention manifest.' + key)
        records = {row['path']: row for row in manifest['files']}
        require(len(records) == len(manifest['files']) == receipt['files'] == len(members)-1
                and set(records) == set(names)-{'MANIFEST.json'}, 'Member set differs from manifest')
        require(required <= set(records), 'Required full-run metadata missing')
        for m in members:
            if m.name == 'MANIFEST.json':
                continue
            record = records[m.name]
            require(m.size == record['bytes'], 'Member size mismatch: ' + m.name)
            # Every byte is hashed, including opaque checkpoints; none is deserialized.
            with tar.extractfile(m) as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == record['sha256'],
                        'Member hash mismatch: ' + m.name)
            if m.name in required:
                require(m.size <= 25_000_000, 'Oversize metadata member')
                selected[m.name] = tar.extractfile(m).read()
    evidence = dict(run=run, archive=archive.name, archive_bytes=receipt['archive_bytes'],
                    archive_sha256=receipt['archive_sha256'], manifest_sha256=receipt['manifest_sha256'],
                    recovery_receipt_sha256=digest(raw_receipt), all_members_verified=True,
                    member_sha256={name: records[name]['sha256'] for name in sorted(records)},
                    custodian_seal=False, retained_unix=manifest['retained_unix'])
    return run, selected, evidence


def check_fields(data, expected, label):
    for key, value in expected.items():
        require(key in data, label + ' missing ' + key)
        same(data[key], value, label + '.' + key)


def validate_unit(run, data, evidence):
    norm, decay, views, job_name = RUNS[run]
    prefix = 'runs/' + run + '/'
    get = lambda name: read_json(data[prefix + name])
    rm, tp, pm = (get(name) for name in ['run_manifest.json', 'throughput.json', 'perception_metrics.json'])
    rows = [read_json(line) for line in data[prefix+'epoch_metrics.jsonl'].splitlines() if line.strip()]
    require([row['epoch'] for row in rows] == list(range(1, 31)), 'Need all thirty unique completed epochs')
    source_hashes = {key: digest(data[path]) for key, path in SOURCE_PATHS.items()}
    require(source_hashes['trainer'] == TRAINER_SHA and source_hashes['splits'] == SPLIT_SHA,
            'Pinned source or published split mismatch')
    for key, expected in SOURCE_HASH_PINS.items():
        require(source_hashes[key] == expected, 'Pinned '+key+' source mismatch')
    splits = read_json(data[SOURCE_PATHS['splits']])
    require(set(splits.values()) <= {'train','val','test'}, 'Unknown split assignment')
    expected_ids = {sp: sorted('rgb_rt_' + key + '.png' for key, value in splits.items() if value == sp)
                    for sp in ['train', 'val']}
    require(len(expected_ids['train']) == 7038 and len(expected_ids['val']) == 1455,
            'Published full split counts differ')
    for sp in expected_ids:
        require(len(rm[sp+'_ids']) == len(set(rm[sp+'_ids']))
                and sorted(rm[sp+'_ids']) == expected_ids[sp], 'Exact full ' + sp + ' IDs mismatch')
    contract = read_json(data[SOURCE_PATHS['contract']])['classes']
    require(isinstance(contract, dict) and all('group2_mask' in row for row in contract.values()),
            'Require v1 Group2 semantic contract')
    families = list(dict.fromkeys(row['group2_mask'] for _, row in
                                 sorted(contract.items(), key=lambda pair: pair[1]['id'])))
    require(['background'] + families == CLASSES, 'Taxonomy IDs differ from audited Group2')
    require(read_json(data[SOURCE_PATHS['aliases']]).get('group2_core_classes') == CORE,
            'Alias core classes mismatch')
    check_fields(rm, dict(source_commit=PREREQUISITE, final_eval_split='val', test_payloads_accessed=False,
                          screen_manifest=None, ema_decay=decay, ema_buffers='average_float_copy_integer',
                          unet_norm=norm, gn_groups=8, select_weights='raw'), 'run_manifest')
    # RUN_STAGE=screen is the source's validation-only authorization mode; exact full
    # IDs/counts/resolution above distinguish these confirmations from subset screens.
    require(rm['run_stage'] == tp['run_stage'] == 'screen', 'Unexpected source authorization mode')
    require(rm['indexed_counts']['train'] == 7038 and rm['indexed_counts']['val'] == 1455,
            'Indexed full counts mismatch')
    expected_tp = dict(development_only=True, final_eval_split='val', test_evaluated=False,
                       ema_decay=decay, unet_norm=norm, select_weights='raw', optimizer_steps_total=30*7038,
                       amp='bf16', channels_last=True, tf32=False, cudnn_benchmark=False,
                       prefetch_factor=4, persistent_workers=True, pin_memory=True,
                       split_source='splits.json:'+SPLIT_SHA[:12], model='unet', seed=1,
                       img='1920x1080', batch=1, train_fraction=1.0, train_frames=7038,
                       train_frames_full=7038, lr=0.001, lr_schedule='cosine', warmup_epochs=1.0,
                       accum_steps=1, class_weights='median_freq', aug='none', workers=4,
                       epochs_completed=30, epochs_requested=30, interrupted=False,
                       resumed=False, resumed_from_epoch=0, examples_this_process=30*7038)
    check_fields(tp, expected_tp, 'throughput')
    check_fields(pm, dict(dataset_seed=50, seed=1, taxonomy='group2', renderer='rt', model='unet',
                         img='1920x1080', epochs=30, splits=dict(train=7038,val=1455,test=0),
                         evaluation_split='val', test_mIoU=None, development_only=True,
                         core_classes=CORE, core_classes_missing=[], unresolved_labels=[], ambiguous_labels=[],
                         amp='bf16', channels_last=True, tf32=False,
                         class_table_digest=source_hashes['contract'][:12],
                         split_source='splits.json:'+SPLIT_SHA[:12]), 'perception_metrics')
    fingerprint = hashlib.sha256(('split='+tp['split_source']+'|').encode())
    frame_split = {name:sp for sp,names in expected_ids.items() for name in names}
    for name in sorted(frame_split):
        fingerprint.update((frame_split[name]+':'+name+'|').encode())
    require(pm['split_fingerprint']==fingerprint.hexdigest()[:16], 'Stored consumed-split fingerprint mismatch')
    job = read_json(data[job_name])
    check_fields(job, dict(train_frames=7038,val_frames=1455,test_frames_opened=0), 'job')
    config = dict(DATASET_SEED='50', TAXONOMY='group2', RENDERER='rt', MODEL='unet',
                  IMG_W='1920', IMG_H='1080', AMP='bf16', CHANNELS_LAST='1', TF32='0',
                  EPOCHS='30', BATCH='1', SEED='1', ACCUM_STEPS='1', LR='0.001',
                  LR_SCHEDULE='cosine', WARMUP_EPOCHS='1', CLASS_WEIGHTS='median_freq',
                  EMA_DECAY='0.99' if decay else '0', SELECT_WEIGHTS='raw',
                  UNET_NORM=norm, FINAL_EVAL_SPLIT='val', WORKERS='4')
    check_fields(job['configuration'], config, 'launch configuration')
    log = data[prefix+'training.log'].decode('utf-8')
    require('DONE val_mIoU=' in log and 'class weights (median_freq over 300 train frames):' in log,
            'Missing completion or 300-frame class-weight evidence')
    probe = read_json(data['backend-default-probe.json'])
    check_fields(probe, dict(source_sha256=TRAINER_SHA, after_source_TF32_false=BACKEND,
                             NVIDIA_TF32_OVERRIDE=None), 'fresh backend probe')
    require(probe.get('torch') == '2.11.0+cu128' and probe.get('CUDA') == '12.8',
            'Expected Torch2.11+cu128 fresh backend probe')
    require(isinstance(tp['class_weight_table'], dict) and set(tp['class_weight_table'])==set(CLASSES),
            'Missing complete class weights')
    for weight in tp['class_weight_table'].values():
        require(isinstance(weight,dict) and set(weight)=={'weight','pixels'}
                and type(weight['pixels']) is int and weight['pixels']>=0
                and type(weight['weight']) in (int,float) and math.isfinite(weight['weight'])
                and .1<=weight['weight']<=10, 'Invalid median-frequency weight evidence')
    support = None
    series = []
    require(isinstance(tp['per_epoch'],list) and len(tp['per_epoch'])==30,
            'Throughput history must have exactly thirty epochs')
    for view in views:
        core, bus, per_class = [], [], []
        for row, duplicate in zip(rows, tp['per_epoch']):
            require(set(row['validation']) == set(views), 'Validation view set mismatch')
            same({key: duplicate[key] for key in row}, row, 'JSONL/throughput epoch identity')
            check_fields(row, dict(examples=7038, optimizer_steps_epoch=7038,
                                  optimizer_steps_attempted_epoch=7038,
                                  optimizer_steps_total=7038*row['epoch'],
                                  ema_updates=7038*row['epoch'] if decay else 0), 'optimizer/EMA counters')
            summary, this_support = validate_record(row['validation'][view])
            if support is None:
                support = this_support
            require(support == this_support, 'GT support differs across epochs/raw/EMA')
            same(row['val_mIoU'], round(row['validation']['raw']['mIoU_core'],6), 'rounded raw headline')
            core.append(summary['mIoU_core'])
            bus.append(summary['per_class']['bus']['IoU'])
            per_class.append({name: value['IoU'] for name,value in summary['per_class'].items()})
        best_index = max(range(30), key=lambda i: core[i])
        # This audits the source's bookkeeping, not a new recipe/model decision.
        series.append(dict(id=('bn_'+view if norm=='batch' else 'gn_raw'), run=run, view=view,
                           norm=norm, ema_decay=decay if view=='ema' else 0.0, epochs=list(range(1,31)),
                           core=core, bus=bus, per_class=per_class,
                           late=late_statistics(core[10:],bus[10:]),
                           source_checkpoint_bookkeeping=dict(epoch=best_index+1, core=core[best_index],
                                   rule='earliest maximum over epochs1..30; not recipe selection',
                                   checkpoint_sha256=evidence['member_sha256'][prefix+'unet_best_'+view+'.pt'])))
    selection = get('selection.json')
    raw = next(s for s in series if s['view']=='raw')
    check_fields(selection, dict(epoch=raw['source_checkpoint_bookkeeping']['epoch'], view='raw',
                                 val_mIoU_core=raw['source_checkpoint_bookkeeping']['core'],
                                 norm=norm, ema_decay=decay), 'existing raw selection bookkeeping')
    # torch.save writes filename-dependent ZIP roots: the selected and raw files
    # may have different bytes despite the same state. Bind both hashes without
    # making an unverified tensor-equality claim or deserializing either file.
    evidence['selected_raw_checkpoint_sha256'] = evidence['member_sha256'][prefix+'unet_best.pt']
    same(pm['best_val_mIoU'], raw['source_checkpoint_bookkeeping']['core'], 'Final raw best metadata')
    best_summary = rows[selection['epoch']-1]['validation']['raw']
    for key in ['mIoU_core','mIoU_all','background_IoU','pixel_accuracy','classes_scored']:
        same(pm[key], best_summary[key], 'Final raw validation versus logged best.'+key)
    same(pm['per_class_metrics'], best_summary['per_class'], 'Final raw per-class versus logged best')
    same(pm['evaluation_mIoU'], best_summary['mIoU_core'], 'Final raw evaluation score')
    evidence.update(source_sha256=source_hashes, backend_probe_sha256=digest(data['backend-default-probe.json']),
                    probe_torch=probe['torch'], probe_CUDA=probe['CUDA'])
    return dict(run=run, series=series, evidence=evidence, gt_support=support,
                class_weight_table=tp['class_weight_table'],
                split_fingerprint=pm['split_fingerprint'], dataset_fingerprint=pm['dataset_fingerprint'])


def late_statistics(core, bus):
    require(len(core)==len(bus)==20, 'Late window is exactly epochs11..30')
    return dict(window=[11,30], n=20, core_min=min(core), core_max=max(core),
                core_range=max(core)-min(core), core_mean=statistics.mean(core),
                core_population_sd=statistics.pstdev(core), bus_min=min(bus), bus_mean=statistics.mean(bus))


def verify_policy(policy, snapshot):
    raw = Path(policy).read_bytes()
    require(digest(raw)==POLICY_SHA, 'Wrong predeclared policy snapshot SHA')
    snap_raw = Path(snapshot).read_bytes()
    snap = read_json(snap_raw)
    check_fields(snap, dict(schema='unet-predeclared-selection-policy-snapshot-v1', source_sha256=POLICY_SHA,
                           captured_utc='2026-10-17T04:09:57.561837+00:00',
                           full_confirmation_selection_performed=False, test_payloads_opened=False,
                           final_flight_data_opened=False), 'policy snapshot')
    return dict(sha256=POLICY_SHA, snapshot_receipt_sha256=digest(snap_raw),
                captured_utc=snap['captured_utc'], late_window=[11,30],
                provisional_mean_loss_tolerance=0.01,
                interpretation='Review minimum/range/temporal population SD/mean and bus; no automatic winner. '
                'At most 0.01 absolute late mean loss versus paired raw baseline is provisional, not a promotion rule.')


def build_report(receipts, archives, policy, snapshot):
    policy_record = verify_policy(policy, snapshot)
    units = []
    for receipt in receipts:
        run, data, evidence = verify_archive(receipt, archives)
        require(run not in [u['run'] for u in units], 'Duplicate completed run')
        require(evidence['retained_unix'] > dt.datetime.fromisoformat(policy_record['captured_utc']).timestamp(),
                'Full completion retention must postdate predeclared policy snapshot')
        units.append(validate_unit(run,data,evidence))
    require(bool(units), 'At least one verified completed full run is required')
    units.sort(key=lambda u: list(RUNS).index(u['run']))
    base = units[0]
    for unit in units[1:]:
        for key in ['gt_support','class_weight_table','split_fingerprint','dataset_fingerprint']:
            same(unit[key],base[key], 'Cross-run parity.'+key)
        same(unit['evidence']['source_sha256'],base['evidence']['source_sha256'], 'Cross-run frozen source parity')
        same([unit['evidence']['probe_torch'],unit['evidence']['probe_CUDA']],
             [base['evidence']['probe_torch'],base['evidence']['probe_CUDA']], 'Cross-run probe runtime parity')
    series = [s for unit in units for s in unit['series']]
    raw = next((s for s in series if s['id']=='bn_raw'),None)
    comparisons = []
    if raw:
        for candidate in series:
            if candidate is raw:
                continue
            comparisons.append(dict(reference='bn_raw', candidate=candidate['id'],
                pairing='same training trajectory; optimizer-step EMA readout' if candidate['id']=='bn_ema'
                        else 'same seed1/splits/recipe except normalization and disabled EMA',
                candidate_minus_reference={key:candidate['late'][key]-raw['late'][key] for key in
                    ['core_min','core_range','core_mean','core_population_sd','bus_min','bus_mean']},
                recipe_selection_performed=False))
    available = [u['run'] for u in units]
    return dict(schema='unet-full-confirmation-descriptive-report-v1', reporter_sha256=file_sha(__file__),
                completed_available_units=available, pending_units=[run for run in RUNS if run not in available],
                pending_definition='Not supplied as a verified complete archive; no conclusion about live job status.',
                recipe_selection_performed=False, selected_model=None, test_payloads_opened=False,
                recipe=dict(train_frames=7038,val_frames=1455,epochs=30,seed=1,dataset_seed=50,
                            input='1920x1080',validation='native1920x1080',batch=1,accum_steps=1,
                            lr=0.001,schedule='cosine',warmup_epochs=1,class_weights='median_freq300',aug='none'),
                policy=policy_record, sources=[u['evidence'] for u in units], series=series, comparisons=comparisons,
                parity=dict(archive_and_all_member_hashes_verified=True, CM_derived_metrics_verified=True,
                    JSONL_throughput_identity_verified=True, exact_full_train_val_IDs_verified=True,
                    GT_support_equal_all_epochs_and_views=True, GT_support_equal_available_runs=True,
                    source_split_taxonomy_alias_metrics_equal_available_runs=True,
                    class_weights_equal_available_runs=True, same_seed_verified=True,
                    confusion_axes='rows=truth,cols=prediction', GT_support=base['gt_support'],
                    valid_pixels=sum(base['gt_support']), native_pixels=MAX_PIXELS,
                    ignored_pixels=MAX_PIXELS-sum(base['gt_support'])),
                precision=dict(training_AMP='bf16',validation_AMP=False,nominal_TF32_knob=False,
                    expected_historical_validation_backend=BACKEND,
                    evidence_scope='Hash-bound fresh-process probes and pinned source, not live-process instrumentation '
                                   'or proof that a particular convolution used TF32.',
                    model_memory_format='channels_last',input_memory_format='default_collate contiguous NCHW',
                    final_test_backend='Separate frozen evaluator disables matmul and cuDNN TF32; not run here.'))


def write_outputs(report, output):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    (output/'full_confirmation.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    with (output/'epochs.csv').open('x',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['series','run','view','epoch','core_mIoU','bus_IoU'] + CLASSES)
        for s in report['series']:
            for i in range(30):
                writer.writerow([s['id'],s['run'],s['view'],i+1,s['core'][i],s['bus'][i]]+
                                [s['per_class'][i].get(c) for c in CLASSES])
    fields=['core_min','core_max','core_range','core_mean','core_population_sd','bus_min','bus_mean']
    with (output/'late_window.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['series','window']+fields)
        for s in report['series']:
            writer.writerow([s['id'],'11..30']+[s['late'][key] for key in fields])
    fixture = report.get('software_fixture',False)
    lines=['# '+('SYNTHETIC SOFTWARE FIXTURE — NOT RESULTS' if fixture else 'Full-recipe validation confirmation'), '',
           'Descriptive results only. No recipe/model selection and no test payloads opened.', '',
           '7038 TRAIN / 1455 VAL; native 1920×1080 input and validation; 30 epochs; seed 1. '
           'Core is the mean IoU of sunshield, mirror and bus.', '',
           'Completed available: '+', '.join(report['completed_available_units'])+'.',
           'Pending evidence: '+(', '.join(report['pending_units']) or 'none')+'.', '',
           '| View | Late core min | Range | Population SD | Mean | Bus min | Bus mean |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for s in report['series']:
        lines.append('|'+s['id']+'|'+ '|'.join(f"{s['late'][key]:.6f}" for key in
                        ['core_min','core_range','core_population_sd','core_mean','bus_min','bus_mean'])+'|')
    lines += ['', 'Window 11–30 was fixed before confirmation completion by policy SHA256 `'+POLICY_SHA+
              '` captured 2026-10-17 04:09:57 UTC. Minimum/spread/mean and bus must be considered jointly; '
              'the 0.01 mean-loss tolerance is provisional. No automatic winner is computed.', '',
              'Raw and EMA share one training trajectory; EMA is not an independent training replicate. '
              'GN, when available, matches seed 1 and the full recipe except normalization and EMA disabled. '
              'Temporal population SD across 20 epochs includes learning trends and is not uncertainty across seeds. '
              'Missing units are not plotted or imputed.', '',
              'Checkpoint bookkeeping audits the source’s earliest maximum over epochs 1–30. '
              'It is distinct from the 11–30 recipe stability window and does not constitute a selected candidate.', '',
              'All archive members were SHA256-verified, including opaque checkpoints; no weights were unpickled. '
              'Confusions use truth rows and prediction columns. Ignored pixels are permitted, but exact GT support '
              'matches all epochs/views and available runs. Custody is owned retention, not a custodian seal.', '',
              'Precision qualification: training used bf16 AMP; validation used the source fp32 path without AMP. '
              'The nominal TF32=0 knob left matmul TF32 false and cuDNN TF32 true, benchmark false, in hash-bound '
              'fresh-process probes. This does not instrument the historical process or establish the kernels used. '
              'Model channels-last and collated contiguous NCHW input are separate. A future final-test evaluator '
              'disables both TF32 flags under its own frozen numerical contract; no such test is reported here.', '',
              'See full_confirmation.json for exact values, explicit parity checks, per-class trajectories, '
              'descriptive deltas, source/member hashes and available/pending identities. Plots are unsmoothed.']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'bn_raw':'#356ba2','bn_ema':'#16886e','gn_raw':'#945aa6'}
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey='row')
    for ax,metric,start,title in [(axes[0,0],'core',0,'Core: all 30 epochs'),
                                 (axes[0,1],'core',10,'Core: fixed late window'),
                                 (axes[1,0],'bus',0,'Bus: all 30 epochs'),
                                 (axes[1,1],'bus',10,'Bus: fixed late window')]:
        for s in report['series']:
            ax.plot(s['epochs'][start:],s[metric][start:],label=s['id'],color=colors[s['id']],
                    linewidth=1.4,marker='o',markersize=2.8)
        ax.set(title=title,xlabel='Epoch',ylabel='IoU',xlim=(11 if start else 1,30),ylim=(0,1))
        ax.set_xticks([11,15,20,25,30] if start else [1,5,10,15,20,25,30])
        ax.grid(alpha=.2);ax.legend(loc='best',fontsize=9)
    fig.suptitle('SYNTHETIC SOFTWARE FIXTURE — NOT RESULTS' if fixture else
                 'Full confirmation • 7038 TRAIN / 1455 VAL • 1920×1080 • seed 1 • validation only')
    pending=', '.join(report['pending_units']) or 'none'
    fig.text(.02,.015,'Unsmoothed observed epochs. Pending evidence: '+pending+'\n'
             'No model selection. Validation fp32 path; nominal TF32=0, probed cuDNN TF32 allowance true.',fontsize=8)
    fig.tight_layout(rect=(0,.065,1,.95))
    fig.savefig(output/'epoch_curves.png',dpi=170,metadata={'Software':'full-confirmation-report'})
    fig.savefig(output/'epoch_curves.pdf',metadata={'Creator':'full-confirmation-report','CreationDate':None,'ModDate':None})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified',type=Path,action='append',required=True,help='Repeat verified full recovery receipts')
    parser.add_argument('--archives',type=Path,required=True)
    parser.add_argument('--policy',type=Path,required=True)
    parser.add_argument('--policy-snapshot',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='Must not exist')
    args=parser.parse_args()
    require(not args.output.exists(),'Fresh output directory required')
    report=build_report(args.verified,args.archives,args.policy,args.policy_snapshot)
    write_outputs(report,args.output)
    print(json.dumps({'completed_available_units':report['completed_available_units'],
                      'pending_units':report['pending_units'],'recipe_selection_performed':False,
                      'test_payloads_opened':False,'reporter_sha256':report['reporter_sha256']}))


if __name__=='__main__':
    main()
