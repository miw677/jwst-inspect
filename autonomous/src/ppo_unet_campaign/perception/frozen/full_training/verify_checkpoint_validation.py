"""Validation-only replay: bind a plain state dict to an exact logged epoch confusion."""
import argparse
import datetime as dt
import json
from pathlib import Path
import time

import evaluate_frozen_test as evaluation
from freeze_validation import checked_file, checked_json, sha, validate_manifest


def exact_binding(plan,unit,actual_confusion,runtime,actual_backend):
    rows = [json.loads(line) for line in checked_file(unit['validation_log']).read_text().splitlines() if line]
    expected = rows[unit['selected_epoch']-1]['validation'][unit['view']]['confusion']
    if actual_confusion != expected:
        raise ValueError('Native validation pooled confusion differs from the logged selected epoch; no binding issued')
    if actual_backend != unit['validation_backend']:
        raise ValueError('Validation backend differs from observed source contract')
    return dict(schema='unet-checkpoint-validation-binding-v1',run_id=unit['run_id'],view=unit['view'],
                normalization=unit['normalization'],gn_groups=unit['gn_groups'],epoch=unit['selected_epoch'],
                checkpoint_sha256=unit['checkpoint']['sha256'],validation_log_sha256=unit['validation_log']['sha256'],
                selection_domain='validation',verification_kind='native_validation_confusion_exact',
                confusion_exact=True,validation_confusion=actual_confusion,runtime=runtime,
                channels_last=unit['channels_last'],source_sha256={key:value['sha256'] for key,value in plan['sources'].items()},
                validation_backend_actual=actual_backend, backend_probe_sha256=unit['backend_probe']['sha256'],
                evaluator_sha256=sha(evaluation.__file__),validation_verifier_sha256=sha(__file__),
                split_sha256=plan['data']['splits']['sha256'],test_payloads_opened=False,
                verified_utc=dt.datetime.now(dt.timezone.utc).isoformat())


def verify(plan_path,plan_sha256,unit_id):
    plan_path = Path(plan_path)
    if sha(plan_path) != plan_sha256:
        raise ValueError('Validation plan SHA differs from reviewed plan')
    plan = json.loads(plan_path.read_text())
    validate_manifest(plan,require_checkpoint_binding=False)
    units = [unit for unit in plan['units'] if unit['unit_id']==unit_id]
    if len(units)!=1:
        raise ValueError('Unknown selected validation unit')
    unit = units[0]
    output = Path(unit['checkpoint_binding']['path'])
    attempt = output.with_suffix(output.suffix+'.attempt.json')
    if output.exists() or attempt.exists():
        raise FileExistsError('Use a new explicit verification-record path for a repeated validation replay')
    # Derive validation IDs exclusively from published split metadata. Never read
    # the frozen test ID list to choose validation payloads.
    splits = checked_json(plan['data']['splits'])
    ids = sorted(key for key,value in splits.items() if value=='val')
    if len(ids)!=1455 or any(splits[key]!='val' for key in ids):
        raise ValueError('Full independent validation split required')
    pb,M,net,runtime = evaluation.initialize_cuda(plan,unit,purpose='validation')
    import torch
    with attempt.open('x',encoding='utf-8') as stream:
        json.dump(dict(plan_sha256=plan_sha256,unit_id=unit_id,status='validation_started',
                       test_payloads_opened=False),stream,indent=2)
    total = M.Confusion(pb.NUM_CLASSES)
    started = time.monotonic()
    try:
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            for index,frame_id in enumerate(ids,1):
                conf,_ = evaluation.score_frame(plan,frame_id,pb,M,net)
                total.merge(conf)
                if index==1 or index%50==0 or index==len(ids):
                    print(json.dumps({'phase':'validation_checkpoint_verification','unit':unit_id,
                                      'frames':index,'total':len(ids),'wall_seconds':time.monotonic()-started}),flush=True)
        record = exact_binding(plan,unit,total.m,runtime,evaluation.current_backend_flags())
        record.update(validation_frames=len(ids),wall_seconds=time.monotonic()-started,
                      verifier_sha256=sha(__file__),plan_sha256=plan_sha256)
        with output.open('x',encoding='utf-8') as stream:
            json.dump(record,stream,indent=2,allow_nan=False)
        evaluation.persist(attempt,dict(status='validation_complete_exact',binding_sha256=sha(output),
                                        test_payloads_opened=False,wall_seconds=time.monotonic()-started))
        return record
    except BaseException as exc:
        evaluation.persist(attempt,dict(status='validation_failed_no_binding',error=f'{type(exc).__name__}: {exc}',
                                        actual_confusion=total.m,test_payloads_opened=False,
                                        wall_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--unit',required=True)
    args = parser.parse_args()
    verify(args.plan,args.plan_sha256,args.unit)
