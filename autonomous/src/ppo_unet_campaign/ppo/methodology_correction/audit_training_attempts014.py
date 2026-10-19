"""Reconcile all planned/started models against retained run and archive index."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json

HERE=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(p):
    p=Path(p);return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['training-root','archive-members','training-audit','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();assert a.output.resolve().is_relative_to(HERE.resolve()) and not a.output.exists()
    tree=a.training_root;freeze=read(tree/'ALL-MODELS-FROZEN.json');status=read(tree/'status.json')
    audit=read(a.training_audit);members=read(a.archive_members)['files']
    assert status['state']=='complete' and audit['all_model_freeze_sha256']==sha(tree/'ALL-MODELS-FROZEN.json')
    seeds=freeze['selected_seed_prefix'];assert seeds==[50,51,52][:len(seeds)] and seeds
    names={m['path'] for m in members};actual_dirs={p.name for p in tree.glob('seed*-*') if p.is_dir()}
    expected_dirs={f'seed{s}-{d}' for s in seeds for d in ['raster','PT']}
    assert actual_dirs==expected_dirs
    assert not any('failed' in p.lower() for p in names if p.startswith('matched-training120/'))
    rows=[];stop=tree/'SEED-BUDGET-STOP.json'
    if len(seeds)<3:
        budget=read(stop)
        assert budget['all_started_pairs_complete'] and budget['completed_seed_prefix']==seeds
        assert budget['next_seed']==[50,51,52][len(seeds)]
        assert 'Clock/throughputonly' in budget['reason']
    else: assert not stop.exists()
    for seed in [50,51,52]:
        for domain in ['raster','PT']:
            base=tree/f'seed{seed}-{domain}'
            if seed in seeds:
                f=read(base/'MODEL-FREEZE.json')
                assert f in freeze['models'] and f['updates']==1950 and f['epochs']==30
                history=[json.loads(line) for line in (base/'epoch-metrics.jsonl').read_text().splitlines()]
                assert len(history)==30 and history[-1]['updates']==1950
                checkpoints=[x for x in members if x['path'].startswith(f'matched-training120/seed{seed}-{domain}/checkpoints/')]
                assert len(checkpoints)==30
                byname={x['path']:x for x in checkpoints}
                for epoch in history:
                    assert byname['matched-training120/'+epoch['checkpoint']]['sha256']==epoch['checkpoint_sha256']
                row=dict(seed=seed,training_domain=domain.lower(),status='complete',
                    reason='Actual full30epoch1950update model; own-domain DEV selection independently audited.',
                    started_utc=None,receipt=ref(base/'MODEL-FREEZE.json'),
                    available_results=[ref(base/'epoch-metrics.jsonl'),ref(base/'SELECTED-DEV-REPLAY.json')],
                    updates_completed=1950,wall_s=f['wall_seconds'])
            else:
                assert not base.exists() and not (tree/f'seed{seed}-orders.json').exists()
                assert not any(x.startswith(f'matched-training120/seed{seed}-') for x in names)
                row=dict(seed=seed,training_domain=domain.lower(),status='not_started',
                    reason='Excluded before initialization by the prospective fixed-prefix clock estimate; no accuracy comparison or partial computation.',
                    started_utc=None,receipt=ref(stop),available_results=[],updates_completed=0,wall_s=0)
            rows.append(row)
    result=dict(utc=datetime.now(timezone.utc).isoformat(),selected_seed_prefix=seeds,
        all_planned_seed_ids=[50,51,52],attempts=rows,
        all_started_failed_incomplete_attempts_reconciled=True,
        no_started_model_omitted=True,all30checkpoints_per_complete_model_bound=True,
        no_winner_seed_selection=True,actual_start_times_not_logged=True,
        zero_not_started_wall_definition='No model initialization or fit was started; zero is operation absence, not an imputed measured duration.',
        complete_status=ref(tree/'status.json'),training_audit=ref(a.training_audit),archive_members=ref(a.archive_members),
        FINAL_pixels_or_models_inferred=False)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),sha256=sha(a.output),complete_models=2*len(seeds),planned_models=6)))
if __name__=='__main__':main()
