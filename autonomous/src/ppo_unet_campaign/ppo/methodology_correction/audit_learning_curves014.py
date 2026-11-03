"""Join retained learning-curve CSV to actual audited epoch histories; no plotting."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,hashlib,json
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):
    p=Path(p)
    with p.open('rb') as stream:d=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(p.resolve()),sha256=d,bytes=p.stat().st_size)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['curves-root','training-root','all-freeze','training-audit','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    freeze=read(a.all_freeze);audit=read(a.training_audit);assert audit['all_model_freeze_sha256']==ref(a.all_freeze)['sha256']
    rows=list(csv.DictReader((a.curves_root/'all-epoch-metrics.csv').open(newline='',encoding='utf-8')))
    assert len(rows)==30*len(freeze['models']);seen=set();histories={}
    for model in freeze['models']:
        key=(model['seed'],model['domain']);path=a.training_root/f'seed{key[0]}-{key[1]}/epoch-metrics.jsonl'
        histories[key]=[json.loads(x) for x in path.read_text().splitlines()]
    for row in rows:
        key=(int(row['seed']),row['training_domain']);epoch=int(row['epoch']);identity=(*key,epoch)
        assert identity not in seen and key in histories;seen.add(identity);h=histories[key][epoch-1]
        assert int(row['updates'])==h['updates']==epoch*65 and row['checkpoint_sha256']==h['checkpoint_sha256']
        for column,value in [('own_DEV_core',h['validation']['summary']['core']),('own_DEV_bus',h['validation']['summary']['bus']),('TRAIN_loss',h['loss']),('TRAIN_images_per_second',h['training_images_per_second']),('epoch_wall_seconds',h['epoch_wall_seconds'])]:assert float(row[column])==value
    assert seen=={(s,d,e) for s,d in histories for e in range(1,31)}
    result=dict(utc=datetime.now(timezone.utc).isoformat(),all120_epoch_CSV_rows_equal_audited_histories=True,
        all30epochs_per_model_retained=True,CSV=ref(a.curves_root/'all-epoch-metrics.csv'),
        figures=[ref(a.curves_root/f'seed{s}-learning-curves.{ext}') for s in freeze['selected_seed_prefix'] for ext in ['png','pdf']],
        selected_epochs=[dict(seed=m['seed'],training_domain=m['domain'],selected_epoch=m['selected_epoch']) for m in freeze['models']],
        training_audit=ref(a.training_audit),executed_auditor_source=ref(Path(__file__)),
        plot_regeneration_or_inference=False,visual_review_separate=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(ref(a.output)))
if __name__=='__main__':main()
