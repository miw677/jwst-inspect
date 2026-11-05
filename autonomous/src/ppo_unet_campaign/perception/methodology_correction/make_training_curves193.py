"""CPU-only curves and late-window summaries from immutable complete training evidence."""
from pathlib import Path
import argparse,json,hashlib,tarfile,csv,statistics,io
p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--archive-sha256',required=True);p.add_argument('--output',required=True);a=p.parse_args()
archive=Path(a.archive).resolve();base=Path('/data/scratch2/<member>/ppo-unet-integration-20h/methodology-correction-001').resolve();archive.relative_to(base);out=Path(a.output).resolve();out.relative_to(base);assert not out.exists()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();assert sha(archive)==a.archive_sha256
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out.mkdir();rows=[];summaries=[]
with tarfile.open(archive) as t:
 members=json.load(t.extractfile('MEMBERS.json'))['files'];pins={r['path']:r for r in members}
 def checked(name):
  d=t.extractfile(name).read();assert len(d)==pins[name]['bytes'] and hashlib.sha256(d).hexdigest()==pins[name]['sha256'];return d
 freeze=json.loads(checked('ALL-MODELS-FROZEN120.json'));assert freeze['all_equal_updates'];seeds=freeze['selected_seed_prefix'];assert seeds==[50,51,52][:len(seeds)] and len(freeze['models'])==2*len(seeds)
 for seed in seeds:
  fig,axes=plt.subplots(2,2,figsize=(11,7.3),constrained_layout=True)
  for domain,color in [('raster','#2363a8'),('PT','#ba4a12')]:
   model=next(x for x in freeze['models'] if x['seed']==seed and x['domain']==domain);name=f'seed{seed}-{domain}';history=[json.loads(x) for x in checked('matched-training120/'+name+'/epoch-metrics.jsonl').decode().splitlines()];assert [x['epoch'] for x in history]==list(range(1,31)) and history[-1]['updates']==1950
   selected=history[model['selected_epoch']-1];assert selected['validation']['summary']==model['selected_DEV'];late=history[10:30]
   summary=dict(seed=seed,domain=domain,epochs=30,updates=1950,selected_epoch=model['selected_epoch'],weights_sha256=model['weights_sha256'],late_window=[11,30],scope='Descriptive own-domain DEV on65TRAIN20DEV controlled study;not7038native stability benchmark')
   for metric in ['core','bus']:
    values=[x['validation']['summary'][metric] for x in late];summary[metric]=dict(minimum=min(values),maximum=max(values),range=max(values)-min(values),population_SD=statistics.pstdev(values),mean=statistics.mean(values))
   summaries.append(summary)
   for x in history:rows.append(dict(seed=seed,training_domain=domain,epoch=x['epoch'],updates=x['updates'],own_DEV_core=x['validation']['summary']['core'],own_DEV_bus=x['validation']['summary']['bus'],TRAIN_loss=x['loss'],TRAIN_images_per_second=x['training_images_per_second'],epoch_wall_seconds=x['epoch_wall_seconds'],checkpoint_sha256=x['checkpoint_sha256']))
   x=[r['epoch'] for r in history]
   for ax,key,label in [(axes[0,0],'core','Own-domain DEV core IoU'),(axes[0,1],'bus','Own-domain DEV bus IoU')]:
    values=[r['validation']['summary'][key] for r in history];ax.plot(x,values,label=domain+' trained',color=color);ax.scatter([model['selected_epoch']],[values[model['selected_epoch']-1]],color=color,marker='o',s=28);ax.set_ylabel(label);ax.set_ylim(0,1)
   axes[1,0].plot(x,[r['loss'] for r in history],label=domain+' trained',color=color);axes[1,0].set_ylabel('TRAIN weighted cross-entropy')
   axes[1,1].plot(x,[r['training_images_per_second'] for r in history],label=domain+' trained',color=color);axes[1,1].set_ylabel('TRAIN images / second')
  for ax in axes.flat:ax.set_xlabel('Epoch');ax.set_xlim(1,30);ax.grid(alpha=.2);ax.legend(fontsize=8)
  fig.suptitle(f'Fixed paired seed {seed}: all 30 epochs / 1950 updates per model\nOwn-domain DEV selects core, bus, earliest; circles mark fixed selected epochs',fontsize=12)
  for suffix in ['png','pdf']:fig.savefig(out/f'seed{seed}-learning-curves.{suffix}',dpi=170)
  plt.close(fig)
with (out/'all-epoch-metrics.csv').open('x',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(out/'LATE11-30-STATISTICS.json').write_text(json.dumps(dict(source_archive=str(archive),source_archive_sha256=a.archive_sha256,all_models_frozen_before_FINAL=True,complete_seed_prefix=seeds,all_complete_models=summaries,model_selection_unchanged=True,uncertainty='Descriptive epoch statistics;not independent repeated experiments',matplotlib=matplotlib.__version__),indent=2))
source=Path(__file__).resolve();(out/'make_training_curves193.py').write_bytes(source.read_bytes());files=[p for p in sorted(out.iterdir()) if p.is_file()];records=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in files];index=out/'MEMBERS.json';index.write_text(json.dumps(dict(files=records),indent=2));target=base/'training-curves193.tar.gz';assert not target.exists()
with tarfile.open(target,'x:gz') as t:
 t.add(index,arcname='MEMBERS.json')
 for file in files:t.add(file,arcname=file.name)
record=dict(path=target.name,bytes=target.stat().st_size,sha256=sha(target),members=len(records));(out/'ARCHIVE.json').write_text(json.dumps(record,indent=2));target.chmod(0o444)
for file in out.iterdir():
 if file.is_file():file.chmod(0o444)
print(json.dumps(dict(complete=True,archive=record,models=len(summaries),epochs_per_model=30,CPU_only=True)))
