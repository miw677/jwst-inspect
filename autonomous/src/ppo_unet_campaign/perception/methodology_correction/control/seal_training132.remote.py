"""Seal every selected and nonselected full-run checkpoint plus portable/source provenance."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,tarfile,os
root=Path('/root/methodology-correction-20261019');out=root/'training-retention132';assert not out.exists();out.mkdir();os.nice(15);sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
try:
 assert json.loads((root/'matched-training120/status.json').read_bytes())['state']=='complete';assert json.loads((root/'portable126/status.json').read_bytes())['state']=='complete';freeze=json.loads((root/'ALL-MODELS-FROZEN120.json').read_bytes());assert freeze['all_equal_updates'];files=[]
 for model in freeze['models']:
  base=root/'matched-training120'/f"seed{model['seed']}-{model['domain']}";metrics=[json.loads(line) for line in (base/'epoch-metrics.jsonl').read_text().splitlines()];assert len(metrics)==30 and metrics[-1]['updates']==1950
  for row in metrics:assert sha(root/'matched-training120'/row['checkpoint'])==row['checkpoint_sha256']
  assert sha(root/'matched-training120'/model['weights'])==model['weights_sha256'];assert json.loads((base/'MODEL-FREEZE.json').read_bytes())['DEV_confusion_replay_exact']
 for folder in ['matched-training120','portable126','train-code033']:
  files.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 names=['ALL-MODELS-FROZEN120.json','PROTOCOL.json','PROTOCOL-FROZEN033.json','SPLIT.json','train-dev-data033.json','TRAINING-ACCEPTED-124.json','RENDERER-ACCEPTED-117.json','PT-DATA-PRODUCER-117.json','SPLIT-PROTOCOL-SCOPE-AMENDMENT-056.json','TRAINING-TIME-PREFIX-AMENDMENT-120.json','ANALYSIS-PREDECLARATION-131.json','train_matched120.remote.py','inference126.py','package_selected126.remote.py','matched-training120-job.json','matched-training120.log','portable126-job.json','portable126.log','model-runtime113/probe.json','model-runtime113/READY.json','data-QA119/RESULTS.json','data-QA119/ALL85-R-PT.png']
 names.extend(['runtime-ready143/READY.json','training-stage137/READY.json','runtime001/READY.json','runtime001/status.json','raster-runtime184-job.json','raster-runtime184.log','build_raster_runtime.remote.py'])
 for n in names:
  p=root/n
  if p.exists():files.append(p)
 files=sorted(set(files));records=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files];idx=out/'MEMBERS.json';idx.write_text(json.dumps(dict(files=records,all30checkpoints_percompletedmodel=True,all_seeds_and_nonselected_epochs_retained=True),indent=2));archive=root/'matched120-models-portable-source132.tar.gz';assert not archive.exists()
 with tarfile.open(archive,'x:gz',compresslevel=1) as t:
  t.add(idx,arcname='MEMBERS.json')
  for p in files:t.add(p,arcname=p.relative_to(root).as_posix())
 (out/'ARCHIVE.json').write_text(json.dumps(dict(path=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),members=len(records)),indent=2));(out/'status.json').write_text(json.dumps(dict(state='complete',models=len(freeze['models']),all_checkpoints_and_sources=True)))
except BaseException as e:(out/'status.json').write_text(json.dumps(dict(state='failed',error=type(e).__name__+': '+str(e),no_automatic_retry=True)));raise
