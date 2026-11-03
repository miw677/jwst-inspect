from pathlib import Path
import json,hashlib,tarfile,os
root=Path('/root/methodology-correction-20261019');out=root/'prediction-retention144';assert not out.exists();out.mkdir();os.nice(15);sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();base=root/'mission-predictions140';assert json.loads((base/'status.json').read_bytes())['state']=='complete';files=[p for p in base.rglob('*') if p.is_file()];files+=[root/n for n in ['MISSION-COHORT-134.json','MISSION-PT-PRODUCER-160.json','MISSION-RASTER-PRODUCER-134.json','predict_mission140.remote.py','mission-predictions140-job.json','mission-predictions140.log']];files=sorted(set(files));records=[dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files];idx=out/'MEMBERS.json';idx.write_text(json.dumps(dict(files=records,all63_allmodels_bothdomains=True),indent=2));archive=root/'original63-corrected-predictions144.tar.gz';assert not archive.exists()
with tarfile.open(archive,'x:gz',compresslevel=1) as t:
 t.add(idx,arcname='MEMBERS.json')
 for p in files:t.add(p,arcname=p.relative_to(root).as_posix())
(out/'ARCHIVE.json').write_text(json.dumps(dict(path=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),members=len(records)),indent=2));(out/'status.json').write_text(json.dumps(dict(state='complete')))
