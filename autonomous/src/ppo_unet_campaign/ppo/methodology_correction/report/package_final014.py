"""Package actual accepted study, selected portable models and bound evidence."""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
from html.parser import HTMLParser
import argparse, ast, hashlib, json, shutil, subprocess, zipfile
from PIL import Image

HERE=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def ref(p):
    p=Path(p);return dict(path=str(p.resolve()),sha256=sha(p),bytes=p.stat().st_size)
def copy(source,target):
    assert source.is_file() and not target.exists();target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target);assert sha(source)==sha(target)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['viewer','pdf','portable-models','frozen-protocol','evidence-index','visual-review','output','archive','extraction','node']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--receipt',type=Path,default=HERE/'PORTABLE-DELIVERY-CHECK-014.json')
    a=p.parse_args();assert all(q.resolve().is_relative_to(HERE.resolve()) for q in [a.output,a.archive,a.extraction])
    assert a.receipt.resolve().is_relative_to(HERE.resolve()) and not a.receipt.exists()
    assert not any(q.exists() for q in [a.output,a.archive,a.extraction])
    visual=read(a.visual_review)
    assert visual['visual_pass'] is True and visual['PDF_sha256']==sha(a.pdf)
    data=read(a.viewer/'report-data.json')
    assert data['root_accepted_inputs'] is True and data['replay']['status']=='completed'
    assert data['browser_rehearsal_verified'] is False
    protocol=read(a.frozen_protocol);assert sha(a.frozen_protocol)==data['protocol']['source']['sha256']
    portable=read(a.portable_models/'INDEX.json')
    expected={(m['seed'],m['training_domain']):m for m in data['models']}
    assert len(expected)==len(data['models'])==portable['model_count']==len(portable['models'])
    assert portable['all_ownDEV_native_ID_parity_pass'] is True and portable['FINAL_access'] is False
    coverage=[];seen=set();manifest_paths=set()
    for item in portable['models']:
        rel=PurePosixPath(item['manifest']);assert rel.parts[0]==a.portable_models.name and '..' not in rel.parts and not rel.is_absolute()
        manifest=a.portable_models.joinpath(*rel.parts[1:]);m=read(manifest)
        manifest_paths.add(manifest.resolve())
        key=(m['seed'],m['training_domain'].lower());assert key in expected and key not in seen;seen.add(key)
        e=expected[key];assert sha(manifest)==item['manifest_sha256']==e['config']['sha256']
        assert m['training_protocol_sha256']==data['protocol']['source']['sha256']
        assert m['all_models_freeze_sha256']==portable['all_models_freeze_sha256']
        checks={}
        for name,record in m['files'].items():
            q=PurePosixPath(record['path']);assert not q.is_absolute() and '..' not in q.parts
            source=manifest.parent.joinpath(*q.parts).resolve();assert source.is_relative_to(manifest.parent.resolve())
            assert sha(source)==record['sha256'];checks[name]=dict(package_path='models/'+source.relative_to(a.portable_models.resolve()).as_posix(),sha256=record['sha256'])
        assert checks['weights']['sha256']==item['weights_sha256']==e['weights']['sha256']
        assert checks['constructor']['sha256']==protocol['constructor_sha256']
        assert checks['inference']['sha256']==protocol['inference_source_sha256']
        assert [row['capture_index'] for row in item['DEV_parity']]==list(range(65,85))
        assert all(row['exact_native_ID_parity'] is True for row in item['DEV_parity'])
        coverage.append(dict(seed=key[0],training_domain=key[1],manifest_package_path='models/'+manifest.relative_to(a.portable_models).as_posix(),manifest_sha256=sha(manifest),files=checks))
    assert seen==set(expected)
    assert {p.resolve() for p in a.portable_models.rglob('manifest.json')}==manifest_paths
    assert {r['device'] for r in portable['synthetic_CLI']}=={'cpu','cuda'}
    fixed=expected[(50,'pt')]['weights']['sha256']
    assert all(r['returncode']==0 and r['result']['weights_sha256']==fixed for r in portable['synthetic_CLI'])
    for test in portable['synthetic_CLI']:
        assert sha(a.portable_models/('synthetic-'+test['device']+'-ids.png'))==test['result']['prediction_sha256']
    evidence=read(a.evidence_index);assert evidence['actual_accepted_study'] is True
    runtime_guides=[r for r in evidence['files'] if r['package_path']=='models/TESTED-RUNTIME.md']
    assert len(runtime_guides)==1
    runtime_text=Path(runtime_guides[0]['path']).read_text(encoding='utf-8')
    assert 'Python 3.11.13' in runtime_text and '3.12, were not tested' in runtime_text
    evidence_paths={r['package_path'] for r in evidence['files']}
    for seed in data['protocol']['expected_seeds']:
        for extension in ['png','pdf']:
            assert f'evidence/learning-curves/seed{seed}-learning-curves.{extension}' in evidence_paths
    assert 'evidence/learning-curves/all-epoch-metrics.csv' in evidence_paths
    assert 'evidence/LEARNING-CURVES-DATA-AUDIT-014.json' in evidence_paths
    assert 'evidence/LEARNING-CURVES-REVIEW-014.json' in evidence_paths
    portable_files=[x for x in a.portable_models.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
    for source in portable_files:
        assert source.suffix.lower() in ['.pt','.py','.json','.md','.png']
        if source.suffix.lower()=='.pt':assert source.name=='weights.pt' and source.parent.joinpath('manifest.json').resolve() in manifest_paths
    for item in evidence['files']:
        assert Path(item['path']).suffix.lower() in ['.json','.py','.md','.txt','.csv','.pdf','.png','.js','.html','.css']
        assert 'checkpoints' not in PurePosixPath(item['package_path']).parts
    estimated_payload=sum(x.stat().st_size for x in a.viewer.rglob('*') if x.is_file())+a.pdf.stat().st_size+sum(x.stat().st_size for x in portable_files)+sum(item['bytes'] for item in evidence['files'])+1048576
    free_bytes=shutil.disk_usage(HERE).free
    required_bytes=int(3.1*estimated_payload)+536870912
    assert free_bytes>required_bytes,'Insufficient safe disk for output, ZIP and fresh extraction; preserve all artifacts, no cleanup'
    disk_preflight=dict(free_bytes=free_bytes,estimated_payload_bytes=estimated_payload,conservative_output_ZIP_extraction_plus_margin_bytes=required_bytes,no_raw_or_nonselected_checkpoints_copied=True)
    a.output.mkdir()
    for source in a.viewer.rglob('*'):
        if source.is_file():copy(source,a.output/source.relative_to(a.viewer))
    copy(a.pdf,a.output/'output/pdf'/a.pdf.name)
    for source in a.portable_models.rglob('*'):
        if source.is_file() and '__pycache__' not in source.parts:
            assert not any(part=='checkpoints' for part in source.parts)
            copy(source,a.output/'models'/source.relative_to(a.portable_models))
    for item in evidence['files']:
        source=Path(item['path']);assert sha(source)==item['sha256'] and source.stat().st_size==item['bytes']
        relative=PurePosixPath(item['package_path']);assert not relative.is_absolute() and '..' not in relative.parts
        copy(source,a.output.joinpath(*relative.parts))
    readme='''JWST simulated inspection and matched recognition study

Open index.html for the evidence viewer and technical.html for its appendix.
The reviewed four-page briefing is under output/pdf/. The unchanged original
flight movie is bundled among the display assets. No network is needed.

models/ contains every selected portable model, its manifest and ordinary CLI
implementation. All four models passed own-domain DEV CUDA mask parity;
literal full1080 CPU/CUDA CLI execution evidence covers fixed seed50-PT.
Follow models/TESTED-RUNTIME.md for the tested Python3.11.13 runtime and CLI;
the original portable README's Python3.12 suggestion was not tested.
No retraining is necessary for inference. Full study reproduction also needs the separately
published source capsule and hash-bound retained datasets/checkpoints.
evidence/ retains source-bound audits, all model attempts, all held-out cells,
the actual fixed-trajectory replay, normalized inputs and independent review.
evidence/learning-curves/ contains both selected seeds' original PNG/PDF
learning curves and the CSV with all120 epoch rows. These are own-domain DEV
and TRAIN diagnostics; they are separate from the held-out comparison.
Original raw arrays and nonselected checkpoints remain in their separately
hash-bound retained custody, rather than being duplicated in this package.

The completed delivery is the current controlled matched recognition study
and descriptive replay. Replay proposals were never flown. Fresh-model
flight performance, causal navigation gain, reproducible PPO improvement and
physical-camera generalization have not been established. Original failed
radiance criteria, dark views and poorly recognized components are retained.
Browser interaction/playback remains unverified because the existing local
file restriction was respected; no alternate browser/server was attempted.
Settled provider cost and canonical-custodian deposition remain separate.
'''
    (a.output/'README.txt').write_text(readme,encoding='utf-8')
    files=[dict(path=x.relative_to(a.output).as_posix(),bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(a.output.rglob('*')) if x.is_file()]
    manifest=dict(schema='jwst-matched-study-portable-delivery-v1',utc=datetime.now(timezone.utc).isoformat(),
        current_matched_study_delivery_complete=True,broad_PPO_improvement_established=False,
        new_flight=False,browser_rehearsal=False,normalized_input_sha256=data['normalized_input_sha256'],
        root_acceptance_sha256=data['root_acceptance_sha256'],model_coverage=coverage,files=files)
    (a.output/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(a.archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for source in sorted(a.output.rglob('*')):
            if source.is_file():archive.write(source,source.relative_to(a.output).as_posix())
    a.extraction.mkdir()
    with zipfile.ZipFile(a.archive) as archive:
        assert archive.testzip() is None
        for info in archive.infolist():
            rel=PurePosixPath(info.filename);assert not rel.is_absolute() and '..' not in rel.parts and '\\' not in info.filename
            target=a.extraction.joinpath(*rel.parts).resolve();assert target.is_relative_to(a.extraction.resolve())
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(info))
    for item in files:
        q=a.extraction/item['path'];assert q.stat().st_size==item['bytes'] and sha(q)==item['sha256']
    assert sha(a.extraction/'MANIFEST.json')==sha(a.output/'MANIFEST.json')
    assert (a.extraction/'MANIFEST.json').read_bytes()==(a.output/'MANIFEST.json').read_bytes()
    for model in coverage:
        assert sha(a.extraction/model['manifest_package_path'])==model['manifest_sha256']
        for item in model['files'].values():assert sha(a.extraction/item['package_path'])==item['sha256']
    images=0;sources=0
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[];self.ids=[]
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            if 'id' in attrs:self.ids.append(attrs['id'])
            for key in ['src','href']:
                if key in attrs:self.links.append(attrs[key])
    for source in a.extraction.rglob('*'):
        if not source.is_file():continue
        if source.suffix.lower() in ['.png','.jpg','.jpeg','.webp']:
            with Image.open(source) as image:image.verify()
            images+=1
        if source.suffix=='.py':ast.parse(source.read_text(encoding='utf-8'));sources+=1
        if source.suffix=='.js':
            check=subprocess.run([str(a.node),'--check',str(source)],capture_output=True,text=True)
            assert check.returncode==0,check.stderr
        if source.suffix=='.html':
            links=Links();links.feed(source.read_text(encoding='utf-8'));assert len(links.ids)==len(set(links.ids))
            for link in links.links:
                if link.startswith(('https://','http://','data:','mailto:')):continue
                if link.startswith('#'):assert link[1:] in links.ids;continue
                target=(source.parent/link.split('#')[0].split('?')[0]).resolve()
                assert target.is_relative_to(a.extraction.resolve()) and target.is_file(),link
    portable_data=read(a.extraction/'report-data.json')
    def refs(value):
        if isinstance(value,dict):
            if value.get('portable_path'):yield value
            for v in value.values():yield from refs(v)
        elif isinstance(value,list):
            for v in value:yield from refs(v)
    for item in refs(portable_data):assert sha(a.extraction/item['portable_path'])==item['sha256']
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),archive=ref(a.archive),manifest=ref(a.output/'MANIFEST.json'),
        payload_hashes_after_fresh_extraction=len(files),display_images_verified=images,
        Python_sources_parsed=sources,JS_syntax_pass=True,all_internal_static_links_pass=True,
        all_display_asset_hashes_pass=True,PDF_byte_identical_to_visually_reviewed=True,
        all_expected_selected_models_and_CLI_sources_bound=coverage,extracted_self_manifest_byte_identical=True,
        disk_capacity_preflight=disk_preflight,
        browser_rehearsal=False,model_inference_or_training=False,new_flight=False,
        current_matched_study_delivery_complete=True,broad_PPO_improvement_established=False)
    out=a.receipt;assert not out.exists()
    out.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))
if __name__=='__main__':main()
