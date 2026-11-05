"""Export model settings and a workstation-only Slurm launcher."""
import argparse,getpass,io,json,math,os,re,secrets,shlex,subprocess,sys,uuid,zipfile
from collections import Counter
from pathlib import Path
from .config import ROOT,digest
from .slurm_export import code_pins


def validate(d):
    if not isinstance(d,dict) or d.get('schema_version')!='g2_model_setup_v2':raise ValueError('Unsupported model settings')
    for key,choices in [('mode',{'train','finetune','evaluate'}),('architecture',{'unet','deeplabv3'}),('initialization',{'random','backbone','checkpoint'}),('evaluation_role',{'val','test'})]:
        if d.get(key) not in choices:raise ValueError('Invalid '+key)
    if d['variant']!={'unet':'compact_unet','deeplabv3':'resnet50'}[d['architecture']]:raise ValueError('Model variant does not match architecture')
    if d['dataset']['renderer'] not in {'rt','pt','raster'} or d['dataset']['layout']!='factory':raise ValueError('Choose a supported Factory dataset renderer')
    if d['split']['source'] not in {'recorded','custom','proposal'} or d['split']['grouping'] not in {'frame','flight','family'}:raise ValueError('Invalid split specification')
    for value in d['split']['counts'].values():
        if value is not None and (type(value)is not int or value<0):raise ValueError('Split counts must be nonnegative integers')
    for key,lower,upper in [('seed',0,4294967295)]:
        if type(d[key])is not int or not lower<=d[key]<=upper:raise ValueError('Invalid '+key)
    for key in ('width','height'):
        value=d['input'][key]
        if type(value)is not int or not 8<=value<=4096 or value%8:raise ValueError('Model dimensions must be multiples of 8 within 8–4096')
    if d['input']['normalization']!='rgb_div_255' or d['input']['taxonomy']!='group2':raise ValueError('Unsupported preprocessing or class mapping')
    for key in ('epochs','batch'):
        if type(d['recipe'][key])is not int or d['recipe'][key]<1:raise ValueError('Invalid '+key)
    for key in ('lr','warmup'):
        value=d['recipe'][key]
        if type(value)not in (int,float) or not math.isfinite(value) or value<0 or key=='lr' and value==0:raise ValueError('Invalid '+key)
    for key,choices in [('schedule',{'none','cosine'}),('class_weights',{'none','median_freq'}),('augmentation',{'none','flipcrop'}),('precision',{'off','bf16','fp16'})]:
        if d['recipe'][key] not in choices:raise ValueError('Invalid recipe '+key)
    for key in ('cpus','memory_gib','hours'):
        if type(d['resources'][key])is not int or not 1<=d['resources'][key]<=512:raise ValueError('Invalid resource '+key)
    return d


def issues(d):
    result=[]
    if d['split']['source']=='proposal':result.append('A split proposal needs a concrete membership file before execution')
    if not d['split']['path']:result.append('Provide a split file')
    if d['mode']!='train' and d['initialization']!='checkpoint':result.append('Fine-tuning/evaluation require a segmentation checkpoint')
    if d['architecture']=='unet' and d['initialization']=='backbone':result.append('Compact U-Net has no pretrained-backbone adapter; use random or checkpoint initialization')
    if d['initialization']!='random' and (not d['weights']['path'] or not re.fullmatch('[a-fA-F0-9]{64}',d['weights']['sha256'])):result.append('Provide weights and their SHA-256')
    if not d['resources']['plan']:result.append('Provide a measured GPU plan before submission')
    if d['dataset']['prior_use'] in {'unknown','protected'}:result.append('Document development data eligibility; protected data are not supported by this launcher')
    if d['split']['grouping']!='frame' and not d['split']['group_map']:result.append('Provide frame-to-flight/family membership to validate grouping')
    return result


def export(d,config):
    d=validate(d);runtime=config['model_workspace']['runtime']
    package={'settings':d,'runtime':runtime,'source_pins':code_pins(),'pending':issues(d)}
    python=shlex.quote(runtime['python'])
    script='#!/bin/bash\nset -euo pipefail\nbundle="$(cd -- "$(dirname -- "$0")" && pwd)"\nrepo="${G2_REPO:-$HOME/jwst_inspect}"\nexport PYTHONPATH="$repo/benchmark/src${PYTHONPATH:+:$PYTHONPATH}"\nexec '+python+' -m dashboard.model_export --bundle "$bundle" "$@"\n'
    job='#!/bin/bash\nset -euo pipefail\n: "${G2_MODEL_BUNDLE:?Use submit.sh --submit}"\nrepo="${G2_REPO:-$HOME/jwst_inspect}"\nexport PYTHONPATH="$repo/benchmark/src${PYTHONPATH:+:$PYTHONPATH}"\nexec '+python+' -u -m dashboard.model_export --bundle "$G2_MODEL_BUNDLE" --run\n'
    note='Model workstation export\n\nRun bash submit.sh --plan, then bash submit.sh --submit. Only Slurm executes the model. The dashboard does not read arbitrary custom paths or run models. The source checkout defaults to $HOME/jwst_inspect (G2_REPO overrides it).\n\nPending requirements:\n'+('\n'.join(package['pending'])or'None declared; workstation preflight still required.')+'\n\nCounts describe expected membership and never create or overwrite a split. Splits must be JSON frame ID -> train|val|test. Group maps are JSON frame ID -> flight/family ID. Whole groups and renderer counterparts stay together. Factory inputs require rgb_<renderer>_<frame>.png, semantic_segmentation_<frame>.png and segmentation_classes_<frame>.json. Flight captures must first be prepared in that layout with preserved flight grouping; raw flight folders are not silently treated as Factory data. Raster requires prepared RGB PNGs, not dashboard HDR previews.\n\nThe resource plan must be measured for this model/input/batch recipe. The exported CPU/memory/time values are requests, not measured evidence. Preflight validates the plan through jwst-gpu-plan. Outputs use your scratch benchmark/scene_check experiment folder. The launcher refuses repeated submission. Model settings, source hashes, input pins, output and Slurm ID are retained. Training selects on validation and reports development test metrics through the existing trainer. Evaluation uses only the explicitly selected role; no val/test fallback. Checkpoint initialization uses strict architecture loading and fresh optimizer state; it is not optimizer resume.\n'
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED)as z:
        for name,value in {'settings.json':json.dumps(d,indent=2),'model-job.json':json.dumps(package,indent=2),'submit.sh':script,'model.sbatch':job,'README.txt':note}.items():z.writestr(name,value)
    return stream.getvalue()


class ModelExport:
    enabled=False
    def __init__(self,config):self.config=config;self.token=secrets.token_urlsafe(32)
    def public(self):return {'enabled':self.enabled,'token':self.token if self.enabled else None}


def preflight(package):
    d=validate(package['settings']);pending=issues(d)
    if pending:raise ValueError('; '.join(pending))
    for relative,sha in package['source_pins'].items():
        path=(ROOT.parent/relative).resolve()
        if not path.is_relative_to(ROOT.parent.resolve()) or digest(path)!=sha:raise ValueError('Code changed since export: '+relative)
    dataset=Path(d['dataset']['path']).expanduser().resolve(strict=True)
    if (dataset/'dataset').is_dir():dataset=dataset/'dataset'
    if (dataset/'split_lineage.json').exists() or (dataset.parent/'split_lineage.json').exists():raise ValueError('Registry-bound data require the registry consumer workflow, not a split-file override')
    split=Path(d['split']['path']).expanduser().resolve(strict=True);table=json.loads(split.read_text())
    if not isinstance(table,dict) or not table or any(v not in {'train','val','test'} for v in table.values()):raise ValueError('Expected a frame-to-train/val/test split JSON')
    counts=Counter(table.values());pins={str(split):digest(split)}
    if d['split'].get('sha256') and pins[str(split)]!=d['split']['sha256']:raise ValueError('Recorded split SHA-256 mismatch')
    for role,wanted in d['split']['counts'].items():
        if wanted is not None and counts[role]!=wanted:raise ValueError(f'{role} count differs: expected {wanted}, found {counts[role]}')
    for key in table:
        if not key.isdigit() or key!=f'{int(key):04d}':raise ValueError('Factory split keys must match zero-padded frame IDs')
        for name in (f'rgb_{d["dataset"]["renderer"]}_{key}.png',f'semantic_segmentation_{key}.png',f'segmentation_classes_{key}.json'):
            if not(dataset/name).is_file():raise ValueError('Missing dataset input: '+name)
    if d['split']['grouping']!='frame':
        path=Path(d['split']['group_map']);groups=json.loads(path.read_text());roles={};pins[str(path.resolve())]=digest(path)
        for key,role in table.items():
            if key not in groups:raise ValueError('Missing group membership: '+key)
            group=str(groups[key]);roles.setdefault(group,set()).add(role)
        if any(len(values)>1 for values in roles.values()):raise ValueError('A flight/family crosses split roles')
    if d['mode']!='evaluate' and (not counts['train'] or not counts['val']):raise ValueError('Training requires nonempty train and validation splits')
    if d['mode']=='evaluate' and not counts[d['evaluation_role']]:raise ValueError('Selected evaluation split is empty')
    if d['initialization']!='random':
        path=Path(d['weights']['path']).resolve(strict=True);pins[str(path)]=digest(path)
        if pins[str(path)].lower()!=d['weights']['sha256'].lower():raise ValueError('Weights SHA-256 mismatch')
    contract=ROOT.parent/package['runtime']['contract'];pins[str(contract)]=digest(contract)
    plan=Path(d['resources']['plan']).resolve(strict=True);gpu=json.loads(plan.read_text());pins[str(plan)]=digest(plan)
    comment=subprocess.check_output(['jwst-gpu-plan','comment',str(plan)],text=True).strip()
    if gpu['expected_wall_s']['value']>d['resources']['hours']*3600:raise ValueError('Slurm limit is shorter than the measured plan estimate')
    return {'dataset':str(dataset),'split':str(split),'counts':dict(counts),'pins':pins,'comment':comment,'shards':gpu['gres_shards']}


def run_model(package,proof,out):
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Model execution requires a Slurm allocation')
    d=package['settings'];r=d['recipe'];inp=d['input']
    for key in ('B3_MANIFEST','B3_MANIFEST_SHA256','RESUME','DATASET_TRAIN_FRAC','DATASET_VAL_FRAC','TRAIN_FRACTION','BACKBONE_SHA256'):
        os.environ.pop(key,None)
    env={'DATASET':proof['dataset'],'SPLITS':proof['split'],'OUT':str(out),'DATASET_LAYOUT':'factory','TAXONOMY':'group2','RENDERER':d['dataset']['renderer'],'MODEL':'unet'if d['architecture']=='unet'else'deeplabv3_r50','BACKBONE_WEIGHTS':d['weights']['path']if d['initialization']=='backbone'else'random_init','BACKBONE_SHA256':d['weights']['sha256'],'CONTRACT_PATH':str(ROOT.parent/package['runtime']['contract']),'IMG_W':inp['width'],'IMG_H':inp['height'],'SEED':d['seed'],'EPOCHS':r['epochs'],'BATCH':r['batch'],'LR':r['lr'],'LR_SCHEDULE':r['schedule'],'WARMUP_EPOCHS':r['warmup'],'CLASS_WEIGHTS':r['class_weights'],'AUG':r['augmentation'],'AMP':r['precision'],'WORKERS':d['resources']['cpus'],'MLFLOW_ENABLED':0,'DEV_ONLY':1,'RESUME':0,'ACCUM_STEPS':1,'TRAIN_FRACTION':1,'CHANNELS_LAST':0,'TF32':0,'CUDNN_BENCHMARK':0}
    os.environ.update({k:str(v)for k,v in env.items()});sys.path.insert(0,str(ROOT/'src/perception'))
    import perception_baseline as pb
    if not pb.torch.cuda.is_available():raise ValueError('Allocated model job has no CUDA device')
    builder=pb.build_model
    def build(classes):
        net=builder(classes)
        if d['initialization']=='checkpoint':net.load_state_dict(pb.torch.load(d['weights']['path'],map_location='cpu',weights_only=True),strict=True)
        return net
    pb.build_model=build
    if d['mode']!='evaluate':
        code=pb.main()
        if code not in (None,0):raise RuntimeError('Trainer failed with code '+str(code))
    else:
        pb.torch.manual_seed(d['seed']);items=[x for x in pb.index_dataset()if x[3]==d['evaluation_role']]
        if len(items)!=proof['counts'][d['evaluation_role']]:raise ValueError('Indexed evaluation count differs from split')
        net=build(pb.NUM_CLASSES).to('cuda');loader=pb.torch.utils.data.DataLoader(pb.SegDS(items,native=True),batch_size=1,shuffle=False,num_workers=d['resources']['cpus'])
        _,summary,_=pb.evaluate(net,loader,'cuda',full=True)
        (out/'evaluation.json').write_text(json.dumps({'role':d['evaluation_role'],'frames':len(items),'metrics':summary,'checkpoint_sha256':d['weights']['sha256']},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True)
    for key in ('plan','submit','run'):g.add_argument('--'+key,action='store_true')
    a=p.parse_args();b=a.bundle.resolve();package=json.loads((b/'model-job.json').read_text());proof=preflight(package)
    if a.plan:print(json.dumps(proof,indent=2));return
    receipt=b/'submission.json'
    if a.run:
        record=json.loads(receipt.read_text())
        if digest(b/'model-job.json')!=record['manifest_sha256'] or proof['pins']!=record['proof']['pins']:raise ValueError('Job inputs changed after submission')
        run_model(package,proof,Path(record['output']));return
    name=re.sub('[^a-z0-9]+','-',package['settings']['experiment'].lower()).strip('-')[:80]or'model'
    out=Path('/data/scratch')/getpass.getuser()/'benchmark/scene_check'/name/('model_'+uuid.uuid4().hex)
    with receipt.open('x')as f:json.dump({'state':'submission_pending_or_unknown','output':str(out),'proof':proof,'manifest_sha256':digest(b/'model-job.json')},f,indent=2)
    out.mkdir(parents=True);(out/'settings.json').write_text(json.dumps(package,indent=2));r=package['settings']['resources']
    env=dict(os.environ,G2_MODEL_BUNDLE=str(b),G2_REPO=str(ROOT.parent))
    job=subprocess.check_output(['sbatch','--parsable','--partition=batch','--gres=shard:user:'+str(proof['shards']),'--cpus-per-task='+str(r['cpus']),'--mem='+str(r['memory_gib'])+'G','--time='+str(r['hours'])+':00:00','--comment='+proof['comment'],'--output='+str(out/'job.log'),str(b/'model.sbatch')],env=env,text=True).strip()
    record=json.loads(receipt.read_text());record.update(job_id=job,state='submitted');receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))

if __name__=='__main__':main()
