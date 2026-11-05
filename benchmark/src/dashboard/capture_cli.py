"""Group 2 agent CLI: setup, plan, run and verify dashboard capture settings."""
import argparse,copy,fcntl,getpass,io,json,os,shlex,shutil,subprocess,sys,time,zipfile
from pathlib import Path
from .camera_distance import validate_distance,validate_framing
from .config import ROOT,digest,load_config
from .setup_catalog import load_setup
from .capture_progress import limits,monitor,reconciliation

def write(path,value):
    path=Path(path)
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False)

def runtime(args):
    root=args.directory.resolve()
    if root.exists():raise ValueError('Use a new runtime build folder')
    root.mkdir(parents=True)
    source=Path('/data/shared/assets/digital_twin/rasterized_arm/current').resolve()
    pins={}
    for name in ('tools/build_raster_env.sh','tools/raster_env_freeze.py','environment/raster-nvdiffrast.requirements.lock'):
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,target);pins[name]=digest(target)
    target=Path('/data/scratch')/getpass.getuser()/'envs/raster-nvdiffrast'
    script=['#!/bin/bash','#SBATCH --partition=cpu','#SBATCH --cpus-per-task=16','#SBATCH --mem=32G','#SBATCH --time=01:00:00','set -euo pipefail','cd '+shlex.quote(str(root))]
    for name,sha in pins.items():script.append('echo '+shlex.quote(sha+'  '+name)+' | sha256sum -c -')
    script+=['export DT_RASTER_ENV='+shlex.quote(str(target)),'export DT_PACKAGE_ROOT='+shlex.quote(str(root)),'export DT_RASTER_ENV_SRC='+shlex.quote(str(root/'sources')),'exec bash tools/build_raster_env.sh']
    (root/'build.sbatch').write_text('\n'.join(script)+'\n')
    write(root/'runtime-source.json',{'published_version':str(source),'source_pins':pins,'target':str(target)})
    return {'submitted':False,'build_command':shlex.join(['sbatch','--output='+str(root/'build.log'),str(root/'build.sbatch')]),'python':str(target/'bin/python'),'note':'Explicit CPU build; refuses an existing target. Shared environments are untouched.'}

def request(settings):
    return {'experiment':settings['name'],'viewpoint_source':'randomized','resolution':settings['resolution'],
            'lighting':settings['lighting_condition'],'fills':settings.get('directional_fill_multipliers') or {},
            'exposure_ev':settings.get('exposure_offset_ev'),'seed':settings['seed'],'budget':settings['image_count'],'renderers':settings['renderers'],'camera_distance_m':settings.get('camera_distance_m'),'camera_framing':settings.get('camera_framing')}

def setup(args):
    root=args.directory.resolve();root.mkdir(parents=True,exist_ok=True)
    config=load_config(args.config)
    config={k:v for k,v in config.items() if not k.startswith('_')}
    raster=args.raster_python or Path('/data/scratch')/getpass.getuser()/'envs/raster-nvdiffrast/bin/python'
    for section in ('dataset_capture','lighting_probe'):config[section]['raster_python']=str(raster.expanduser().absolute())
    scene=config.get('generation_workspace', {}).get('locked_scene', {})
    for key in ('manifest','root_file'):
        if scene.get(key):
            parent=str(Path(scene[key]).parent)
            if parent not in config['data_roots']:config['data_roots'].append(parent)
    if args.reference_root:
        old='/CONFIGURE/held-triplet-reference';new=str(args.reference_root.resolve())
        config=json.loads(json.dumps(config).replace(old,new))
    settings={'name':args.name,'viewpoint_source':args.source,'renderers':args.renderers,
              'resolution':args.resolution,'seed':50,'lighting_condition':'recorded',
              'exposure_offset_ev':None,'directional_fill_multipliers':{},
              'policy':'scripted','playbook':{'id':'whole-spacecraft'},
              'episode_steps':100,'capture_interval_steps':50,'image_count':100}
    distance=getattr(args,'camera_distance',None)
    if distance is not None:
        if args.source!='randomized':raise ValueError('Camera distance applies to randomized views only')
        settings['camera_distance_m']=validate_distance(dict(zip(('min','max'),distance)))
    framing=validate_framing(getattr(args,'camera_framing',None))
    if framing!='template':
        if args.source!='randomized':raise ValueError('Camera framing applies to randomized views only')
        settings['camera_framing']=framing
    for path in (root/'config.json',root/'settings.json'):
        if path.exists():raise ValueError('Setup refuses to overwrite '+str(path))
    write(root/'config.json',config);write(root/'settings.json',settings)
    return {'config':str(root/'config.json'),'settings':str(root/'settings.json'),'submitted':False,
            'next':'Edit settings or use a dashboard settings JSON; then plan. Small flight default: 2 captures.'}

def readiness(config,settings):
    paths=[]
    source=settings.get('viewpoint_source')
    if source=='randomized':
        for pin in config['dataset_capture']['pins']:
            if digest(pin['path'])!=pin['sha256']:raise ValueError('Input pin changed: '+pin['path'])
        paths.extend(config['dataset_capture']['worker_inputs'].values())
        paths.append(config['dataset_capture']['host_python'])
    else:
        paths.append(config['flight_capture']['python'])
        setup=load_setup(config)
        if not setup['locked_scene'].get('verified'):raise ValueError('Fixed Group 2 scene pins are not verified')
    if 'raster' in settings['renderers']:paths.append(config['dataset_capture']['raster_python'])
    for name in paths:
        path=Path(name)
        if not path.is_file() or not os.access(path,os.R_OK):raise ValueError('Missing/read-protected dependency: '+name)
        if name.endswith('/python') and not os.access(path,os.X_OK):raise ValueError('Runtime not executable: '+name)
    return paths

def plan(args):
    config=load_config(args.config);settings=json.loads(args.settings.read_text())
    distance=getattr(args,'camera_distance',None)
    if distance is not None:settings['camera_distance_m']=validate_distance(dict(zip(('min','max'),distance)))
    if settings.get('camera_distance_m') is not None and settings.get('viewpoint_source')!='randomized':raise ValueError('Camera distance applies to randomized views only')
    if getattr(args,'camera_framing',None) is not None:settings['camera_framing']=validate_framing(args.camera_framing)
    if validate_framing(settings.get('camera_framing'))!='template' and settings.get('viewpoint_source')!='randomized':raise ValueError('Camera framing applies to randomized views only')
    seeds=args.seeds if args.seeds is not None else [settings['seed']]
    if not seeds or len(set(seeds))!=len(seeds) or any(type(seed)!=int or not 0<=seed<=4294967295 for seed in seeds):
        raise ValueError('Supply unique uint32 seeds')
    readiness(config,settings)
    root=args.directory.resolve()
    if root.exists():raise ValueError('Use a new plan directory; existing plans are never overwritten')
    root.mkdir(parents=True)
    entries=[];random_seeds=set()
    env=dict(os.environ,G2_REPO=str(ROOT.parent),PYTHONDONTWRITEBYTECODE='1')
    for index,seed in enumerate(seeds):
        selected=copy.deepcopy(settings);selected['seed']=seed
        folder=root/f'seed-{seed}';folder.mkdir()
        if selected['viewpoint_source']=='randomized':
            from .slurm_export import export_bundle,read_package,chunks
            content=export_bundle(request(selected),config['dataset_capture'],selected)
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                for name in archive.namelist():
                    if Path(name).name!=name:raise ValueError('Unexpected nested export entry')
                    (folder/name).write_bytes(archive.read(name))
            package=read_package(folder)
            entry={'seed':seed,'kind':'randomized','folder':folder.name,'target':selected['image_count'],
                   'chunks':chunks(package['request'],package['runtime']),
                   'output_parent':str(Path('/data/scratch')/getpass.getuser()/'benchmark/scene_check'/package['request']['experiment'])}
            chunk_seeds={chunk['seed'] for chunk in entry['chunks']}
            if random_seeds & chunk_seeds:raise ValueError('Randomized chunk seeds overlap across requested seeds; space the campaign seeds farther apart')
            random_seeds.update(chunk_seeds)
            command=['bash',str(folder/'submit.sh'),'--plan']
        else:
            from .flight_capture import files
            for name,text in files(selected,config).items():(folder/name).write_text(text)
            data=json.loads((folder/'flight.json').read_text())
            entry={'seed':seed,'kind':'flight','folder':folder.name,'target':data['requested_captures'],
                   'output':str(Path('/data/scratch')/getpass.getuser()/'benchmark/scene_check'/data['experiment']/data['output_name']),
                   'argv':data['argv'],'time_limit_minutes':data['time_limit_minutes']}
            command=[data['python'],str(folder/'submit.py'),'--plan']
        with (folder/'dry-run.log').open('w') as log:
            result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise ValueError('Dry run failed; inspect '+str(folder/'dry-run.log'))
        names=['settings.json','submit.py','flight.json'] if entry['kind']=='flight' else ['settings.json','submit.sh','campaign.json']
        entry['pins']={name:digest(folder/name) for name in names}
        entries.append(entry)
    manifest={'schema':'g2_agent_campaign_v1','owner':getpass.getuser(),'uid':os.getuid(),
              'repo':str(ROOT.parent),'settings_sha256':digest(args.settings),'entries':entries,
              'sequential':True,'retry':'never automatic','submitted':False,
              'code_pins':{str(p.relative_to(ROOT.parent)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))}}
    write(root/'plan.json',manifest)
    return {'plan':str(root/'plan.json'),'owner':manifest['owner'],'entries':entries,'submitted':False}

def read_plan(root):
    data=json.loads((root/'plan.json').read_text())
    if data.get('schema')!='g2_agent_campaign_v1' or data.get('owner')!=getpass.getuser() or data.get('uid')!=os.getuid():
        raise ValueError('Plan must be created under the account running it')
    if Path(data['repo']).resolve()!=ROOT.parent.resolve():raise ValueError('Use the checkout that created this plan')
    for name,sha in data['code_pins'].items():
        path=(ROOT.parent/name).resolve()
        if not path.is_relative_to(ROOT.parent) or digest(path)!=sha:raise ValueError('Source changed; create a fresh plan')
    for entry in data['entries']:
        folder=(root/entry['folder']).resolve()
        if not folder.is_relative_to(root):raise ValueError('Invalid plan folder')
        for name,sha in entry['pins'].items():
            path=(folder/name).resolve()
            if not path.is_relative_to(folder) or digest(path)!=sha:raise ValueError('Planned settings or launcher changed')
    return data

def inspect(root,entry):
    folder=root/entry['folder']
    if entry['kind']=='flight':
        from .flight_validation import population
        prepared=json.loads((folder/'flight.json').read_text())
        output=Path(entry['output']);check=population(output,prepared)
        exit_path=folder/'exit.json'
        if not exit_path.exists():state='not_submitted' if not (folder/'submitted.json').exists() else 'running_or_unknown'
        elif json.loads(exit_path.read_text()).get('returncode')!=0:state='failed'
        else:state='completed' if check['complete'] else 'incomplete'
        return dict(seed=entry['seed'],state=state,output=str(output),run_ids=sorted(p.name for p in (output/'group2/optionB/auto_capture').glob('*') if p.is_dir()),**check)
    from .slurm_export import inspect_attempt
    path=folder/'submission.json'
    if not path.exists():return {'seed':entry['seed'],'state':'not_submitted','valid':0,'target':entry['target']}
    ledger=json.loads(path.read_text());rows=[]
    for row in ledger['chunks']:
        checked=inspect_attempt(row['attempts'][-1],row['request']) if row['attempts'] else {'state':'not_submitted'}
        if checked['state']=='completed' and 'raster' in row['request']['renderers']:
            from generation.factory.raster_integrity import validate_packet
            for index in range(row['request']['budget']):
                packet=Path(row['attempts'][-1]['directory'])/'packets'/f'raster_packet_{index:04d}'
                published={key:Path(checked['dataset'])/f'rgb_{arm}_{index:04d}.png' for key,arm in (('realtime','rt'),('pathtraced','pt'))}
                validate_packet(packet,row['request']['resolution'],index,published)
        rows.append(checked)
    state='completed' if rows and all(r['state']=='completed' for r in rows) else 'running' if any(r['state'] in ('queued','running') for r in rows) else 'incomplete'
    return {'seed':entry['seed'],'state':state,'valid':sum(r.get('frames',0) for r in rows if r['state']=='completed'),'target':entry['target'],'chunks':rows,'output':ledger['root']}

def report(root,manifest):
    rows=[]
    for entry in manifest['entries']:
        try:rows.append(reconciliation(root/entry['folder'],inspect(root,entry)))
        except (OSError,ValueError,KeyError,TypeError) as error:rows.append({'seed':entry['seed'],'state':'invalid','error':str(error)})
    data={'owner':manifest['owner'],'runs':rows,'complete':bool(rows) and all(r['state']=='completed' for r in rows),
          'scope':'File/receipt integrity only. Visual alignment, lighting appearance and renderer equivalence require separate review.'}
    temporary=root/'verification.tmp';temporary.write_text(json.dumps(data,indent=2));temporary.replace(root/'verification.json')
    return data

def run(args,root,manifest):
    options=limits(args);client_started=time.monotonic()
    # This lock/marker also prevents a second coordinator from duplicating an interrupted campaign.
    with (root/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(root/'started.json',{'owner':getpass.getuser(),'pid':os.getpid(),'started':time.time(),'plan_sha256':digest(root/'plan.json')})
        env=dict(os.environ,G2_REPO=str(ROOT.parent),PYTHONDONTWRITEBYTECODE='1')
        for entry in manifest['entries']:
            folder=root/entry['folder']
            command=[json.loads((folder/'flight.json').read_text())['python'],str(folder/'submit.py'),'--submit','--managed'] if entry['kind']=='flight' else ['bash',str(folder/'submit.sh'),'--submit']
            print(json.dumps({'seed':entry['seed'],'action':'submit','log':str(folder/'run.log')}),flush=True)
            current=monitor(command,env,folder,entry,lambda:inspect(root,entry),options,client_started)
            print(json.dumps(current),flush=True)
        return report(root,manifest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('setup','runtime','choices','plan','run','status','verify'))
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--config',type=Path);p.add_argument('--settings',type=Path)
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--raster-python',type=Path);p.add_argument('--reference-root',type=Path)
    p.add_argument('--source',choices=('new_flight','randomized'),default='new_flight')
    p.add_argument('--name',default='group2-pilot')
    p.add_argument('--resolution',type=int,nargs=2,default=[1920,1080])
    p.add_argument('--camera-framing',choices=('template','partial_target'),help='Randomized views only: template framing or explicit partial-target views with clipping and minimum occupancy retained')
    p.add_argument('--camera-distance',type=float,nargs=2,metavar=('MIN_M','MAX_M'),help='Randomized views only: radius in metres from target bounds centre; omit to preserve template distance')
    p.add_argument('--renderers',nargs='+',choices=('rt','pt','raster'),default=['rt','pt','raster'])
    p.add_argument('--stall-timeout','--wait-timeout',dest='wait_timeout',type=float,
                   default=float(os.environ.get('G2_CAPTURE_STALL_S','86400')),
                   help='Seconds without meaningful progress; --wait-timeout is a compatibility alias. Never terminates work.')
    p.add_argument('--client-deadline',type=float,default=float(os.environ.get('G2_CAPTURE_CLIENT_DEADLINE_S','0')),
                   help='Optional overall observation deadline in seconds; zero disables it. Leaves launchers/jobs running.')
    p.add_argument('--deadline-reason',default=os.environ.get('G2_CAPTURE_DEADLINE_REASON',''),
                   help='Required external constraint when --client-deadline is enabled.')
    args=p.parse_args()
    if (args.camera_distance is not None or args.camera_framing is not None) and args.command not in ('setup','plan'):p.error('--camera-distance and --camera-framing are supported only by setup and plan; existing plans are immutable')
    try:
        if args.command=='setup':result=setup(args)
        elif args.command=='runtime':result=runtime(args)
        elif args.command=='choices':
            c=load_config(args.config);s=load_setup(c)
            result={k:s.get(k) for k in ('playbooks','regions','flights','capture_intervals','locked_scene','errors')}
        elif args.command=='plan':
            if not args.settings:p.error('plan requires --settings')
            result=plan(args)
        else:
            root=args.directory.resolve();manifest=read_plan(root)
            if args.command=='run':result=run(args,root,manifest)
            else:result=report(root,manifest)
        print(json.dumps(result,indent=2))
        return int(args.command=='verify' and not result['complete'])
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as error:
        p.exit(1,str(error)+'\n')

if __name__=='__main__':raise SystemExit(main())
