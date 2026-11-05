"""Prepare and run a fresh canonical Factory dataset in a GPU allocation."""
import argparse,hashlib,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'benchmark/src'),str(ROOT/'digital_twin/src'),str(ROOT/'benchmark/src/generation')]

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare(root,request):
 import yaml
 from pxr import Usd,UsdGeom,UsdLux,Gf,UsdPhysics
 inputs=request['worker_inputs'];base=Path(inputs['template'])
 cfg=yaml.safe_load(base.read_text())
 cfg['project']['root']=str(root/'source/benchmark/src/generation');cfg['experiment_name']=request['experiment']
 cfg['output']={'mode':'dev','root':str(root/'outputs'),'directory':'output'}
 cfg['dataset']['frames']=request['budget'];cfg['randomization']['seed']=request['seed']
 from dashboard.camera_distance import apply_camera_policy
 apply_camera_policy(cfg,request.get('camera_distance_m'),request.get('camera_framing'))
 cfg['camera']['resolution']=dict(zip(('width','height'),request['resolution']))
 cfg['randomization']['lights']['enabled']=False;cfg['randomization']['materials']['enabled']=False
 cfg['runtime']['container_image']=inputs['image']
 camera=root/'camera.usda';stage=Usd.Stage.CreateNew(str(camera));stage.GetRootLayer().subLayerPaths=[cfg['dataset_contract']['source_scene']]
 stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
 UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z')
 UsdGeom.Xform.Define(stage,'/World/CameraRig');cam=UsdGeom.Camera.Define(stage,cfg['camera']['path']);cam.ClearXformOpOrder()
 horizontal=float(cam.GetHorizontalApertureAttr().Get());cam.GetVerticalApertureAttr().Set(horizontal*request['resolution'][1]/request['resolution'][0])
 source=Usd.Stage.Open(inputs['fill_scene'])
 if request['lighting']=='fixed_fill_candidate':
  for prim in source.Traverse():
   name=prim.GetName()
   if not name.startswith('InspectionFill'):continue
   light=UsdLux.DistantLight.Define(stage,'/World/Environment/'+name)
   for attr in prim.GetAttributes():
    if attr.GetName().startswith('inputs:') and attr.Get() is not None:light.GetPrim().CreateAttribute(attr.GetName(),attr.GetTypeName()).Set(attr.Get())
   direction={'InspectionFill'+''.join(part.title() for part in key.split('_')):key for key in request['fills']}[name]
   light.GetIntensityAttr().Set(float(light.GetIntensityAttr().Get())*request['fills'][direction])
   UsdGeom.Xformable(light).MakeMatrixXform().Set(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
 for key,filekey in [('semantic_contract','semantic_contract'),('material_library','material_library')]:cfg['dataset_contract'][key]=inputs[filekey]
 cfg['scene']['usd']=str(camera)
 cfg['dashboard_capture']={'run':str(root)}
 if 'raster' in request['renderers']:cfg['renderer']['raster']={'enabled':True,'capture_mode':'held','packet_root':str(root/'packets')}
 physics_overrides={'scope':'Static authored-pose image capture; not a physics flight','collisions_disabled':0,'rigid_bodies_disabled':0}
 for prim in stage.Traverse():
  if prim.HasAPI(UsdPhysics.CollisionAPI):
   UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False);physics_overrides['collisions_disabled']+=1
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):
   UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False);physics_overrides['rigid_bodies_disabled']+=1
 (root/'static_physics_scope.json').write_text(json.dumps(physics_overrides,indent=2))
 stage.GetRootLayer().Save();cfg['renderer']['capture']='annotator'
 config=root/'capture.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False))
 (root/'resolved_config.json').write_text(json.dumps(cfg,indent=2))
 return config

def run(args):
 began=time.monotonic()
 root=args.run;request=json.loads((root/'request.json').read_text())
 for path,value in json.loads((root/'source_pins.json').read_text()).items():
  if sha(path)!=value:raise ValueError('Executing source changed: '+path)
 for pin in request['source_pins']:
  if sha(pin['path'])!=pin['sha256']:raise ValueError('Input pin changed: '+pin['path'])
 sys.path.insert(0,str(root/'source/benchmark/src/generation'))
 config=prepare(root,request)
 visible=os.environ['CUDA_VISIBLE_DEVICES'];device=subprocess.check_output(['nvidia-smi','-i',visible,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip();os.environ['CUDA_VISIBLE_DEVICES']=device
 telemetry=(root/'telemetry.csv').open('w');monitor=subprocess.Popen(['nvidia-smi','-i',device,'--query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw','--format=csv','-l','1'],stdout=telemetry)
 done=threading.Event();errors=[]
 def raster_worker():
  from factory.frozen_raster import render_packet
  for frame in range(request['budget']):
   packet=root/'packets'/f'raster_packet_{frame:04d}'
   while not (packet/'held_capture.json').is_file():
    if done.wait(.1):return
   try:render_packet(packet,arm=Path('/data/shared/assets/digital_twin/rasterized_arm/current').resolve(),python=args.raster_python,in_freeze=True)
   except BaseException as error:
    errors.append(str(error));(packet/'held_worker_error.json').write_text(json.dumps({'error':str(error)}));return
 thread=None
 if 'raster' in request['renderers']:thread=threading.Thread(target=raster_worker,daemon=True);thread.start()
 try:
  from dtlib import container
  print('Capture phase: launching canonical Factory with '+str(request['budget'])+' randomized views',flush=True)
  container.run_step(['/isaac-sim/python.sh','-u',str(root/'source/benchmark/src/generation/generate_dataset.py'),str(config)],image=Path(request['worker_inputs']['image']),workdir=ROOT,log_path=root/'native.log',timeout_s=1800,cache_name='factory-dashboard-capture',env={'PYTHONPATH':str(root/'source/benchmark/src')})
  if errors:raise RuntimeError(str(errors))
  datasets=list((root/'outputs').glob('experiments/*/runs/*/dataset'))
  if len(datasets)!=1:raise ValueError('Expected exactly one fresh Factory dataset')
  dataset=datasets[0]
  from factory.checkpoints import complete_frame
  missing=[i for i in range(request['budget']) if not complete_frame(dataset,i)]
  if missing:raise ValueError('Incomplete native frame checkpoints: '+str(missing))
  if 'raster' in request['renderers']:
   for i in range(request['budget']):
    if not (root/'packets'/f'raster_packet_{i:04d}'/'triplet_complete.json').is_file():raise ValueError('Missing held Raster completion')
  result={'elapsed_s':time.monotonic()-began,'frame_timings':[json.loads(line) for line in (root/'frame_timings.jsonl').read_text().splitlines()],'dataset':str(dataset),'frames':request['budget'],'renderers':request['renderers'],'request':request,'checkpoint_validation':'passed','scope':'New development capture; split assignment and dataset/model acceptance are separate','config_sha256':sha(config)}
  (root/'result.tmp').write_text(json.dumps(result,indent=2));(root/'result.tmp').replace(root/'result.json')
  print('Capture phase: completed and all frame checkpoints verified',flush=True)
 finally:
  done.set()
  if thread:thread.join(timeout=30)
  monitor.terminate();monitor.wait();telemetry.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--raster-python',type=Path,required=True);run(p.parse_args())
