"""Scheduled launcher for native RT/PT and Raster capture, optionally within one held freeze."""
import argparse,ast,hashlib,json,os,subprocess,sys,time,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'digital_twin/src'))
from dtlib import container
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=3);p.add_argument('--held',action='store_true');p.add_argument('--host-python',type=Path,default=Path(sys.executable),help='Host Python with dtlib, USD, NumPy and Pillow (defaults to this interpreter)');p.add_argument('--raster-python',type=Path,required=True,help='Absolute Python executable for the published nvdiffrast environment');args=p.parse_args()
if not args.raster_python.is_absolute() or not args.raster_python.is_file() or not os.access(args.raster_python,os.X_OK):
 p.error('--raster-python must name an absolute executable Python path')
if not args.host_python.is_absolute() or not args.host_python.is_file() or not os.access(args.host_python,os.X_OK):
 p.error('--host-python must name an absolute executable Python path')
args.run.mkdir(parents=True,exist_ok=True)
# Reproduce only the reviewed viewport helper functions in a private consumer copy.
cache=ROOT/'benchmark/.native-runtime/triplet-consumer';cache.mkdir(parents=True,exist_ok=True)
parts=['import asyncio\nimport time\nfrom pathlib import Path\nCAPTURE_MAX_UPDATES=2000\nPNG_WRITE_TIMEOUT_S=30.0\n'];sources={}
for relative,names in [('interface/group2/group2_capture.py',('build_viewport_factory_class','_write_viewport_png_steps')),('interface/isaac/isaac_camera_display.py',('wait_for_viewport_frames_steps','drive_updates'))]:
 source=ROOT/'autonomous/src/jwst_code'/relative;text=source.read_text();sources[relative]=hashlib.sha256(source.read_bytes()).hexdigest()
 for node in ast.parse(text).body:
  if isinstance(node,ast.FunctionDef) and node.name in names:parts.append(ast.get_source_segment(text,node)+'\n')
prepared='\n'.join(parts)
if (cache/'capture_helpers.py').exists():assert (cache/'capture_helpers.py').read_text()==prepared
else:(cache/'capture_helpers.py').write_text(prepared)
(cache/'sources.json').write_text(json.dumps(sources,indent=2))

visible=os.environ['CUDA_VISIBLE_DEVICES']
uuid=subprocess.check_output(['nvidia-smi','-i',visible,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert uuid.startswith('GPU-') and ',' not in visible
os.environ['CUDA_VISIBLE_DEVICES']=uuid
print(subprocess.check_output(['jwst-gpu-budget'],text=True),flush=True)
telemetry=(args.run/f'telemetry-{os.environ["SLURM_JOB_ID"]}.csv').open('w')
monitor=subprocess.Popen(['nvidia-smi','-i',uuid,'--query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw','--format=csv','-l','1'],stdout=telemetry)
base=[str(ROOT/'benchmark/tests/run_factory_triplets.py')]
common=['--run',str(args.run),'--start',str(args.start),'--stop',str(args.stop),'--scene',str(args.run/'source-prepared/source_composition.usda'),'--arm',str(Path('/data/shared/assets/digital_twin/rasterized_arm/current').resolve()),'--raster-python',str(args.raster_python)]
if (args.run/'request.json').exists(): common.extend(['--probe-settings',str(args.run/'request.json')])
done=threading.Event();worker_errors=[]
def held_worker():
 sys.path.insert(0,str(ROOT/'benchmark/src/generation'))
 from factory.frozen_raster import render_packet,install
 for index in range(args.start,args.stop):
  packet=args.run/'packets'/f'raster_packet_{index:04d}'
  while not (packet/'held_capture.json').exists():
   if done.wait(float(os.environ.get('TRIPLET_WORKER_POLL_S','0.05'))):return
  try:render_packet(packet,arm=Path('/data/shared/assets/digital_twin/rasterized_arm/current').resolve(),python=args.raster_python,in_freeze=True)
  except BaseException as error:
   worker_errors.append(repr(error));install(packet/'held_worker_error.json',dict(error=repr(error)));return
worker=None
try:
 started=time.monotonic()
 if args.held:
  common.append('--held')
  worker=threading.Thread(target=held_worker,daemon=True);worker.start()
 container.run_step(['/isaac-sim/python.sh',*base,'native',*common],log_path=args.run/f'native-{os.environ["SLURM_JOB_ID"]}-{args.start}-{args.stop}.log',image=Path('/data/shared/containers/isaac-sim-6.1.0.sqsh'),workdir=ROOT,timeout_s=float(os.environ.get('TRIPLET_STALL_S','900')),cache_name='factory-triplets',env={'PYTHONPATH':str(ROOT/'benchmark/src/generation')})
 if args.held:
  if worker_errors:raise RuntimeError(str(worker_errors))
 else:
  subprocess.run([str(args.host_python),*base,'raster',*common],check=True)
 subprocess.run([str(args.host_python),str(ROOT/'benchmark/tests/inspect_factory_triplets.py'),'--run',str(args.run)],check=True)
 (args.run/f'completed-{args.start}-{args.stop}.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],start=args.start,stop=args.stop,elapsed_s=time.monotonic()-started,device_uuid=uuid)))
finally:
 done.set()
 if worker is not None:worker.join(timeout=float(os.environ.get('TRIPLET_WORKER_JOIN_S','30')))
 monitor.terminate();monitor.wait();telemetry.close()
