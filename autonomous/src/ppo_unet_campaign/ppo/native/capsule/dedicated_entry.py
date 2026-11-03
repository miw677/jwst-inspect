"""Dedicated-capacity safety wrapper; physical90% cap and >=2048MiB free."""
from pathlib import Path
import json,os,sys,time,hashlib,subprocess,threading,runpy,uuid,_thread
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def normalized(value):return str(uuid.UUID(str(value).removeprefix('GPU-')))
def main():
 root=Path(os.environ['MATCHED_OPERATIONS']);go=json.loads((root/'ROOT-GO.json').read_text());assert go['matched_run_authorized'] is True and go['role'] in ['original_quality_feedback_control','frozen_adapted_semantic_feedback'];assert not os.environ.get('SLURM_JOB_ID')
 from require_gates import require_gates
 require_gates(go)
 contract=Path(go['case_contract']['path']);assert sha(contract)==go['case_contract']['sha256']=='9ccc153e951dbb926c879a65d8457d7e2cf5d4bd7049b6804d7dfc5dd5db69cd'
 for path,h in go['source_asset_hashes'].items():assert sha(path)==h,path
 assert sys.argv[1:]==go['runner_argv'],'Actual runner argv must equal root-frozen role argv'
 assert go['semantic_device'] in ['cpu','cuda']
 actual_args=sys.argv[2:];assert actual_args[actual_args.index('--semantic-device')+1]==go['semantic_device']
 expected_model='disabled' if go['role']=='original_quality_feedback_control' else 'adapted'
 assert actual_args[actual_args.index('--semantic-model')+1]==expected_model
 for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:assert os.environ.get(key)=='1'
 import torch,numpy as np
 assert torch.__version__=='2.11.0+cu128' and np.__version__=='2.3.1' and torch.cuda.device_count()==1;torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.9);properties=torch.cuda.get_device_properties(0)
 assert normalized(properties.uuid)==normalized(go['gpu_uuid']), 'Wrong dedicated GPU UUID'
 receipt=dict(schema='matched-dedicated-capacity-platform-v1',platform='dedicated_Vast',run_id=go['run_id'],role=go['role'],case_id=json.loads(contract.read_text())['case_id'],case_contract_sha256=sha(contract),semantic_device=go['semantic_device'],pid=os.getpid(),torch=torch.__version__,numpy=np.__version__,torch_intraop_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),cpu_capability=torch.backends.cpu.get_cpu_capability(),device_uuid=str(properties.uuid),gpu_name=properties.name,torch_device_total_mib=properties.total_memory/1024**2,frozen_script=sys.argv[1],memory_contract='Physicaldevice used<=90%total AND free>=2048MiB; no unrelatedcomputecontexts; Torchallocatorfraction.9',no_inherited_shared_workstation_budget=True)
 (root/'platform.json').open('x').write(json.dumps(receipt,indent=2));stop=threading.Event();violations=[]
 def sample():
  with (root/'platform.gpu.jsonl').open('x') as f:
   while not stop.is_set():
    try:
     from dedicated_resources import snapshot,validate_rows
     record=snapshot(os.getpid(),properties.uuid)
     # Individual sample may precede CUDA context; require own PID across retained flight.
     assert all(p['pid']==os.getpid() for p in record['processes'])
     assert record['physical_used_mib']<=.9*record['physical_total_mib'] and record['physical_free_mib']>=2048
     ok=True;f.write(json.dumps(record)+'\n');f.flush()
     if not ok:violations.append(record);_thread.interrupt_main();return
    except BaseException as e:
     failure=dict(unix_s=time.time(),query_exit_code=-1,error=repr(e));f.write(json.dumps(failure)+'\n');f.flush();violations.append(failure);_thread.interrupt_main();return
    stop.wait(1)
 thread=threading.Thread(target=sample,daemon=True);thread.start();sys.argv=sys.argv[1:];sys.path.insert(0,str(Path(sys.argv[0]).resolve().parent))
 try:runpy.run_path(sys.argv[0],run_name='__main__')
 finally:
  stop.set();thread.join(timeout=3);(root/'resource-guard-result.json').open('x').write(json.dumps(dict(violations=violations,passed=not violations,wrapper_sha256=sha(__file__)),indent=2))
 if violations:raise RuntimeError('Dedicated capacity guard failed; outcome retained; no retry')
if __name__=='__main__':main()
