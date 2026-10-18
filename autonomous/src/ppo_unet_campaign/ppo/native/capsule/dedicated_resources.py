"""XML graphics/compute telemetry and independent retained-evidence checks."""
import subprocess,time,uuid,xml.etree.ElementTree as ET
def norm(value):return str(uuid.UUID(str(value).removeprefix('GPU-')))
def snapshot(pid,device_uuid):
 q=subprocess.run(['nvidia-smi','-q','-x'],capture_output=True,text=True,timeout=5)
 if q.returncode:raise RuntimeError(dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr))
 root=ET.fromstring(q.stdout);devices=root.findall('gpu');assert len(devices)==1
 d=devices[0];assert norm(d.findtext('uuid'))==norm(device_uuid)
 value=lambda key:float(d.findtext('fb_memory_usage/'+key).split()[0])
 processes=[]
 for p in d.findall('processes/process_info'):
  processes.append(dict(pid=int(p.findtext('pid')),used_mib=float(p.findtext('used_memory').split()[0]),context_type=p.findtext('type'),process_name=p.findtext('process_name')))
 return dict(unix_s=time.time(),query_exit_code=0,xml=q.stdout,device_uuid=d.findtext('uuid'),physical_total_mib=value('total'),physical_used_mib=value('used'),physical_free_mib=value('free'),processes=processes)
def validate_rows(rows,pid,device_uuid):
 assert rows,'No retained XML samples'
 own=[];peak=0
 for r in rows:
  assert r['query_exit_code']==0 and not r.get('error')
  d=ET.fromstring(r['xml']).findall('gpu');assert len(d)==1;d=d[0]
  assert norm(d.findtext('uuid'))==norm(device_uuid)==norm(r['device_uuid'])
  for key in ['total','used','free']:
   assert float(d.findtext('fb_memory_usage/'+key).split()[0])==r['physical_'+key+'_mib']
  actual=[dict(pid=int(p.findtext('pid')),used_mib=float(p.findtext('used_memory').split()[0]),context_type=p.findtext('type'),process_name=p.findtext('process_name')) for p in d.findall('processes/process_info')]
  assert actual==r['processes'] and all(p['pid']==pid for p in actual),'Unrelated graphics/compute context'
  total,used,free=[r['physical_'+k+'_mib'] for k in ['total','used','free']]
  assert total>0 and used>=0 and used<=.9*total and free>=2048
  own.extend(p['used_mib'] for p in actual);peak=max(peak,used)
 assert own,'No actual same-PID graphics/compute sample'
 return dict(resource_checks_passed=True,observed_peak_physical_mib=peak,observed_peak_same_pid_mib=max(own),samples=len(rows),unsampled_transient_bound_proven=False,scope='Observed XML graphics+compute samples only; no assertion about unsampled transients')
if __name__=='__main__':
 import argparse,json,hashlib
 from pathlib import Path
 ap=argparse.ArgumentParser()
 for n in ['platform','gpu-jsonl','closeout','root-go','output']:ap.add_argument('--'+n,type=Path,required=True)
 ap.add_argument('--root-go-sha256',required=True);a=ap.parse_args();assert not a.output.exists()
 try:
  assert hashlib.sha256(a.root_go.read_bytes()).hexdigest()==a.root_go_sha256
  go=json.loads(a.root_go.read_text());p=json.loads(a.platform.read_text());c=json.loads(a.closeout.read_text())
  assert go['matched_run_authorized'] and p['run_id']==go['run_id']==c['run_id'] and p['role']==go['role']
  assert p['case_contract_sha256']=='9ccc153e951dbb926c879a65d8457d7e2cf5d4bd7049b6804d7dfc5dd5db69cd'
  assert c['allocation_released'] and c['agent_log_closed'] and c['process_terminal'] and c['gpu_process_absent']
  result=validate_rows([json.loads(x) for x in a.gpu_jsonl.read_text().splitlines()],p['pid'],p['device_uuid'])
 except Exception as e:
  a.output.open('x').write(json.dumps(dict(resource_checks_passed=False,error=repr(e)),indent=2));raise
 a.output.open('x').write(json.dumps(result,indent=2))
