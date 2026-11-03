"""Root-normalized gate contract; no model calls or network operations."""
from pathlib import Path
import hashlib,json,time,uuid
MANIFEST='626e3f3920924b360b56d0a353a79e40abdc5fe6276767bcd09a669cdc9ccce9'
WEIGHTS='5eb346a8df1013a319d7eacef62c4b02be38e2f34e4b2688d80098dd29753dee'
CONTRACT='7acbef545c6f14b234e6968bda45bc0b1a5a5d5f40789ca23ab5df423520f1ee'
LEASE='27ac876b841481f134099d578c7f1bda10a9d02e4eebf551af62a5b11e8a77ef'
def require_gates(go):
 def bound(ref):
  p=Path(ref['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==ref['sha256'];return json.loads(p.read_text())
 receipt=bound(go['fresh_evaluation_release'])
 assert receipt['schema']=='root-reviewed-eval016-native-followthrough-release-v1'
 assert receipt['root_reviewed'] is True and receipt['fresh_capture_count']==12
 assert receipt['candidate_manifest_sha256']==MANIFEST and receipt['candidate_weights_sha256']==WEIGHTS
 assert receipt['contract_sha256']==CONTRACT and receipt['candidate_frozen_before_evaluation'] is True
 assert receipt['cuda_bundle_qualified'] is True and receipt['all_12_included'] is True
 assert receipt['evaluation_gate_sha256']=='af31beb1f49b559ed7e099b6d8312bc4f64c9d5f16a8a33e4874900860df2ad3'
 for mode in ['rt','pt']:
  r=receipt['modes'][mode]
  assert r['candidate_core_IoU']>=r['baseline_core_IoU']+.02
  assert r['candidate_bus_IoU']>=r['baseline_bus_IoU']
  for component in ['mirror','sunshield','bus']:assert r['GT_support_pixels'][component]>0
 assert receipt['all_source_refs_verified'] is True and receipt['source_refs']
 for ref in receipt['source_refs']:bound(ref) if ref.get('json_required',False) else _hash(ref)
 handoff=bound(go['node_handoff']);assert handoff['schema']=='node-native-followthrough-handoff-v1'
 assert handoff['gpu_free'] is True and handoff['all_previous_jobs_terminal'] is True
 assert handoff['instance_id']==56510916 and handoff['lease_sha256']==LEASE
 norm=lambda x:str(uuid.UUID(str(x).removeprefix('GPU-')))
 assert norm(handoff['gpu_uuid'])==norm(go['gpu_uuid'])
 lease=bound(go['lease']);assert go['lease']['sha256']==LEASE and lease['maximum_exposure_usd']==13
 assert lease['phase']=='active_extension020_single_native_adaptation' and lease['stop_at_utc']=='2026-10-18T15:15:00+00:00'
 assert lease['stop_at_unix']-time.time()>=3960,'Require full3600s runner/3900s outer plus60s lease buffer'
 deployed=bound(go['deployed_adapter_construction'])
 assert deployed['schema']=='deployed-frozen-adapter-CPU-construction-v1' and deployed['passed'] is True
 assert deployed['device']=='cpu' and deployed['inference_calls']==1
 assert deployed['manifest_sha256']==MANIFEST and deployed['weights_sha256']==WEIGHTS
 assert deployed['capsule']==go['runner_argv'][0].split('/code/campaign/native/')[0]
 assert deployed['cpu_seam_capture_to_foreground_and_replay_passed'] is True
 return receipt
def _hash(ref):
 assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
