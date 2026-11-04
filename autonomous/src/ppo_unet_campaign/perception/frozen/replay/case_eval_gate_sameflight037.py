"""Qualified closed63 flight, two already frozen models, all captured views."""
from pathlib import Path
import json,hashlib
sha=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def verify(args,kind):
 assert sha(args.evaluation_gate)==args.evaluation_gate_sha256;g=json.loads(args.evaluation_gate.read_bytes());root=args.evaluation_gate.parent
 for name,key in [('POSES.json','poses_sha256'),('ONBOARD-INPUTS.json','onboard_sha256'),('QUALIFIED-HANDOFF.json','qualification_sha256')]:assert sha(root/name)==g[key]
 q=json.loads((root/'QUALIFIED-HANDOFF.json').read_bytes());assert q['qualified_full_flight'] and q['secured_raw_archive'] and q['GPU_free_handoff'] and q['captures']==63
 assert q['source_captures_sha256']==json.loads((root/'POSES.json').read_bytes())['source_captures_sha256']
 if kind=='render':
  assert sha(root/'render_sameflight63_037.py')==g['renderer_sha256'] and sha(args.poses)==g['poses_sha256'];assert args.frames==63 and args.repeat_pairs==0
  assert sha(args.scene)==g['scene_sha256'] and sha(args.spec)==g['spec_sha256'];assert (args.pt_spp,args.acquisition_steps,args.rt_subframes,args.aa_mode,args.pt_max_bounces,args.graph_warmup_steps)==(128,4,4,4,8,8);assert (args.fast_renderer,args.reference_renderer)==('RealTimePathTracing','PathTracing')
 elif kind=='score':
  assert sha(root/'evaluate_sameflight63_037.py')==g['scorer_sha256'];d=json.loads(args.pairs.read_bytes());assert d['completed'] and d['dataset_role']=='descriptive_same_flight' and d['pose_manifest_sha256']==g['poses_sha256'];assert [(f['capture_index'],f['repetition']) for f in d['frames']]==[(i,0) for i in range(63)]
  refs=json.loads((args.pairs.parent/'FROZEN-REFERENCE-GT.json').read_bytes());assert sha(args.pairs.parent/'FROZEN-REFERENCE-GT.json')==d['frozen_GT_manifest_sha256'] and refs['reference_policy']=='One registered semantic reference frozen before either model score; no label update or favorable-view removal'
  for f,r in zip(d['frames'],refs['frames']):assert f['capture_index']==r['capture_index'] and f['shared_GT']==r['shared_GT']
  m=next(m for m in g['models'] if m['id']==args.model_id);assert str(args.checkpoint)==m['checkpoint'] and sha(args.checkpoint)==args.checkpoint_sha256==m['sha256'];assert sorted(args.model_env)==['GN_GROUPS=8','UNET_NORM=batch']
  assert sha(args.trainer)==g['trainer_sha256'] and sha(args.metrics)==g['metrics_sha256'] and sha(args.contract)==g['semantic_contract_sha256'];assert (args.img_w,args.img_h,args.device)==(1920,1080,'cuda')
 else:raise ValueError(kind)
 return g
