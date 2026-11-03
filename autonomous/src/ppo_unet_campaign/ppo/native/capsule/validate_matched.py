"""Post-flight saved-evidence validator; never launches a mission or U-net inference."""
from pathlib import Path
import argparse,json,hashlib,sys,math,uuid

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def contained(root,relative):
 p=Path(relative)
 if p.is_absolute() or '..' in p.parts:raise ValueError('Relative contained evidence path required')
 result=(root/p).resolve();result.relative_to(root.resolve());return result


def normalize_gpu_uuid(value):
 text=str(value)
 if text.startswith('GPU-'):text=text[4:]
 return str(uuid.UUID(text))


def command_window(decisions,start,n_views,historical_success):
 indices=[];k=start
 while True:
  assert k<len(decisions),'Zero-time chain has no subsequent physical command'
  d=decisions[k];indices.append(k);begin=d['t_s'];end=d.get('end_t_s')
  if end is None:
   assert k==len(decisions)-1 and not historical_success,'Only final failed/partial action may omit end time'
   return indices
  assert end>=begin,'Negative action duration'
  if end>begin:return indices
  assert 0<=d['proposed_action_index']<n_views,'Only zero-time viewpoint selection is supported'
  assert k+1<len(decisions) and decisions[k+1]['t_s']==end,'Zero-time command continuity differs'
  k+=1

def rotation(q):
    import numpy as np
    q = np.asarray(q, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w], [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w], [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])
def audit_capture_readiness(state, row):
    import numpy as np
    """Independently derive instantaneous camera orientation from native pose."""
    if state.last_view < 0:
        return None
    forward = state.atlas.aims[state.last_view] - np.asarray(row['actual_position_m'])
    forward = forward / np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) <= 0.98 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    camera = np.column_stack([right, np.cross(right, forward), -forward])
    mount = np.asarray(state.atlas.meta['camera_mount']['camera_to_body_rotation'])
    desired_body = camera @ mount.T
    actual_body = rotation(row['actual_quaternion_wxyz'])
    angle = float(np.arccos(np.clip((np.trace(desired_body @ actual_body.T) - 1) / 2, -1, 1)))
    omega = float(np.linalg.norm(row['omega_world_rad_s']))
    return state.sync_capture_readiness(state.last_view, angle, omega)
def compare_readiness(actual, recorded):
    import numpy as np
    if actual is None:
        assert recorded is None
        return
    assert actual['target_view_id'] == recorded['target_view_id']
    assert actual['qualified_instantaneous'] == recorded['qualified_instantaneous']
    for key in ('pointing_error_rad', 'angular_speed_rad_s', 'position_error_m', 'speed_mps', 't_s'):
        np.testing.assert_allclose(actual[key], recorded[key], rtol=0, atol=1e-07)

def validate(args):
 import numpy as np
 from PIL import Image
 capsule=args.capsule.resolve();mission=args.mission.resolve();protocol=read(args.protocol);assert sha(args.protocol)==args.protocol_sha256
 binding_doc=read(args.run_binding);assert sha(args.run_binding)==args.run_binding_sha256
 assert binding_doc['protocol_sha256']==args.protocol_sha256 and binding_doc['role']=='frozen_legacy_semantic_feedback'
 role=protocol['roles'][binding_doc['role']];argv=role['scientific_argv'];assert binding_doc['scientific_argv']==argv
 case=read(args.case_contract);assert sha(args.case_contract)==protocol['case_contract']['sha256']=='ef3b3ce6bcb595984a7a48f06cca3cbb74662c5e4142256d56b379c09cff1a7e'
 value=lambda flag:argv[argv.index(flag)+1]
 assert value('--semantic-model')=='legacy' and value('--semantic-device') in ['cpu','cuda']
 assert value('--seed')==str(case['seed']) and value('--start-view')==str(case['start_view']) and value('--scenario')==case['case_id']
 assert [float(x) for x in argv[argv.index('--initial-home')+1:argv.index('--initial-home')+4]]==case['home_m']
 assert float(value('--wall-limit-s'))==3600 and binding_doc['semantic_device']==value('--semantic-device')
 assert set(binding_doc['validator_fields'])==set(['remote_capsule','initial_home','checkpoint_sha256','legacy_manifest_sha256','legacy_weights_sha256','semantic_binding','external_assets','atlas_path'])
 protocol=dict(protocol,**binding_doc['validator_fields'])
 assert protocol['remote_capsule']==str(capsule) and protocol['initial_home']==case['home_m']
 assert protocol['checkpoint_sha256']==sha(capsule/'code/campaign/runtime/checkpoint.pt')
 assert protocol['legacy_manifest_sha256']==sha(capsule/'work/unet-r2p-24h/release-bundles/fixed-prior-seed3-reference-001/manifest.json')
 assert protocol['legacy_weights_sha256']==sha(capsule/'work/unet-r2p-24h/release-bundles/fixed-prior-seed3-reference-001/unet_weights.pt')
 assert protocol['atlas_path']==str(args.atlas) and value('--atlas')==str(args.atlas)
 actual_arguments=read(mission/'arguments.json')
 for flag in ['seed','start_view','scenario','semantic_model','semantic_device']:
  assert str(actual_arguments[flag])==value('--'+flag.replace('_','-'))
 assert actual_arguments['initial_home']==case['home_m'] and float(actual_arguments['wall_limit_s'])==3600
 for n,r in protocol['files'].items():assert sha(contained(capsule,n))==r['sha256'],n
 assert sha(args.atlas/'atlas.npz')==protocol['external_assets'][protocol['atlas_path']+'/atlas.npz']['sha256']
 assert sha(args.atlas/'config.json')==protocol['external_assets'][protocol['atlas_path']+'/config.json']['sha256']
 close=read(args.closeout);assert close['allocation_released'] and close['agent_log_closed'] and close['run_id']==read(args.platform)['run_id'] and close['process_terminal'] and close['gpu_process_absent']
 platform=read(args.platform);assert platform['torch']=='2.11.0+cu128' and platform['numpy']=='2.3.1'
 assert platform['frozen_script']==protocol['remote_capsule']+'/code/campaign/native/run_native.py'
 assert platform['platform']=='dedicated_Vast' and close['process_exit_code'] is not None
 for record in read(mission/'source-snapshot/manifest.json'):
  path=contained(mission/'source-snapshot',record['path']);assert sha(path)==record['sha256']
  matches=[r for n,r in protocol['files'].items() if Path(n).name==record['name'] and r['sha256']==record['sha256']];assert len(matches)==1,record['path']
 assert platform['role']==binding_doc['role'] and platform['run_id']==binding_doc['run_id'] and platform['semantic_device']==binding_doc['semantic_device'] and platform['case_contract_sha256']==sha(args.case_contract)
 from dedicated_resources import validate_rows
 resource=validate_rows([json.loads(x) for x in args.gpu_jsonl.read_text().splitlines()],platform['pid'],platform['device_uuid'])
 result=read(mission/'mission-result.json');assert result['checkpoint_sha256']==protocol['checkpoint_sha256'] and result['controller']=='ppo'
 assert result['feedback_mode']=='enabled' and result['assessment_version']=='v2'
 binding=read(mission/'semantic-feedback/binding.json');expected=protocol['semantic_binding']
 for k,v in expected.items():assert binding[k]==v,k
 assert binding['semantic_GT_consumed'] is False and binding['model']=='legacy' and binding['device']==binding_doc['semantic_device']
 precision=binding['runtime_precision'];assert precision['cuda_matmul_allow_tf32'] is False and precision['cudnn_allow_tf32'] is False and precision['autocast_enabled'] is False and precision['PPO_device']=='cpu'
 # Import only exact capsule sources after verifying every file; no sensor/Isaac startup.
 sys.path.insert(0,str(capsule/'code/campaign'));sys.path.insert(0,str(capsule/'code/campaign/task'));sys.path.insert(0,str(capsule/'work/ppo-unet-integration-20h/ppo/semantic-adapter'))
 from contracts import CaptureAssessment
 from environment import Atlas
 from image_environment import ImageTaskState
 from semantic_adapter import controller_copy,gate_assessment,commit_controller_feedback
 atlas=Atlas(args.atlas);initial=np.load(capsule/'code/config/initial-coverage.npz',allow_pickle=False)
 historical=ImageTaskState(atlas,home=protocol['initial_home'],initial_coverage=initial['initial_seen'],image_config=read(capsule/'code/campaign/runtime/image-config.json'));semantic=controller_copy(historical)
 import torch,inspect
 from image_policy import load_policy
 torch.set_num_threads(1);assert torch.__version__==platform['torch'] and np.__version__==platform['numpy']
 assert torch.backends.cpu.get_cpu_capability()==platform['cpu_capability'] and torch.get_num_interop_threads()==platform['torch_interop_threads']
 assert Path(inspect.getsourcefile(load_policy)).resolve()==capsule/'code/campaign/task/image_policy.py'
 policy=load_policy(capsule/'code/campaign/runtime/checkpoint.pt',device='cpu');policy.eval()
 assert Path(inspect.getsourcefile(type(policy))).resolve()==capsule/'code/campaign/task/image_policy.py'

 decisions=read(mission/'decisions.json');captures=read(mission/'captures.json');trace=[json.loads(x) for x in (mission/'physical-trace.jsonl').read_text().splitlines()];links=[]
 assert trace and all(float(b['t_s'])>=float(a['t_s']) for a,b in zip(trace,trace[1:]))
 for i,capture in enumerate(captures):
  dpath=mission/'semantic-feedback'/f'{i:06d}';receipt=read(dpath/'receipt.json');prediction=receipt['prediction'];gate=receipt['gate'];t=capture['t_s'];rgbpath=contained(mission,capture['image']);rgb=np.asarray(Image.open(rgbpath).convert('RGB'));ids=np.asarray(Image.open(dpath/'predicted_component_ids.png'))
  assert sha(rgbpath)==capture['image_sha256']==prediction['source_png_sha256'] and hashlib.sha256(rgb.tobytes()).hexdigest()==prediction['rgb_pixel_sha256']
  assert prediction['runtime']['device']==binding_doc['semantic_device'] and prediction['manifest_sha256']==protocol['legacy_manifest_sha256'] and prediction['weights_sha256']==protocol['legacy_weights_sha256']
  assert prediction['capture_time_s']==t and prediction['frame_id']==f'live-rgb/{i:06d}' and prediction['inference_wall_s']>0
  assert hashlib.sha256(ids.tobytes()).hexdigest()==gate['prediction_mask_sha256']
  arrays=np.load(mission/'assessments'/f'{i:06d}.npz',allow_pickle=False);saved=read(mission/'assessments'/f'{i:06d}.json');original=CaptureAssessment(*(arrays[k].copy() for k in ['accepted','uncertain','rejected','quality','reason_codes']),saved['diagnostics']);eligible=arrays['geometric_eligible']
  frame=read(mission/'live-rgb'/f'{i:06d}.json')
  assert frame['native_mission_evidence'] is True and frame['synthetic_fixture'] is False and frame['image_sha256']==sha(rgbpath) and frame['t_s']==t
  gated=gate_assessment(original,eligible,ids,prediction,points=atlas.points,position=frame['camera_position_m'],rotation=frame['camera_to_world_rotation'],intrinsics=frame['intrinsics'],frame_id=prediction['frame_id'],source_png_sha256=sha(rgbpath),capture_time_s=t)
  retained=np.load(dpath/'controller-assessment.npz',allow_pickle=False)
  for k in ['accepted','uncertain','rejected','quality','reason_codes']:assert np.array_equal(retained[k],getattr(gated,k)),k
  assert not np.any(gated.accepted & ~original.accepted)
  candidates=[(j,d) for j,d in enumerate(decisions) if d['t_s']==t]
  # Final capture may have no subsequent decision; retain it but it cannot establish a control link.
  if not candidates:
   assert i==len(captures)-1 and not result['success'],'Missing postcapture policy decision midmission'
   continue
  j,d=candidates[0];physical=next(row for row in trace if row['t_s']==t)
  for state in [historical,semantic]:
   state.sync(physical['actual_position_m'],physical['velocity_m_s'],t);state.arrive(capture['view']);state.decisions=j;ready=saved['last_readiness'];state.sync_capture_readiness(capture['view'],ready['pointing_error_rad'],ready['angular_speed_rad_s'])
  historical.capture_feedback(eligible,original,saved['provenance']);semreceipt=commit_controller_feedback(semantic,eligible,gated,saved['provenance'])
  recorded=receipt['controller_receipt'];assert recorded==capture['semantic_feedback']['controller_receipt'];assert set(semreceipt)==set(recorded)
  compare_readiness(semreceipt['capture_readiness'],recorded['capture_readiness'])
  for key in semreceipt:
   if key!='capture_readiness':assert semreceipt[key]==recorded[key],key
  chain_indices=command_window(decisions,j,atlas.n_views,result['success']);chain=[];after=[]
  for chain_index in chain_indices:
   d=decisions[chain_index]
   if chain_index!=j:
    assert d['t_s']==t,'Zero-time chain unexpectedly advances time before physical action'
    physical=next(row for row in trace if row['t_s']==d['t_s'])
    for state in [historical,semantic]:
     state.sync(physical['actual_position_m'],physical['velocity_m_s'],d['t_s']);compare_readiness(audit_capture_readiness(state,physical),d['last_readiness'])
   assert np.array_equal(semantic.observation(),np.asarray(d['raw_observation'])) and np.array_equal(historical.observation(),np.asarray(d['historical_quality_observation']))
   assert d['semantic_feedback_binding']==binding and d['action_selection']=='argmax' and d['uniform_draw'] is None
   probs=np.asarray(d['probabilities']);assert np.isfinite(probs).all() and probs.ndim==1 and abs(float(probs.sum())-1)<1e-5
   with torch.no_grad():dist,value=policy.distribution(torch.as_tensor(semantic.observation())[None])
   replay=dist.probs[0].cpu().numpy();assert np.isfinite(value.detach().cpu().numpy()).all()
   assert np.array_equal(replay,probs),'Frozen CPU policy B1 probabilities differ; no tolerance/backend repair'
   action=int(probs.argmax());assert d['proposed_action']==semantic.action_name(action)
   assert d['proposed_action_index']==action==d['executed_action_index'] and d['executed_action']==d['proposed_action']
   end=d.get('end_t_s');zero=end is not None and end==d['t_s']
   chain.append(dict(decision=chain_index,start_t_s=d['t_s'],end_t_s=end,proposed_action=d['proposed_action'],executed_action=d['executed_action'],numeric_distribution_exact=True,zero_time_view_selection=zero,physical_movement_claimed=False))
   if zero:
    # Exact native semantics: increment then arrive; no physics step or new coverage.
    assert action<atlas.n_views
    for state in [historical,semantic]:state.decisions+=1;state.arrive(action)
   else:
    after=[r for r in trace if r['t_s']>d['t_s'] and r['t_s']<=(float('inf') if end is None else end)]
    assert after,'No physical continuation after the first positive-duration/partial command'
    assert all(np.isfinite(r['actual_position_m']).all() and np.isfinite(r['velocity_m_s']).all() and r['clearance_lower_bound_m']>=2 for r in after)
    chain[-1].update(actual_physics_advanced=True,trace_rows=len(after),actual_end_t_s=after[-1]['t_s'],partial_final_action=end is None)
  assert after and chain[-1].get('actual_physics_advanced'),'Zero-time choices alone cannot establish physical continuation'
  first=decisions[j]
  links.append(dict(capture=i,decision=j,rgb_sha256=sha(rgbpath),prediction_mask_sha256=gate['prediction_mask_sha256'],semantic_observation_sha256=hashlib.sha256(np.asarray(first['raw_observation'],dtype=np.float64).tobytes()).hexdigest(),proposed_action=first['proposed_action'],executed_action=first['executed_action'],command_chain=chain,physical_action_decision=chain_indices[-1],physical_start_t_s=decisions[chain_indices[-1]]['t_s'],physical_end_t_s=after[-1]['t_s'],trace_rows=len(after)))
 assert links,'Actual inferenceÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ledgerÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢subsequent policyÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢physics link absent'
 # Frozen CPU B1 distribution is independently replayed on reconstructed semantic observations.
 for record in result['policy_source_binding']['modules']:
  source=contained(capsule,'code/campaign/'+('contracts.py' if record['module']=='contracts' else 'task/'+record['module']+'.py'));assert sha(source)==record['sha256']
  assert record['path']==protocol['remote_capsule']+'/code/campaign/'+('contracts.py' if record['module']=='contracts' else 'task/'+record['module']+'.py')
 complete=bool(result['success'] and result['reason']=='complete' and not result['truncated'])
 if result.get('error') or result['truncated']:complete=False
 return dict(schema='native-semantic-matched-evidence-v1',integration_link_valid=True,linked_captures=links,historical_completion=complete,historical_result=result,semantic_result=read(mission/'semantic-feedback/controller-result.json'),operational_timeout_is_partial=not complete,no_semantic_GT=True,no_forced_divergence=True,independent_policy_numeric_replay=True,resource_evidence=resource,protocol_sha256=args.protocol_sha256,validator_sha256=sha(__file__),scope='Source-bound actual runtime chain, separate historical scoring; no matched-renderer mission advantage or held-out claim')

def main():
 ap=argparse.ArgumentParser()
 for name in ['capsule','mission','protocol','platform','gpu-jsonl','closeout','atlas','output','run-binding','case-contract']:ap.add_argument('--'+name,type=Path,required=True)
 ap.add_argument('--run-binding-sha256',required=True);ap.add_argument('--protocol-sha256',required=True);a=ap.parse_args();assert not a.output.exists()
 try:r=validate(a)
 except Exception as e:
  with a.output.open('x') as f:json.dump(dict(integration_link_valid=False,error=repr(e),validator_sha256=sha(__file__)),f,indent=2)
  raise
 with a.output.open('x') as f:json.dump(r,f,indent=2)
if __name__=='__main__':main()
