"""Frozen-actor, recorded-trajectory replay with real prediction masks.

Default mode reconstructs the original flown semantic ledger as a seam check.
External predictions require a hash-bound qualified contract. Geometry/quality,
physical states and actions follow the original trace; alternative proposals
are unflown. There is no GT/scorer input and no actor/gate threshold change.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,hashlib,importlib.util,json,os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from PIL import Image
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parents[1]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked(ref):
    assert set(ref)>={'path','sha256'}
    p=Path(ref['path']).resolve();assert sha(p)==ref['sha256'],str(p);return p
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',type=Path);p.add_argument('--contract-sha256');p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    assert not a.output.exists();a.output.resolve().relative_to(HERE)
    qpath=BASE/'ppo/ROOT-TO-NODE-NATIVE63-QUALIFIED-032.json';q=read(qpath)
    assert sha(qpath)=='63c58f8df433db32c537b860db17bfbbb4c49776d31b2dfc2302c8ae2f6a4dc8'
    run=Path(q['local_mission']);snapshot=run/'source-snapshot';source_manifest=read(snapshot/'manifest.json')
    for ref in source_manifest:assert sha(snapshot/ref['path'])==ref['sha256']
    source=lambda name: snapshot/next(r['path'] for r in source_manifest if r['name']==name)
    sys.path.insert(0,str(snapshot));sys.path.insert(0,str(snapshot/'campaign'));sys.path.insert(0,str(snapshot/'campaign/task'))
    from environment import Atlas
    from image_environment import ImageTaskState
    from image_policy import load_policy
    from campaign.contracts import CaptureAssessment
    capsule=BASE/'ppo/native63-finalize-v1/extracted-review-copy/runtime/capsule'
    audit=load_module('bound_readiness_methods',capsule/'audits/audit_native_semantic.py')
    seam_path=source('semantic_adapter.py');seam_text=seam_path.read_text(encoding='utf-8')
    assert sha(seam_path)=='adee8d63a0356ce61a710111583b7571fcd27d934f3d1d6ab7fb17ee40af7ec6'
    args=read(run/'arguments.json');decisions=read(run/'decisions.json');captures=read(run/'captures.json')
    atlas_path=BASE/'ppo/native63-finalize-v1/extracted-review-copy/runtime/assets/atlas'
    atlas=Atlas(atlas_path);samples=np.load(run/'coverage-samples.npz',allow_pickle=False)
    initial=ImageTaskState(atlas,home=args['initial_home'],initial_coverage=samples['initial_seen'],
        initial_accepted_coverage=samples['initial_accepted_seen'],image_config=read(source(Path(args['image_config']).name)))
    checkpoint=capsule/'code/campaign/runtime/checkpoint.pt';assert sha(checkpoint)==q['PPO_checkpoint_sha256']
    torch.set_num_threads(1);policy=load_policy(checkpoint,device='cpu');policy.eval()
    contract=None;external=False
    if a.contract:
        assert a.contract_sha256 and sha(a.contract)==a.contract_sha256
        contract=read(a.contract);assert contract['schema']=='qualified-paired-predictions-native63-fixed-trace-v1'
        assert contract['qualified'] is True and contract['models_frozen_before_final_scores'] is True
        assert contract['original_mission_decisions_sha256']==sha(run/'decisions.json')
        qualification=read(checked(contract['renderer_qualification']))
        assert qualification.get('qualified') is True
        models=contract['models'];assert len(models)>=2
        expected_seeds=contract['expected_seeds']
        assert expected_seeds==[50,51,52][:len(expected_seeds)] and 1<=len(expected_seeds)<=3
        assert len(models)==2*len(expected_seeds) and len({m['id'] for m in models})==len(models)
        assert {(m['seed'],m['training_domain']) for m in models}=={(s,d) for s in expected_seeds for d in ['raster','pt']}
        pins={}
        for model in models:
            weights=checked(model['weights']);manifest=checked(model['manifest']);freeze=read(checked(model['freeze']))
            assert freeze.get('frozen') is True
            assert freeze['weights_sha256']==sha(weights) and freeze['manifest_sha256']==sha(manifest)
            pins[sha(weights)]=sha(manifest)
        streams=contract['streams'];assert len(streams)==2*len(models)
        by_model={m['id']:m for m in models}
        for stream in streams:
            assert stream['model_id'] in by_model and stream['render_domain'] in ['raster','pt']
            assert [r['capture_index'] for r in stream['captures']]==list(range(len(captures)))
            model=by_model[stream['model_id']]
            for r in stream['captures']:
                checked(r['rgb']);checked(r['mask']);prov=read(checked(r['provenance']));camera=read(checked(r['camera_qualification']))
                assert camera['passed'] is True
                assert prov['weights_sha256']==model['weights']['sha256'] and prov['manifest_sha256']==model['manifest']['sha256']
                assert prov['rgb_sha256']==r['rgb']['sha256'] and prov['mask_sha256']==r['mask']['sha256']
        assert len({s['id'] for s in streams})==len(streams)
        for model in models:
            assert {s['render_domain'] for s in streams if s['model_id']==model['id']}=={'raster','pt'}
        # Only the frozen identity registry changes. The exact gate AST, numeric
        # thresholds, projection and state update logic remain original.
        tree=ast.parse(seam_text);changed=0
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='pins':
                node.value=ast.parse(repr(pins),mode='eval').body;changed+=1
        assert changed==1
        seam=type(sys)('qualified_identity_registry_semantic_gate');exec(compile(ast.fix_missing_locations(tree),str(seam_path),'exec'),seam.__dict__)
        effective_gate_sha256=hashlib.sha256(ast.unparse(tree).encode('utf-8')).hexdigest()
        external=True
    else:
        seam=load_module('original_flown_semantic_gate',seam_path)
        streams=[{'id':'original_flown','captures':None}]
        effective_gate_sha256=sha(seam_path)
    historical=initial;states={s['id']:seam.controller_copy(initial) for s in streams}
    timestamps={d['t_s'] for d in decisions}|{d['end_t_s'] for d in decisions if 'end_t_s' in d};traces={}
    with (run/'physical-trace.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['t_s'] in timestamps:traces[r['t_s']]=r
    assert set(traces)==timestamps
    all_rows=[];capture_rows=[];capture_index=0
    for i,d in enumerate(decisions):
        physical=traces[d['t_s']]
        for state in [historical,*states.values()]:
            state.sync(physical['actual_position_m'],physical['velocity_m_s'],physical['t_s'])
            audit.compare_readiness(audit.audit_capture_readiness(state,physical),d['last_readiness'])
        np.testing.assert_allclose(historical.observation(),d['historical_quality_observation'],rtol=0,atol=1e-7)
        outputs={}
        for name,state in states.items():
            obs=state.observation()
            with torch.no_grad():dist,_=policy.distribution(torch.from_numpy(obs)[None])
            probs=dist.probs[0].cpu().numpy()
            if not external:
                np.testing.assert_allclose(obs,d['raw_observation'],rtol=0,atol=1e-7)
                np.testing.assert_allclose(probs,d['probabilities'],rtol=2e-5,atol=2e-6)
                assert int(probs.argmax())==d['executed_action_index']
            outputs[name]={'observation':obs.tolist(),'probabilities':probs.tolist(),'proposed_action_index':int(probs.argmax()),
                           'executed_action_index':None if external else d['executed_action_index']}
        all_rows.append({'decision':i,'t_s':d['t_s'],'recorded_action_index':d['executed_action_index'],'streams':outputs})
        for state in [historical,*states.values()]:state.decisions+=1
        action=d['executed_action_index']
        if 'end_t_s' not in d:continue
        if action<atlas.n_views:
            for state in [historical,*states.values()]:state.arrive(action)
        elif action==historical.capture_action and historical.last_view>=0:
            c=captures[capture_index];physical=traces[d['end_t_s']]
            assert c['t_s']==d['end_t_s'] and c['view']==historical.last_view
            for state in [historical,*states.values()]:
                state.sync(physical['actual_position_m'],physical['velocity_m_s'],physical['t_s'])
                audit.compare_readiness(audit.audit_capture_readiness(state,physical),c['last_readiness'])
            saved=read(run/f'assessments/{capture_index:06d}.json');arrays=np.load(run/f'assessments/{capture_index:06d}.npz',allow_pickle=False)
            eligible=arrays['geometric_eligible'];original=CaptureAssessment(*(arrays[k].copy() for k in ['accepted','uncertain','rejected','quality','reason_codes']),saved['diagnostics'])
            frame_path=(run/c['image']).with_suffix('.json');frame=read(frame_path);details={}
            original_mask=None
            if external:
                original_mask=np.asarray(Image.open(run/'semantic-feedback'/f'{capture_index:06d}'/'predicted_component_ids.png'))
            for stream in streams:
                name=stream['id'];state=states[name]
                if external:
                    ref=stream['captures'][capture_index];model=by_model[stream['model_id']]
                    for key in ['camera_position_m','camera_to_world_rotation','intrinsics']:assert ref[key]==frame[key]
                    mask_path=checked(ref['mask']);ids=np.asarray(Image.open(mask_path));counts=np.bincount(ids.ravel(),minlength=10)
                    assert ids.dtype==np.uint8 and ids.shape==original_mask.shape==(frame['intrinsics']['height'],frame['intrinsics']['width']) and np.all(ids<10)
                    frame_id=f"fixed-trace-{name}-{capture_index:06d}"
                    prediction={'schema':'ppo-unet-rgb-observation-v1','class_ids':seam.TAXONOMY,'frame_id':frame_id,
                        'source_png_sha256':ref['rgb']['sha256'],'capture_time_s':c['t_s'],'native_resolution':[frame['intrinsics']['width'],frame['intrinsics']['height']],
                        'weights_sha256':model['weights']['sha256'],'manifest_sha256':model['manifest']['sha256'],
                        'component_pixel_count':{k:int(counts[v]) for k,v in seam.TAXONOMY.items()}}
                else:
                    feedback=run/'semantic-feedback'/f'{capture_index:06d}'
                    mask_path=feedback/'predicted_component_ids.png';ids=np.asarray(Image.open(mask_path));prediction=read(feedback/'receipt.json')['prediction'];frame_id=saved['provenance']['frame_id']
                gated=seam.gate_assessment(original,eligible,ids,prediction,points=atlas.points,position=frame['camera_position_m'],
                    rotation=frame['camera_to_world_rotation'],intrinsics=frame['intrinsics'],frame_id=frame_id,
                    source_png_sha256=prediction['source_png_sha256'],capture_time_s=c['t_s'])
                receipt=seam.commit_controller_feedback(state,eligible,gated,saved['provenance'])
                if not external:
                    recorded=np.load(feedback/'controller-assessment.npz',allow_pickle=False)
                    for key in ['accepted','uncertain','rejected','quality','reason_codes']:np.testing.assert_array_equal(getattr(gated,key),recorded[key])
                assert not np.any(gated.accepted&~original.accepted)
                details[name]={'prediction_mask_sha256':sha(mask_path),'RGB_sha256':prediction['source_png_sha256'],
                    'accepted_samples':int(gated.accepted.sum()),'demoted_samples':int((original.accepted&~gated.accepted).sum()),
                    'controller_receipt':receipt}
                if external:
                    details[name]['prediction_pixels_different_from_flown_model']=int((ids!=original_mask).sum())
                    details[name]['predicted_target_pixels']=int(((ids>0)&(ids<9)).sum())
            historical.capture_feedback(eligible,original,saved['provenance'])
            capture_rows.append({'capture_index':capture_index,'t_s':c['t_s'],'streams':details});capture_index+=1
        elif action==historical.return_action:
            physical=traces[d['end_t_s']]
            for state in [historical,*states.values()]:
                state.sync(physical['actual_position_m'],physical['velocity_m_s'],physical['t_s']);state.finish_return()
    assert capture_index==len(captures)==63 and len(all_rows)==127
    summary={}
    for s in streams:
        name=s['id'];observation_deltas=[float(np.max(np.abs(np.asarray(r['streams'][name]['observation'])-np.asarray(d['raw_observation'])))) for r,d in zip(all_rows,decisions)]
        probability_deltas=[float(np.max(np.abs(np.asarray(r['streams'][name]['probabilities'])-np.asarray(d['probabilities'])))) for r,d in zip(all_rows,decisions)]
        summary[name]={'proposals_different_from_recorded_action':sum(r['streams'][name]['proposed_action_index']!=r['recorded_action_index'] for r in all_rows),
          'numeric_inputs_different_from_recorded_at_original_1e_7_tolerance':sum(x>1e-7 for x in observation_deltas),
          'max_absolute_observation_difference_from_recorded':max(observation_deltas),
          'max_absolute_probability_difference_from_recorded':max(probability_deltas)}
        if external:
            model=by_model[s['model_id']];summary[name].update(seed=model['seed'],training_domain=model['training_domain'],render_domain=s['render_domain'])
    pairwise=[]
    if external:
        for seed in expected_seeds:
            pairs=[]
            for train in ['raster','pt']:
                pairs.append((next(s for s in streams if by_model[s['model_id']]['seed']==seed and by_model[s['model_id']]['training_domain']==train and s['render_domain']=='raster'),next(s for s in streams if by_model[s['model_id']]['seed']==seed and by_model[s['model_id']]['training_domain']==train and s['render_domain']=='pt'),'same_model_two_render_inputs'))
            for render in ['raster','pt']:
                pairs.append((next(s for s in streams if by_model[s['model_id']]['seed']==seed and by_model[s['model_id']]['training_domain']=='raster' and s['render_domain']==render),next(s for s in streams if by_model[s['model_id']]['seed']==seed and by_model[s['model_id']]['training_domain']=='pt' and s['render_domain']==render),'same_render_two_models'))
            for left,right,kind in pairs:
                delta=[float(np.max(np.abs(np.asarray(r['streams'][left['id']]['observation'])-np.asarray(r['streams'][right['id']]['observation'])))) for r in all_rows]
                pairwise.append({'seed':seed,'kind':kind,'left_stream':left['id'],'right_stream':right['id'],'decisions':len(all_rows),'changed_numeric_inputs_at_original_1e_7_tolerance':sum(x>1e-7 for x in delta),'changed_proposed_argmax_actions':sum(r['streams'][left['id']]['proposed_action_index']!=r['streams'][right['id']]['proposed_action_index'] for r in all_rows),'max_absolute_observation_difference':max(delta)})
    report={'schema':'native63-fixed-trajectory-observation-replay-v1','utc':datetime.now(timezone.utc).isoformat(),
        'unflown_alternative_proposals':external,'mode':'qualified_paired_predictions' if external else 'original_flown_seam_reconstruction',
        'decisions':127,'captures':63,'summary':summary,'pairwise_fixed_trace_comparisons':pairwise,'decision_rows':all_rows,'capture_rows':capture_rows,
        'contract_sha256':a.contract_sha256 if external else None,'policy_checkpoint_sha256':sha(checkpoint),'original_gate_sha256':sha(seam_path),
        'identity_registry_only_change':external,'effective_gate_AST_source_sha256':effective_gate_sha256,'semantic_GT_consumed':False,'original_RGB_depth_quality_fixed':True,
        'source_files':{str(x):sha(x) for x in [qpath,run/'decisions.json',run/'captures.json',snapshot/'manifest.json',Path(__file__)]},
        'scope':'Recorded trajectory and all original quality assessments fixed. Alternative policy proposals are never executed; no new flight, renderer-dependent quality comparison or navigation superiority follows. No threshold/policy changes.'}
    with a.output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({'mode':report['mode'],'decisions':127,'captures':63,'summary':summary,'output':str(a.output)}))
if __name__=='__main__':main()
