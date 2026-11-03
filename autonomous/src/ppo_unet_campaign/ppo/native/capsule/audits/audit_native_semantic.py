"""Independent native evidence audit: reconstruct observations and camera rays.

Uses executed task source only for observation reconstruction/model inference;
uses an independent Embree tracer for every actual stable camera-dwell sample.
This is numerical/geometry verification, never RGB image qualification.
"""
import argparse,ast,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_double(triangles,origin,direction):
    """Independent float64 nearest triangle intersection, without tolerance inflation."""
    e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
    h=np.cross(direction,e2);det=(e1*h).sum(1);inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-12)
    s=origin-triangles[:,0];u=inv*(s*h).sum(1);q=np.cross(s,e1);v=inv*(direction*q).sum(1);t=inv*(e2*q).sum(1)
    eligible=(np.abs(det)>1e-12)&(u>=0)&(v>=0)&(u+v<=1)&(t>1e-7)
    distances=np.where(eligible,t,np.inf);i=int(distances.argmin())
    return {'face':i,'hit_distance_m':float(distances[i]),'barycentric':[float(1-u[i]-v[i]),float(u[i]),float(v[i])]}


def rotation(q):
    q=np.asarray(q,dtype=float);w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],
                     [2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],
                     [2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]])


def audit_capture_readiness(state,row):
    """Independently derive instantaneous camera orientation from native pose."""
    if state.last_view<0:return None
    forward=state.atlas.aims[state.last_view]-np.asarray(row['actual_position_m'])
    forward=forward/np.linalg.norm(forward)
    up=np.array([0.,0.,1.]) if abs(forward[2])<=.98 else np.array([0.,1.,0.])
    right=np.cross(forward,up);right/=np.linalg.norm(right)
    camera=np.column_stack([right,np.cross(right,forward),-forward])
    mount=np.asarray(state.atlas.meta['camera_mount']['camera_to_body_rotation'])
    desired_body=camera@mount.T;actual_body=rotation(row['actual_quaternion_wxyz'])
    angle=float(np.arccos(np.clip((np.trace(desired_body@actual_body.T)-1)/2,-1,1)))
    omega=float(np.linalg.norm(row['omega_world_rad_s']))
    return state.sync_capture_readiness(state.last_view,angle,omega)


def compare_readiness(actual,recorded):
    if actual is None:
        assert recorded is None
        return
    assert actual['target_view_id']==recorded['target_view_id']
    assert actual['qualified_instantaneous']==recorded['qualified_instantaneous']
    for key in ('pointing_error_rad','angular_speed_rad_s','position_error_m','speed_mps','t_s'):
        np.testing.assert_allclose(actual[key],recorded[key],rtol=0,atol=1e-7)


def audit_public_prior(arguments,manifest,source,atlas,image_config,metadata,result,checkpoint=None):
    digest=None
    if image_config['prior_kind']=='declared_nominal_estimate':
        name=Path(arguments['public_prior']).name
        entry=next(item for item in manifest if item['name']==name)
        path=source/entry.get('path',entry['name']);digest=sha(path);prior=json.loads(path.read_text())
        assert digest==image_config['prior_sha256']
        assert prior['schema']=='nominal-public-image-planning-prior-v1'
        assert prior['source_condition']=='fixed_2k' and prior['planning_only'] is True
        assert prior['supplies_ledger_credit'] is False and prior['uses_other_conditions'] is False
        assert prior['component_ids']==atlas.component_ids
        np.testing.assert_array_equal(prior['view_ids'],np.arange(atlas.n_views))
        np.testing.assert_array_equal(prior['predicted_acceptance_fraction'],image_config['unobserved_quality_prior'])
        assert prior['source_hashes']['atlas_sha256']==sha(atlas.path/'atlas.npz')
        assert prior['source_hashes']['atlas_config_sha256']==sha(atlas.path/'config.json')
    else:assert image_config['prior_kind']=='upper_bound_only' and image_config['prior_sha256'] is None
    assert metadata.get('public_prior_sha256')==result.get('public_prior_sha256')==digest
    if checkpoint is not None:assert checkpoint.get('public_prior_sha256')==digest
    return digest


def audit_initial_coverage(arguments,manifest,source,atlas,metadata,result,saved):
    initial=(np.random.default_rng(arguments['seed']).random(len(atlas.points))<arguments['initial_known_fraction'])&atlas.external
    digest=None
    if arguments.get('initial_coverage'):
        name=Path(arguments['initial_coverage']).name
        entry=next(item for item in manifest if item['name']==name)
        path=source/entry.get('path',entry['name']);digest=sha(path)
        with np.load(path,allow_pickle=False) as reset:initial=reset['initial_seen'].copy()
    assert metadata.get('initial_coverage_sha256')==result.get('initial_coverage_sha256')==digest
    assert initial.dtype==np.bool_ and initial.shape==atlas.external.shape
    assert not np.any(initial&~atlas.external)
    np.testing.assert_array_equal(initial,saved)
    return initial


def audit_initial_home(arguments,atlas,metadata,result,trace):
    """Reconstruct the declared home, including non-candidate development starts."""
    explicit=arguments.get('initial_home')
    home=np.asarray(atlas.positions[arguments['start_view']] if explicit is None else explicit,dtype=float)
    assert home.shape==(3,) and np.isfinite(home).all()
    if explicit is not None:
        assert np.linalg.norm(home-atlas.center)>=float(atlas.radius)-1e-6
    if explicit is not None or 'initial_home_m' in metadata or 'initial_home_m' in result:
        np.testing.assert_array_equal(metadata['initial_home_m'],home)
        np.testing.assert_array_equal(result['initial_home_m'],home)
    assert trace and trace[0]['t_s']==0
    # PhysX stores the initial position in float32; the task home remains float64.
    np.testing.assert_allclose(trace[0]['actual_position_m'],home,rtol=0,atol=2e-6)
    declaration=result.get('native',{}).get('initial_pose_declaration')
    if declaration is not None:
        np.testing.assert_array_equal(declaration['requested_position_m'],home)
        np.testing.assert_array_equal(declaration['actual_initial_state']['actual_position_m'],trace[0]['actual_position_m'])
        np.testing.assert_allclose(rotation(declaration['body_quaternion_wxyz']),rotation(trace[0]['actual_quaternion_wxyz']),rtol=0,atol=2e-6)
    return home.copy()


def main():
    assert sha(Path(__file__).with_name('semantic_replay.py'))=='a7223bfb3536e419282626af1d0baace5434293a7a240ccbe44b76638e2d0af5'
    from semantic_replay import SemanticReplay
    assert Path(sys.modules['semantic_replay'].__file__).resolve()==Path(__file__).with_name('semantic_replay.py').resolve()
    executed_audit_source_sha256=sha(Path(__file__))
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--atlas',required=True)
    p.add_argument('--checkpoint');p.add_argument('--geometry',required=True);p.add_argument('--out',required=True)
    p.add_argument('--skip-rays',action='store_true');a=p.parse_args();begin=time.perf_counter();torch.set_num_threads(2)
    run=Path(a.run);source=run/'source-snapshot';atlas_dir=Path(a.atlas)
    read=lambda name:json.loads((run/name).read_text())
    manifest=read('source-snapshot/manifest.json')
    for item in manifest:
        assert sha(source/item.get('path',item['name']))==item['sha256'],item['name']
        if (source/item['name']).exists():assert sha(source/item['name'])==item['sha256'],item['name']
    sys.path.insert(0,str(source.resolve()))
    from case_guard import validate_case
    validate_case(run)
    args=read('arguments.json');image_task=args.get('task_kind','geometry')=='image'
    if image_task:sys.path.insert(0,str((source/'campaign/task').resolve()))
    from environment import Atlas,TaskState,reference_action
    from policy import load_policy
    image_config=None
    if image_task:
        from image_environment import ImageTaskState as TaskState,image_reference_action as reference_action
        from image_policy import load_policy
        from campaign.contracts import CaptureAssessment
        config_name=Path(args['image_config']).name
        config_entry=next(item for item in manifest if item['name']==config_name)
        config_path=source/config_entry.get('path',config_entry['name'])
        image_config=json.loads(config_path.read_text())
    atlas=Atlas(atlas_dir);checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False) if a.checkpoint else None
    digest=sha(a.checkpoint) if a.checkpoint else None
    result=read('mission-result.json');metadata=read('replay-metadata.json')
    if args.get('scripted_strategy') in ('global_reference','global_reference_guarded'):
        assert args['controller']=='scripted'
        if args['scripted_strategy']=='global_reference_guarded':
            assert image_task
            from global_reference import guarded_global_reference_action as reference_action,GUARDED_REFERENCE_VERSION as REFERENCE_VERSION
        else:
            from global_reference import global_reference_action as reference_action,REFERENCE_VERSION
        binding={'version':REFERENCE_VERSION,'source_sha256':sha(source/'global_reference.py')}
        assert metadata['reference_binding']==result['reference_binding']==binding
    feedback_mode=args.get('feedback_mode','enabled')
    assert feedback_mode in ('enabled','local_quality_history_hidden')
    if feedback_mode!='enabled':
        assert image_task and args['controller']!='scripted'
        from image_ablation import partial_quality_history,ABLATION_VERSION
        expected_ablation={'version':ABLATION_VERSION,'source_sha256':sha(source/'campaign/task/image_ablation.py')}
    else:expected_ablation=None
    if image_task:
        assert metadata['feedback_mode']==result['feedback_mode']==feedback_mode
        assert metadata['feedback_ablation']==result['feedback_ablation']==expected_ablation
    if image_task:
        assert args['assessment_version']=='v2'
        expected_bindings={}
        for key,name in [('v1_source_sha256','quality.py'),('v1_config_sha256',Path(args['quality_config']).name),
                         ('v2_source_sha256','quality_v2.py'),('v2_config_sha256',Path(args['quality_v2_config']).name)]:
            entry=next(item for item in manifest if item['name']==name)
            expected_bindings[key]=sha(source/entry.get('path',entry['name']))
        assert metadata['assessment_bindings']==result['assessment_bindings']==expected_bindings
    assert args['controller']==result['controller'] and args['controller'] in ('ppo','starting_policy','scripted')
    if checkpoint:
        assert checkpoint['atlas_sha256']==sha(atlas_dir/'atlas.npz')
        if image_task:
            assert checkpoint['config_sha256']==sha(atlas_dir/'config.json')
            assert checkpoint['image_config_sha256']==sha(config_path)
            assert checkpoint['assessment_bindings']==expected_bindings
            if args['controller']=='ppo':assert checkpoint['stage']=='fresh_on_policy_PPO' and checkpoint['update']>0
        else:
            assert checkpoint['config']==atlas.config
            if args['controller']=='ppo':assert checkpoint['kind']=='PPO' and checkpoint['update']>0
    else:assert args['controller']=='scripted'
    if image_task:audit_public_prior(args,manifest,source,atlas,image_config,metadata,result,checkpoint)
    assert result['checkpoint_sha256']==metadata['checkpoint_sha256']==digest
    model=load_policy(a.checkpoint) if a.checkpoint else None
    trace=read('physical-trace.json');decisions=read('decisions.json');captures=read('captures.json');coverage=read('coverage.json')
    samples=np.load(run/'coverage-samples.npz');t=np.array([r['t_s'] for r in trace]);xyz=np.array([r['actual_position_m'] for r in trace]);vel=np.array([r['velocity_m_s'] for r in trace])
    assert np.isfinite(xyz).all() and np.isfinite(vel).all() and np.all(np.diff(t)>0)
    dt=result['native']['dt_s'];np.testing.assert_allclose(np.diff(t),dt,rtol=0,atol=1e-7)
    hard_events=[{'t_s':r['t_s'],'events':r['hard_events']} for r in trace if r.get('hard_events',[])]
    actual_center=(np.load(a.geometry)['triangles'].min((0,1))+np.load(a.geometry)['triangles'].max((0,1)))/2
    native=result['native'];np.testing.assert_allclose(actual_center,native['target_center_m'],atol=1e-6)
    clearance=np.linalg.norm(xyz-actual_center,axis=1)-native['target_radius_m']-native['probe_radius_m']
    np.testing.assert_allclose(clearance,[r['clearance_lower_bound_m'] for r in trace],atol=1e-5)
    contacts=native['contacts'];assert contacts['available'] and contacts['sampled_physics_substeps']==len(trace)
    safety_pass=not hard_events and clearance.min()>=atlas.config['flight']['clearance_m'] and contacts['contact_points_observed']==0 and np.linalg.norm(vel,axis=1).max()<=native['cruise_m_s']*1.25
    if result['success']:assert safety_pass
    assert (np.linalg.norm(np.diff(xyz,axis=0),axis=1)/dt).max()<=native['cruise_m_s']*1.25+.01
    initial=audit_initial_coverage(args,manifest,source,atlas,metadata,result,samples['initial_seen'])
    home=audit_initial_home(args,atlas,metadata,result,trace)
    if image_task:
        assert metadata['image_config_sha256']==sha(config_path)
        state=TaskState(atlas,home,initial,
                        initial_accepted_coverage=samples['initial_accepted_seen'],image_config=image_config)
    else:state=TaskState(atlas,home,initial)
    np.testing.assert_allclose([coverage[0]['covered_area_m2'][n] for n in atlas.component_ids],state.coverage()*atlas.denominators,atol=1e-7)
    if checkpoint:assert state.observation_version==checkpoint['observation_version']
    assert image_task and args['semantic_model']=='legacy' and feedback_mode=='enabled'
    semantic=SemanticReplay(state,run,audit_capture_readiness,compare_readiness)
    assert not a.skip_rays,'Full independent ray audit required for this derivative'
    np.testing.assert_array_equal(samples['sample_groups'],atlas.sample_groups)
    np.testing.assert_array_equal(samples['sample_weights'],atlas.sample_weights)
    masks=samples['capture_masks'];assert len(masks)==len(captures)
    capture_index=0;max_obs_difference=0.;max_probability_difference=0.;action_counts={};capture_checks=[]
    action_rng=random.Random(args['seed'] if args.get('action_seed') is None else args['action_seed'])
    def row_at(timestamp):
        i=int(np.argmin(np.abs(t-timestamp)));assert abs(t[i]-timestamp)<1e-7
        return trace[i]
    for index,decision in enumerate(decisions):
        row=row_at(decision['t_s']);state.sync(row['actual_position_m'],row['velocity_m_s'],row['t_s'])
        if image_task:compare_readiness(audit_capture_readiness(state,row),decision['last_readiness'])
        obs=semantic.observation(state,row,decision)
        if image_task:
            np.testing.assert_allclose(obs,decision['raw_observation'],rtol=0,atol=1e-7)
            assert decision['feedback_mode']==feedback_mode and decision['feedback_ablation']==expected_ablation
        if feedback_mode!='enabled':obs=partial_quality_history(obs,atlas.n_views,atlas.n_groups,state.observation_version)
        recorded=np.array(decision['observation'],dtype=np.float32)
        max_obs_difference=max(max_obs_difference,float(np.max(np.abs(obs-recorded))))
        np.testing.assert_allclose(obs,recorded,rtol=1e-6,atol=1e-6)
        if model is not None:
            with torch.no_grad():probability=model.distribution(torch.from_numpy(obs)[None])[0].probs[0].numpy()
            max_probability_difference=max(max_probability_difference,float(np.max(np.abs(probability-np.array(decision['probabilities'])))))
            np.testing.assert_allclose(probability,decision['probabilities'],rtol=2e-5,atol=2e-6)
            if decision.get('action_selection','argmax')=='sample':
                draw=action_rng.random();assert draw==decision['uniform_draw']
                action=min(len(probability)-1,int(np.searchsorted(np.cumsum(np.array(decision['probabilities'],dtype=float)),draw)))
            else:action=int(probability.argmax())
        else:
            assert decision['probabilities'] is None
            action=reference_action(state)
            if args.get('scripted_strategy') in ('global_reference','global_reference_guarded'):assert decision['reference_binding']==binding
        assert action==decision['proposed_action_index']==decision['executed_action_index']
        assert decision['checkpoint_sha256']==digest
        if decision['intervention_reason'] is not None:
            assert action==state.capture_action and state.last_view<0 and 'capture before viewpoint arrival' in decision['intervention_reason']
        assert decision['proposed_action']==decision['executed_action']==state.action_name(action)
        action_counts[state.action_name(action)]=action_counts.get(state.action_name(action),0)+1
        state.decisions+=1;semantic.increment()
        if 'end_t_s' not in decision:
            assert index==len(decisions)-1 and not result['success']
            continue
        if action<atlas.n_views:state.arrive(action);semantic.arrive(action)
        elif action==state.capture_action:
            if state.last_view<0:continue
            capture=captures[capture_index];mask=masks[capture_index]
            assert capture['view']==state.last_view and abs(capture['t_s']-decision['end_t_s'])<1e-7
            assert capture['dwell_start_s']>=decision['t_s'] and capture['t_s']-capture['dwell_start_s']>=atlas.config['flight']['capture_dwell_s']-1e-7
            assert not np.any(mask&~atlas.external)
            before=state.coverage()
            if image_task:
                row=row_at(decision['end_t_s']);state.sync(row['actual_position_m'],row['velocity_m_s'],row['t_s'])
                readiness=audit_capture_readiness(state,row)
                compare_readiness(readiness,capture['last_readiness'])
                record=read(f'assessments/{capture_index:06d}.json')
                compare_readiness(readiness,record['last_readiness'])
                assessed=np.load(run/'assessments'/f'{capture_index:06d}.npz')
                np.testing.assert_array_equal(assessed['geometric_eligible'],mask)
                assessment=CaptureAssessment(*(assessed[k] for k in ('accepted','uncertain','rejected','quality','reason_codes')),record['diagnostics'])
                semantic.capture(capture_index,mask,assessment,record['provenance'],capture,row)
                receipt=state.capture_feedback(mask,assessment,record['provenance']);area=receipt['geometric']
                np.testing.assert_array_equal(receipt['accepted_coverage_after'],capture['feedback_receipt']['accepted_coverage_after'])
            else:area=state.capture(eligible=mask)
            np.testing.assert_allclose(before,capture['coverage_before'],atol=1e-10)
            np.testing.assert_allclose(state.coverage(),capture['coverage_after'],atol=1e-10)
            for name in atlas.component_ids:np.testing.assert_allclose(area['new_area_m2'][name],capture['new_area_m2'][name],atol=1e-8)
            assert area['new_samples']==capture['new_samples']
            np.testing.assert_allclose([coverage[capture_index+1]['covered_area_m2'][name] for name in atlas.component_ids],state.coverage()*atlas.denominators,atol=1e-7)
            capture_index+=1
        else:
            row=row_at(decision['end_t_s']);state.sync(row['actual_position_m'],row['velocity_m_s'],row['t_s']);state.finish_return();semantic.returned(row)
        assert index==len(decisions)-1 or abs(decisions[index+1]['t_s']-decision['end_t_s'])<1e-7
    assert capture_index==len(captures)
    np.testing.assert_array_equal(state.seen,samples['final_seen'])
    if image_task:np.testing.assert_array_equal(state.accepted_seen,samples['final_accepted_seen'])
    np.testing.assert_allclose(state.coverage(),[result['coverage_fraction'][n] for n in atlas.component_ids],atol=1e-10)
    np.testing.assert_allclose(result['mission_time_s'],t[-1],atol=1e-7)
    np.testing.assert_allclose(result['home_error_m'],np.linalg.norm(xyz[-1]-state.home),atol=1e-7)
    np.testing.assert_allclose(result['speed_mps'],np.linalg.norm(vel[-1]),atol=1e-7)
    assert state.success==result['success']
    if result['success']:
        assert state.terminated and not state.truncated and result['error'] is None
        assert np.linalg.norm(xyz[-1]-state.home)<=atlas.config['flight']['home_radius_m']
        assert np.linalg.norm(vel[-1])<=atlas.config['flight']['home_speed_max_mps']
        assert np.all(state.coverage()>=atlas.targets)
        if image_task:assert np.all(state.accepted_coverage()>=state.accepted_targets)
    # The only scripted-selector call in retained execution source must be in
    # the mutually exclusive branch used when no learned policy is loaded.
    tree=ast.parse((source/'run_native.py').read_text());reference_calls=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and ast.unparse(node.test)=='policy is None':
            reference_calls.extend(n for statement in node.body for n in ast.walk(statement) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='reference_action')
    all_calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='reference_action']
    assert len(all_calls)==len(reference_calls)==1
    assert 'reference_action' not in (source/'policy.py').read_text()
    if image_task:assert 'reference_action' not in (source/'campaign/task/image_policy.py').read_text()
    if not a.skip_rays:
        sys.path.insert(0,str(Path(__file__).parent/'vendor'))
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        geometry=np.load(a.geometry)['triangles'];assert sha(a.geometry)==atlas.meta['source_geometry_sha256']
        scene=rtcore_scene.EmbreeScene();mesh=TriangleMesh(scene,np.asarray(geometry,dtype=np.float32))
        mount=atlas.meta['camera_mount'];mount_rotation=np.array(mount['camera_to_body_rotation']);mount_pos=np.array(mount['position_body_m'])
        optics=atlas.meta['camera'];quality=atlas.config['view_quality'];total_disagreements=0;false_positive_samples=0;independent_union=initial.copy()
        raw_unsupported_masks=0;unsupported_new_samples=0;refined_union=initial.copy();geometry_double=geometry.astype(float)
        for cidx,(capture,saved_mask) in enumerate(zip(captures,masks)):
            indices=np.flatnonzero((t>=capture['dwell_start_s']-1e-7)&(t<=capture['t_s']+1e-7))
            assert len(indices)>=int(round(atlas.config['flight']['capture_dwell_s']/dt))+1
            expected=atlas.external.copy();refined_expected=atlas.external.copy();precision_checks=[]
            for i in indices:
                row=trace[i];r=rotation(row['actual_quaternion_wxyz']);camera_rotation=r@mount_rotation;origin=xyz[i]+r@mount_pos
                assert np.linalg.norm(xyz[i]-atlas.positions[capture['view']])<=capture['settling_position_tolerance_m']+1e-7
                assert np.linalg.norm(vel[i])<=min(.003,atlas.config['flight']['capture_speed_max_mps'])+1e-7
                assert row['pointing_error_rad']<=capture['settling_pointing_tolerance_rad']+1e-7
                delta=atlas.points-origin;distance=np.linalg.norm(delta,axis=1);direction=delta/np.maximum(distance[:,None],1e-12)
                cam=delta@camera_rotation;z=-cam[:,2];incidence=np.abs((atlas.normals*direction).sum(1));margin=quality['edge_margin_fraction']
                u=optics['fx']*cam[:,0]/np.maximum(z,1e-10)+optics['width']/2;v=-optics['fy']*cam[:,1]/np.maximum(z,1e-10)+optics['height']/2
                eligible=(z>0)&(u>=margin*optics['width'])&(u<(1-margin)*optics['width'])&(v>=margin*optics['height'])&(v<(1-margin)*optics['height'])
                eligible&=(incidence>=quality['min_incidence_cos'])&(distance/(min(optics['fx'],optics['fy'])*np.maximum(incidence,1e-10))<=quality['max_ground_sample_distance_m'])
                selected=np.flatnonzero(eligible)
                refined_eligible=eligible.copy()
                if len(selected):
                    hits=scene.run(np.ascontiguousarray(np.broadcast_to(origin,(len(selected),3)),dtype=np.float32),np.ascontiguousarray(direction[selected],dtype=np.float32),output=1)
                    eligible[selected]&=(hits['primID']>=0)&(np.abs(hits['tfar']-distance[selected])<=quality['ray_tolerance_m'])
                    refined_eligible=eligible.copy()
                    for local_index in np.flatnonzero(saved_mask[selected]&~eligible[selected]):
                        sample_id=int(selected[local_index]);exact=first_double(geometry_double,origin,direction[sample_id])
                        exact_delta=exact['hit_distance_m']-float(distance[sample_id])
                        reproduced=bool(np.isfinite(exact_delta) and abs(exact_delta)<=quality['ray_tolerance_m'])
                        refined_eligible[sample_id]=reproduced
                        precision_checks.append({'t_s':float(t[i]),'sample_id':sample_id,'component':atlas.component_ids[atlas.sample_groups[sample_id]],
                            'area_m2':float(atlas.sample_weights[sample_id]),'sample_distance_m':float(distance[sample_id]),
                            'embree_hit_face':int(hits['primID'][local_index]),'embree_hit_distance_m':float(hits['tfar'][local_index]),
                            'embree_hit_minus_sample_m':float(hits['tfar'][local_index]-distance[sample_id]),
                            'float64_hit_face':exact['face'],'float64_hit_distance_m':exact['hit_distance_m'],'float64_hit_minus_sample_m':exact_delta,
                            'configured_tolerance_m':quality['ray_tolerance_m'],'float64_corroborates_saved_sample':reproduced})
                expected &= eligible
                refined_expected &= refined_eligible
            np.testing.assert_allclose(origin,capture['actual_camera_position_m'],atol=1e-9)
            np.testing.assert_allclose(camera_rotation,capture['actual_camera_rotation'],atol=1e-9)
            disagree=int(np.count_nonzero(expected!=saved_mask));credited_not_reproduced=int(np.count_nonzero(saved_mask&~expected))
            independent_union|=expected
            refined_union|=refined_expected
            total_disagreements+=disagree;raw_unsupported_masks+=credited_not_reproduced
            unresolved=saved_mask&~refined_expected;false_positive_samples+=int(unresolved.sum())
            extra=np.flatnonzero(expected&~saved_mask)
            previous=initial.copy()
            for earlier in masks[:cidx]:previous|=earlier
            unsupported_new_samples+=int((unresolved&~previous).sum())
            capture_checks.append({'capture':cidx,'view':capture['view'],'actual_dwell_substeps':len(indices),'saved_mask_samples':int(saved_mask.sum()),'independent_mask_samples':int(expected.sum()),'mask_disagreements':disagree,'credited_not_reproduced':credited_not_reproduced,
                'raw_embree_missing_new_samples':int((saved_mask&~expected&~previous).sum()),
                'raw_embree_missing_new_area_m2':float(atlas.sample_weights[saved_mask&~expected&~previous].sum()),
                'unresolved_saved_mask_samples_after_float64_check':int(unresolved.sum()),
                'float64_precision_checks':precision_checks,
                'uncredited_independent_visible_samples':[{'sample_id':int(ix),'component':atlas.component_ids[atlas.sample_groups[ix]],'area_m2':float(atlas.sample_weights[ix]),'already_seen_before_capture':bool(previous[ix]),'point_world_m':atlas.points[ix].tolist()} for ix in extra],
                'native_mask_samples_not_independently_visible':[{'sample_id':int(ix),'component':atlas.component_ids[atlas.sample_groups[ix]],'area_m2':float(atlas.sample_weights[ix]),'already_seen_before_capture':bool(previous[ix]),'point_world_m':atlas.points[ix].tolist()} for ix in np.flatnonzero(saved_mask&~expected)]})
            print(json.dumps(capture_checks[-1]),flush=True)
        # Cross-backend equality is reported separately: an extra Embree hit
        # omitted by CUDA cannot inflate the credited geometric area. Never
        # suppress a saved credited point that Embree fails to corroborate.
        independent_union_exact=bool(np.array_equal(independent_union,samples['final_seen']))
        refined_union_exact=bool(np.array_equal(refined_union,samples['final_seen']))
    else:total_disagreements=None;false_positive_samples=None;independent_union_exact=None;refined_union_exact=None;raw_unsupported_masks=None;unsupported_new_samples=None
    report={'credited_claims_corroborated':false_positive_samples in (None,0),'exact_cross_backend_mask_match':total_disagreements==0,
            'controller':args['controller'],'task_kind':'image' if image_task else 'geometry','feedback_mode':feedback_mode,'mission_success':result['success'],'retained_failure_reason':None if result['success'] else result['reason'],'safety_pass':bool(safety_pass),'hard_events':hard_events,
            'checkpoint_sha256':digest,'source_snapshot_files_hash_verified':len(manifest),
            'audit_source_sha256':executed_audit_source_sha256,'initial_home_m':home.tolist(),
            'native_state_count':len(trace),'decisions_recomputed':len(decisions),'executed_action_substitutions':0,
            'observations_reconstructed_from_native_pose_and_seen_bits':True,'max_observation_abs_difference':max_obs_difference,
            'max_probability_abs_difference':max_probability_difference,'scripted_selector_excluded_from_policy_branch':True,
            'capture_count':len(captures),'all_unique_area_unions_reproduced':True,'independent_camera_dwell_raycast':not a.skip_rays,
            'independent_ray_mask_disagreements':total_disagreements,'credited_samples_not_reproduced':false_positive_samples,
            'raw_embree_saved_mask_samples_not_reproduced':raw_unsupported_masks,
            'unsupported_newly_credited_samples_after_float64_check':unsupported_new_samples,
            'precision_note':'Raw Embree disagreements retained. Saved hits rejected by Embree are separately checked using full-mesh float64 intersections at the unchanged configured tolerance. Exact native GPU hit distances were not retained.',
            'independent_camera_union_matches_final_seen':independent_union_exact,
            'float64_refined_camera_union_matches_final_seen':refined_union_exact,
            'capture_checks':capture_checks,'home_error_m':float(np.linalg.norm(xyz[-1]-state.home)),
            'arrival_speed_mps':float(np.linalg.norm(vel[-1])),'minimum_clearance_lower_bound_m':float(clearance.min()),
            'contacts_observed':contacts['contact_points_observed'],'path_length_m':float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
            'height_range_world_m':[float(xyz[:,2].min()),float(xyz[:,2].max())],
            'coverage_fraction':dict(zip(atlas.component_ids,map(float,state.coverage()))),'wall_seconds':time.perf_counter()-begin,
            'limitations':'Audit of retained native numerical evidence. RGB usefulness and PPO improvement are separate.'}
    report.update(semantic_extension=semantic.report(),original_auditor_sha256='19562bc3d1676432b46869615bb7771d6d213a153f4711661df5695967b9839b',original_auditor_pass_claimed=False)
    Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='capture_checks'},indent=2))
    if false_positive_samples:raise AssertionError('Independent tracer failed to corroborate credited samples; see retained report')


if __name__=='__main__':main()
