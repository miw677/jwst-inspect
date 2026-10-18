"""Image-aware factory/collector and fresh PPO using the proven GAE update.

An explicit hashed task/cache freeze is required before running an experiment.
No target, seed family, training duration or selection criterion is invented.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(_key,'1')
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from environment import Atlas
from image_backend import CachedCaptureSource,ImageApproximateMission,sha256,json_sha
from image_environment import IMAGE_OBSERVATION_VERSION
from image_policy import load_policy
from image_bindings import freeze_experiment,save_checkpoint,_write_json_new,validate_public_prior
from image_ppo_core import ppo_update
from image_evidence import save_torch,load_torch

_ASSETS={}

def bound_path(record,project_root):
    path=(Path(project_root)/record['path']).resolve()
    if sha256(path)!=record['sha256']:raise ValueError('Bound input changed: '+str(path))
    return path

def factory_assets(atlas,run_config):
    """Shared immutable arrays; condition identity/outcomes stay outside state."""
    f=run_config['factory'];root=Path(run_config['project_root']);key=(json_sha(f),str(root.resolve()),sha256(atlas.path/'atlas.npz'))
    if key not in _ASSETS:
        freeze=json.loads(bound_path(f['task_cache_freeze'],root).read_text())
        if freeze.get('task_frozen') is not True or freeze.get('cache_qualified') is not True:
            raise ValueError('Task and render cache freeze is required before any real experiment')
        paths={name:bound_path(f[name],root) for name in ('image_config','macro_timing','image_reward')}
        settings={name:json.loads(path.read_text()) for name,path in paths.items()}
        if 'public_prior' in f:paths['public_prior']=bound_path(f['public_prior'],root)
        validate_public_prior(atlas,settings['image_config'],paths.get('public_prior'))
        sources=[CachedCaptureSource(bound_path(record,root),atlas,project_root=root) for record in f['cache_manifests']]
        assessment_files={name:bound_path(record,root) for name,record in f['assessment_files'].items()}
        _ASSETS[key]=(paths,settings,sources,assessment_files)
    return _ASSETS[key]

def make_env(atlas,run_config,seed,training=True):
    _,settings,sources,_=factory_assets(atlas,run_config)
    return ImageApproximateMission(atlas,sources,settings['image_config'],settings['macro_timing'],settings['image_reward'],seed,training)

def reference_action(state,run_config):
    """Teacher/comparator dispatch only. PPO collection never calls this."""
    name=run_config['reference_controller']
    if name=='global_reference_v1':
        from global_reference import global_reference_action
        return int(global_reference_action(state))
    if name=='global_reference_guarded_v2':
        from global_reference import guarded_global_reference_action
        return int(guarded_global_reference_action(state))
    if name=='image_greedy_v1':
        from image_environment import image_reference_action
        return int(image_reference_action(state))
    raise ValueError('Unknown explicitly selected reference controller')

def collect(net,envs,horizon):
    # Same tensor contract and reset/bootstrap order as continuation/train.py.
    keys=['observations','proposed_actions','executed_actions','old_logprobs','values','next_values','rewards','terminated','truncated','interventions']
    data={key:[] for key in keys};finished=[];receipts=[]
    rng_before=[env.get_rng_state() for env in envs];torch_before=torch.get_rng_state().clone()
    initial_resets=[copy.deepcopy(env.reset_receipt) for env in envs]
    for _ in range(horizon):
        obs=torch.from_numpy(np.stack([env.state.observation() for env in envs]))
        with torch.no_grad():distribution,values=net.distribution(obs);actions=distribution.sample();logp=distribution.log_prob(actions)
        next_obs=[];rewards=[];terminal=[];truncated=[];executed=[];interventions=[];step_receipts=[]
        for env,action in zip(envs,actions.tolist()):
            new,reward,term,trunc,info=env.step(action)
            next_obs.append(new);rewards.append(reward);terminal.append(term);truncated.append(trunc)
            executed.append(info['executed_action']);interventions.append(info['intervention_reason'] is not None)
            row={'transition':copy.deepcopy(info),'reset_after':None}
            if term or trunc:
                finished.append(dict(env.state.summary(),reset_receipt=copy.deepcopy(env.reset_receipt)))
                env.reset();row['reset_after']=copy.deepcopy(env.reset_receipt)
            step_receipts.append(row)
        with torch.no_grad():_,next_values=net.distribution(torch.from_numpy(np.stack(next_obs)))
        values_by_key=[obs,actions,torch.tensor(executed),logp,values,next_values,torch.tensor(rewards,dtype=torch.float32),torch.tensor(terminal),torch.tensor(truncated),torch.tensor(interventions)]
        for key,value in zip(keys,values_by_key):data[key].append(value)
        receipts.append(step_receipts)
    rollout={key:torch.stack(value) for key,value in data.items()}
    rollout.update(transition_receipts=receipts,initial_reset_receipts=initial_resets,environment_rng_before=rng_before,
                   environment_rng_after=[env.get_rng_state() for env in envs],torch_rng_before_collection=torch_before,
                   torch_rng_after_collection=torch.get_rng_state().clone(),backend=ImageApproximateMission.backend)
    return rollout,finished

def evaluate(net,atlas,run_config,cases):
    results=[]
    for case in cases:
        env=make_env(atlas,run_config,int(case['seed']),training=False)
        env.reset(nominal=case.get('nominal',False),source_index=case['source_index'],
                  initial_known_fraction=case.get('initial_known_fraction'),initial_aim_view=case.get('initial_aim_view'))
        while not(env.state.terminated or env.state.truncated):
            if net is None:action=reference_action(env.state,run_config)
            else:
                with torch.no_grad():distribution,_=net.distribution(torch.from_numpy(env.state.observation())[None]);action=int(distribution.probs.argmax(-1))
            env.step(action)
        results.append(dict(env.state.summary(),case=copy.deepcopy(case),reset_receipt=env.reset_receipt,decisions_log=env.state.history,backend=env.backend))
    return results

def prepare_run(atlas,run_config,out,extra_sources=()):
    paths,_,sources,assessment_files=factory_assets(atlas,run_config)
    task=Path(__file__).resolve().parent
    if run_config.get('critic_warmup'):extra_sources=(*extra_sources,task/'image_critic_warmup.py')
    reference_sources=[]
    if run_config['reference_controller'] in ('global_reference_v1','global_reference_guarded_v2'):reference_sources.append(task/'global_reference.py')
    if 'declared_reference_source' in run_config:
        declared=bound_path(run_config['declared_reference_source'],run_config['project_root'])
        if not reference_sources or sha256(reference_sources[0])!=sha256(declared):raise ValueError('Selected reference source differs from prospective recipe')
    for record in run_config.get('reference_dependency_sources',[]):reference_sources.append(bound_path(record,run_config['project_root']))
    extra_sources=(*extra_sources,task/'decision_budget_contract.py',task/'physical_time_contract.py')
    binding=freeze_experiment(out,atlas,paths['image_config'],paths['macro_timing'],paths['image_reward'],sources,assessment_files,
                              extra_source_files=[task/'image_train.py',task/'image_ppo_core.py',*reference_sources,*extra_sources],run_config=run_config,
                              public_prior_path=paths.get('public_prior'))
    _write_json_new(Path(out)/'executed-source/manifest.json',{'source_hashes':binding['source_hashes'],'snapshot_before_training':True})
    return binding

def checked_start(path,atlas,run_config):
    saved=torch.load(path,map_location='cpu',weights_only=False);paths,_,sources,assessment=factory_assets(atlas,run_config)
    expected={'atlas_sha256':sha256(atlas.path/'atlas.npz'),'config_sha256':sha256(atlas.path/'config.json'),
              'image_config_sha256':sha256(paths['image_config']),'macro_timing_sha256':sha256(paths['macro_timing']),
              'image_reward_sha256':sha256(paths['image_reward']),'assessment_bindings':{key:sha256(value) for key,value in assessment.items()},
              'public_prior_sha256':sha256(paths['public_prior']) if 'public_prior' in paths else None,
              'observation_version':IMAGE_OBSERVATION_VERSION}
    for key,value in expected.items():
        if saved.get(key)!=value:
            if key!='image_reward_sha256':raise ValueError('Starting policy binding differs: '+key)
            if run_config.get('physical_time_initialization_receipt'):
                from physical_time_contract import validate_exact_time_objective
                validate_exact_time_objective(path,saved,atlas,run_config,paths,expected)
            else:
                from decision_budget_contract import validate_exact_parent_objective
                validate_exact_parent_objective(path,saved,atlas,run_config,paths,expected)

    return load_policy(path)

def save_optimizer(path,net_sha,update,actor,critic,envs):
    save_torch(path,{'checkpoint_sha256':net_sha,'update':update,'actor_optimizer':actor.state_dict(),'critic_optimizer':critic.state_dict(),
                    'torch_rng_state':torch.get_rng_state(),'environment_rng_states':[env.get_rng_state() for env in envs]})

def ppo_evidence_suffix(config):
    """Materialize the prospective lossless format before hashing the recipe."""
    if config.get('phase')!='PPO':raise ValueError('Evidence format selection is PPO-only')
    formats={'gzip3':'.pt.gz','lzma3':'.pt.xz'}
    selected=config.setdefault('evidence_format','gzip3')
    if selected not in formats:raise ValueError('Unknown lossless PPO evidence format')
    return formats[selected]


def validate_start_authorization(config,qualification,checkpoint_sha256):
    """A bounded learning probe is explicitly distinct from qualified training."""
    if qualification.get('checkpoint_sha256')!=checkpoint_sha256:
        raise ValueError('Starting-checkpoint authorization mismatch')
    purpose=config.get('purpose','qualified_training')
    if purpose=='development_learning_probe':
        if (qualification.get('qualified_for_PPO') is not False or
            qualification.get('development_probe_permitted') is not True or
            qualification.get('purpose')!=purpose or
            type(qualification.get('maximum_updates')) is not int or
            not 0<int(config['updates'])<=qualification['maximum_updates']<=32):
            raise ValueError('Explicit bounded development-probe receipt required')
        if not qualification.get('known_starting_failures'):
            raise ValueError('Development probe must retain known starting failures')
    elif purpose=='development_learning_experiment':
        if (qualification.get('qualified_for_PPO') is not False or
            qualification.get('development_experiment_permitted') is not True or
            qualification.get('purpose')!=purpose or
            type(qualification.get('maximum_updates')) is not int or
            not 0<int(config['updates'])<=qualification['maximum_updates']<=128 or
            not qualification.get('known_starting_failures')):
            raise ValueError('Explicit bounded128 development-experiment receipt required')
    elif purpose=='qualified_training':
        if qualification.get('qualified_for_PPO') is not True:
            raise ValueError('Exact starting checkpoint requires successful integrated baseline qualification')
    else:raise ValueError('Unknown PPO experiment purpose')
    return {'purpose':purpose,'starting_baseline_qualified':qualification.get('qualified_for_PPO') is True,
            'known_starting_failures':qualification.get('known_starting_failures'),
            'development_probe_permitted':purpose=='development_learning_probe',
            'development_experiment_permitted':purpose=='development_learning_experiment'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-config',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();config=json.loads(Path(args.run_config).read_text())
    if config.get('phase')!='PPO' or config.get('selection')!='fixed_final_update':raise ValueError('Explicit fixed PPO schedule/selection required')
    evidence_suffix=ppo_evidence_suffix(config)
    required={'seed','envs','horizon','updates','optimization','starting_checkpoint','baseline_qualification','development_cases','evaluation_updates'}
    if not required.issubset(config):raise ValueError('Incomplete prospective PPO run config')
    torch.set_num_threads(int(config.get('threads',1)));torch.manual_seed(int(config['seed']))
    atlas=Atlas(Path(config['project_root'])/config['atlas_path']);out=Path(args.out)
    start=bound_path(config['starting_checkpoint'],config['project_root']);net=checked_start(start,atlas,config)
    qualification=json.loads(bound_path(config['baseline_qualification'],config['project_root']).read_text())
    experiment_status=validate_start_authorization(config,qualification,sha256(start))
    # Metadata-only continuation receipt: inherited PPO is never a pre-PPO baseline.
    if config.get('initialization_role') == 'continued_original_image_PPO128_time':
        from physical_time_contract import validate_parent
        parent=load_torch(start);validate_parent(start,parent,config)
        ancestry={'checkpoint_sha256':sha256(start),'stage':parent['stage'],'update':parent['update']}
        if config['parent_PPO_provenance']!=ancestry:raise ValueError('Exact inherited original PPO128 ancestry required')
        experiment_status.update(parent_PPO_provenance=ancestry,initialization_role='continued_original_image_PPO128_time',
            physical_time_initialization_receipt_sha256=config['physical_time_initialization_receipt']['sha256'],decision_per_action=0.,
            declared_time_per_s=json.loads(bound_path(config['factory']['image_reward'],config['project_root']).read_text())['time_per_s'])
    elif config.get('initialization_role') == 'continued_image_PPO':
        parent = load_torch(start)
        ancestry = config['parent_PPO_provenance']
        if (ancestry != {'checkpoint_sha256': sha256(start), 'stage': parent['stage'], 'update': parent['update']}
                or parent['stage'] != 'fresh_on_policy_PPO' or parent['update'] != 128):
            raise ValueError('Exact inherited PPO128 provenance required')
        experiment_status['parent_PPO_provenance'] = ancestry
        experiment_status['initialization_role'] = 'continued_image_PPO'
        if config.get('objective_initialization_receipt'):
            experiment_status['objective_initialization_receipt_sha256']=config['objective_initialization_receipt']['sha256']
            experiment_status['decision_per_action']=-3/128
    elif config.get('initialization_role') is not None:
        raise ValueError('Unknown explicit initialization role')
    if config.get('reused_critic_calibration'):
        calibration=config['reused_critic_calibration']
        bound_path(calibration['receipt'],config['project_root'])
        experiment_status['reused_critic_calibration_decisions']=calibration['fresh_decisions_in_source_experiment']
        experiment_status['fresh_critic_calibration_decisions']=0
    binding=prepare_run(atlas,config,out);begin=time.perf_counter()
    if config.get('critic_warmup'):
        from image_critic_warmup import critic_warmup
        critic_warmup(net,atlas,config,out,make_env,collect)
        experiment_status['fresh_critic_calibration_decisions']=config['critic_warmup']['batches']*config['envs']*config['critic_warmup']['horizon']
    stage='development_probe_known_failed_start' if (experiment_status['development_probe_permitted'] or experiment_status['development_experiment_permitted']) else 'frozen_pre_PPO_baseline'
    if config.get('initialization_role') in ('continued_image_PPO','continued_original_image_PPO128_time'):stage='frozen_PPO_continuation_start'
    before=save_checkpoint(net,out/'starting-policy.pt',out,stage,0,{'source_starting_checkpoint_sha256':sha256(start),**experiment_status})
    with (out/'policy-0000.pt').open('xb') as stream:stream.write((out/'starting-policy.pt').read_bytes())
    actor=torch.optim.Adam(net.actor_parameters(),lr=config['optimization']['actor_lr'])
    critic=torch.optim.Adam(net.critic_parameters(),lr=config['optimization']['critic_lr'])
    envs=[make_env(atlas,config,config['seed']+i) for i in range(config['envs'])]
    if config.get('main_PPO_rng_control'):
        control=load_torch(bound_path(config['main_PPO_rng_control'],config['project_root']))
        torch.set_rng_state(control['torch_rng_state'])
    save_optimizer(out/('optimizer-0000'+evidence_suffix),before,0,actor,critic,envs)
    _write_json_new(out/'starting-development.json',evaluate(net,atlas,config,config['development_cases']))
    for update in range(1,config['updates']+1):
        t=time.perf_counter();rollout,episodes=collect(net,envs,config['horizon']);rollout['behavior_checkpoint_sha256']=before
        if update==1 and config.get('decision_first_rollout_control'):
            from decision_budget_contract import check_first_rollout
            try:
                guard=check_first_rollout(rollout,net,out,config,evidence_suffix)
            except Exception as error:
                save_torch(out/('failed-first-rollout'+evidence_suffix),rollout)
                _write_json_new(out/'first-rollout-guard-failure.json',{'error':repr(error),'main_PPO_optimizer_steps':0,'no_retry':True})
                raise
            _write_json_new(out/'matched-first-rollout.json',guard)
        if update==1 and config.get('time_first_rollout_control'):
            from physical_time_contract import check_first_rollout
            try:
                guard=check_first_rollout(rollout,net,out,config,evidence_suffix)
            except Exception as error:
                save_torch(out/('failed-first-rollout'+evidence_suffix),rollout)
                _write_json_new(out/'first-rollout-guard-failure.json',{'error':repr(error),'main_PPO_optimizer_steps':0,'no_retry':True})
                raise
            _write_json_new(out/'matched-first-rollout.json',guard)
        if update==1 and config.get('main_first_rollout_control'):
            control_path=bound_path(config['main_first_rollout_control'],config['project_root']);control_rollout=load_torch(control_path)
            fields=('observations','proposed_actions','executed_actions','old_logprobs','rewards','terminated','truncated','interventions','torch_rng_before_collection','torch_rng_after_collection')
            if config.get('first_rollout_match_values'):fields+=('values','next_values')
            for key in fields:
                if not torch.equal(rollout[key],control_rollout[key]):raise ValueError('Matched first rollout differs: '+key)
            for key in ('transition_receipts','initial_reset_receipts','environment_rng_before','environment_rng_after'):
                if json_sha(rollout[key])!=json_sha(control_rollout[key]):raise ValueError('Matched first rollout receipt differs: '+key)
            _write_json_new(out/'matched-first-rollout.json',{'fresh_decisions':rollout['proposed_actions'].numel(),'all_actor_observation_action_reward_done_and_RNG_fields_bit_identical':True,
                'all_capture_reset_receipts_identical':True,'control_rollout_sha256':sha256(control_path),'critic_values_intentionally_excluded':not config.get('first_rollout_match_values',False)})
        collected_at=time.perf_counter()
        rollout_path=out/(f'rollout-{update:04d}'+evidence_suffix)
        save_torch(rollout_path,rollout)
        serialized_at=time.perf_counter()
        metrics=ppo_update(net,actor,critic,rollout,config['optimization'])
        optimized_at=time.perf_counter()
        after=save_checkpoint(net,out/f'policy-{update:04d}.pt',out,'fresh_on_policy_PPO',update,experiment_status)
        if str(update) in config.get('matched_checkpoint_controls',{}):
            matched_path=bound_path(config['matched_checkpoint_controls'][str(update)],config['project_root'])
            matched=load_torch(matched_path)['model'];actual=net.state_dict()
            if set(actual)!=set(matched) or not all(torch.equal(actual[k],matched[k]) for k in actual):raise ValueError('Matched control model tensors differ')
            _write_json_new(out/f'matched-checkpoint-{update:04d}.json',{'update':update,'control_checkpoint_sha256':sha256(matched_path),'all_actor_and_critic_tensors_bit_identical':True})
        save_optimizer(out/(f'optimizer-{update:04d}'+evidence_suffix),after,update,actor,critic,envs)
        row=dict(metrics,update=update,behavior_checkpoint_sha256=before,checkpoint_sha256=after,terminated_episodes=len(episodes),
                 successful_training_episodes=sum(e['success'] for e in episodes),episodes=episodes,elapsed_s=time.perf_counter()-t,total_elapsed_s=time.perf_counter()-begin,
                 evidence_format=config['evidence_format'],rollout_evidence_file=rollout_path.name,rollout_lossless_bytes=rollout_path.stat().st_size,
                 collection_s=collected_at-t,rollout_serialization_s=serialized_at-collected_at,optimization_s=optimized_at-serialized_at,**experiment_status)
        if config['evidence_format']=='gzip3':row['rollout_lossless_gzip_bytes']=row['rollout_lossless_bytes']
        _write_json_new(out/f'update-{update:04d}.json',row);before=after
        print(json.dumps({key:row[key] for key in ('update','fresh_samples','actor_parameter_l2_delta','terminated_episodes','successful_training_episodes','elapsed_s')}),flush=True)
        if update in config['evaluation_updates']:
            _write_json_new(out/f'development-{update:04d}.json',evaluate(net,atlas,config,config['development_cases']))
    _write_json_new(out/'summary.json',{'updates':config['updates'],'fresh_decisions':config['updates']*config['envs']*config['horizon'],
                    'starting_checkpoint_sha256':sha256(start),'final_checkpoint_sha256':before,'fixed_selected_update':config['updates'],
                    'backend':ImageApproximateMission.backend,'evidence_format':config['evidence_format'],
                    'native_qualified':False,'improvement_established':False,'wall_s':time.perf_counter()-begin,**experiment_status})

if __name__=='__main__':main()
