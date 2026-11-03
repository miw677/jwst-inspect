"""One exact original PPO128 parent, no decision cost, one physical-time coefficient change."""
import copy,json,math,sys
from pathlib import Path
import torch
from image_backend import sha256
from image_evidence import load_torch
from decision_budget_contract import bound,exact
PARENT_SHA='4ebb6fef35a8f8cfc88c530b10c069405d68a266fb6178ad7e34391cac177228'
BASE_REWARD_SHA='b5139097918b2bdfa5db65b698dd05f3a52304f51f022321657e83dac227f3c0'
CONTROL_TIME=-.0004;TREATMENT_TIME=-.0012;COST=0.
def validate_parent(path,saved,config):
 r=json.loads(bound(config['physical_time_initialization_receipt'],config['project_root']).read_text())
 if (sha256(path)!=PARENT_SHA or saved['stage']!='fresh_on_policy_PPO' or saved['update']!=128 or
     r['schema']!='exact-original-PPO128-time-coefficient-initialization-v1' or r['parent_checkpoint']['sha256']!=PARENT_SHA):
  raise ValueError('Only exact original declared PPO128 parent supported')
 bound(r['parent_checkpoint'],config['project_root'])
 source_path=bound(r['parent_source_manifest'],config['project_root']);source=json.loads(source_path.read_text())
 if saved['source_hashes']!=source['source_hashes']:raise ValueError('Parent inference/source binding differs')
 for name,digest in source['source_hashes'].items():
  if sha256(source_path.parent/name)!=digest:raise ValueError('Original parent source changed')
 bound(r['parent_run_config'],config['project_root']);bound(r['parent_training_binding'],config['project_root'])
 return r
def validate_exact_time_objective(path,saved,atlas,config,paths,expected):
 r=validate_parent(path,saved,config);oldpath=bound(r['base_reward'],config['project_root']);newpath=bound(r['treatment_reward'],config['project_root'])
 old=json.loads(oldpath.read_text());new=json.loads(newpath.read_text())
 if (sha256(oldpath)!=BASE_REWARD_SHA or saved['image_reward_sha256']!=BASE_REWARD_SHA or
     old.get('time_per_s')!=CONTROL_TIME or 'decision_per_action' in old or new!={**old,'time_per_s':TREATMENT_TIME} or
     sha256(newpath)!=expected['image_reward_sha256'] or newpath!=paths['image_reward']):raise ValueError('Undeclared time/reward modification')
 factory=copy.deepcopy(config['factory']);factory['image_reward']=r['base_reward'];exact(factory,r['base_factory'])
 for key,value in expected.items():
  if key!='image_reward_sha256':exact(saved.get(key),value)
def roundoff_bound(base,dt):
 """64 binary64 eps times absolute arithmetic scale; reward arithmetic ONLY."""
 return 64*sys.float_info.epsilon*(1+abs(base)+abs(dt*CONTROL_TIME)+abs(dt*TREATMENT_TIME))
def check_first_rollout(rollout,net,out,config,suffix):
 spec=config['time_first_rollout_control'];root=config['project_root']
 if config.get('decision_first_rollout_control') or config.get('main_first_rollout_control'):raise ValueError('Conflicting first-rollout guard')
 if config['optimization']['gamma']!=1. or config['optimization']['gae_lambda']!=.95 or config['envs']!=16 or config['horizon']!=48:raise ValueError('Unexpected fixed paired design')
 c=load_torch(bound(spec['rollout'],root));cp=load_torch(bound(spec['starting_policy'],root));exact(cp['model'],net.state_dict())
 cc=json.loads(bound(spec['run_config'],root).read_text());cr=json.loads(bound(cc['factory']['image_reward'],root).read_text());tr=json.loads(bound(config['factory']['image_reward'],root).read_text())
 if cr.get('time_per_s')!=CONTROL_TIME or 'decision_per_action' in cr or tr!={**cr,'time_per_s':TREATMENT_TIME}:raise ValueError('Time-only coefficients differ')
 own=load_torch(Path(out)/('optimizer-0000'+suffix));other=load_torch(bound(spec['optimizer0000'],root));exact(set(own),set(other))
 for key in own:
  if key!='checkpoint_sha256':exact(own[key],other[key])
 ownstart=Path(out)/'starting-policy.pt'
 if own['checkpoint_sha256']!=sha256(ownstart) or other['checkpoint_sha256']!=spec['starting_policy']['sha256']:raise ValueError('Initial optimizer checkpoint differs')
 if rollout['behavior_checkpoint_sha256']!=sha256(ownstart) or c['behavior_checkpoint_sha256']!=spec['starting_policy']['sha256']:raise ValueError('Behavior checkpoint differs')
 if set(c)!=set(rollout):raise ValueError('Rollout schema differs')
 for key in c:
  if key not in ('rewards','transition_receipts','behavior_checkpoint_sha256'):exact(c[key],rollout[key])
 if list(c['rewards'].shape)!=[48,16] or c['rewards'].dtype!=torch.float32:raise ValueError('Expected768 float32 rewards')
 control_rewards=[];treatment_rewards=[];max_error=0.;max_bound=0.
 for t in range(48):
  ca=[];ta=[]
  for e in range(16):
   a=c['transition_receipts'][t][e];b=rollout['transition_receipts'][t][e];x=a['transition'];y=b['transition'];dt=x['end_t_s']-x['t_s']
   if type(x['base_reward']) is not float or type(y['base_reward']) is not float or not all(math.isfinite(v) for v in (dt,x['base_reward'],y['base_reward'])) or dt<0:raise ValueError('Invalid raw reward/time')
   if x['decision_per_action']!=COST or y['decision_per_action']!=COST or x['reward']!=x['base_reward']+COST or y['reward']!=y['base_reward']+COST:raise ValueError('Decision cost/base construction differs')
   target=x['base_reward']+(TREATMENT_TIME-CONTROL_TIME)*dt;error=abs(y['base_reward']-target);limit=roundoff_bound(x['base_reward'],dt)
   if (dt==0 and y['base_reward']!=x['base_reward']) or error>limit:raise ValueError('Time-only raw reward delta differs')
   altered=copy.deepcopy(a);altered['transition']['base_reward']=y['base_reward'];altered['transition']['reward']=y['reward'];exact(altered,b)
   ca.append(x['reward']);ta.append(y['reward']);max_error=max(max_error,error);max_bound=max(max_bound,limit)
  control_rewards.append(ca);treatment_rewards.append(ta)
 exact(torch.tensor(control_rewards,dtype=torch.float32),c['rewards']);exact(torch.tensor(treatment_rewards,dtype=torch.float32),rollout['rewards'])
 return {'passed':True,'fresh_decisions':768,'before_main_optimizer1':True,'all_initial_actor_critic_Adam_RNG_and_physical_image_reset_data_exact':True,
  'intentional_raw_reward_delta':'(−.0012−(−.0004))*actual_dt; zero decision cost in both arms','raw_reward_roundoff_formula':'64*binary64_epsilon*(1+abs(control_base)+abs(dt*control_time)+abs(dt*treatment_time))',
  'maximum_observed_roundoff':max_error,'maximum_bound':max_bound,'float32_rewards_exact_from_actual_raw_rewards':True,'coverage_predicates_unchanged':True,'guard_source_sha256':sha256(Path(__file__))}
