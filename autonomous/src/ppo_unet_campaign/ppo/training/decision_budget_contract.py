"""Exact-parent objective initialization and preoptimizer matched reward-offset guard."""
import copy,json
from pathlib import Path
import torch
from image_backend import sha256
from image_evidence import load_torch

PARENT_SHA='4ebb6fef35a8f8cfc88c530b10c069405d68a266fb6178ad7e34391cac177228'
BASE_REWARD_SHA='b5139097918b2bdfa5db65b698dd05f3a52304f51f022321657e83dac227f3c0'
COST=-3/128

def bound(record,root):
    path=(Path(root)/record['path']).resolve()
    if sha256(path)!=record['sha256']:raise ValueError('Bound evidence changed')
    return path

def exact(a,b):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b):
            raise ValueError('Tensor bits/shape/dtype differ')
    elif isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):raise ValueError('Dictionary schema differs')
        for k in a:exact(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        if type(a)!=type(b) or len(a)!=len(b):raise ValueError('Sequence differs')
        for x,y in zip(a,b):exact(x,y)
    elif type(a)!=type(b) or a!=b:raise ValueError('Scalar differs')

def validate_exact_parent_objective(path,saved,atlas,config,paths,expected):
    """Only original 4ebb PPO128 may add exactly the derived decision cost."""
    receipt=json.loads(bound(config['objective_initialization_receipt'],config['project_root']).read_text())
    if (sha256(path)!=PARENT_SHA or receipt['parent_checkpoint']['sha256']!=PARENT_SHA
        or saved['stage']!='fresh_on_policy_PPO' or saved['update']!=128
        or receipt['schema']!='exact-parent-decision-objective-initialization-v1'
        or receipt['only_allowed_added_field']!='decision_per_action' or receipt['decision_per_action']!=COST):
        raise ValueError('Only the exact declared PPO128 objective initialization is supported')
    basepath=bound(receipt['base_reward'],config['project_root']);newpath=bound(receipt['new_reward'],config['project_root'])
    if (sha256(basepath)!=BASE_REWARD_SHA or saved['image_reward_sha256']!=BASE_REWARD_SHA
        or sha256(newpath)!=expected['image_reward_sha256'] or newpath!=paths['image_reward']):
        raise ValueError('Reward binding differs')
    old=json.loads(basepath.read_text());new=json.loads(newpath.read_text())
    if 'decision_per_action' in old or new!={**old,'decision_per_action':COST}:raise ValueError('Undeclared reward change')
    if COST!=-abs(atlas.config['reward']['timeout'])/atlas.config['flight']['max_decisions']:raise ValueError('Budget derivation differs')
    factory=copy.deepcopy(config['factory']);factory['image_reward']=receipt['base_reward']
    exact(factory,receipt['base_factory'])
    for k,v in expected.items():
        if k!='image_reward_sha256':exact(saved.get(k),v)
    bound(receipt['parent_source_binding'],config['project_root'])

def check_first_rollout(rollout,net,out,config,suffix):
    """Called only before main optimizer1. No state/action/reward rewriting."""
    spec=config['decision_first_rollout_control'];root=config['project_root']
    if config.get('main_first_rollout_control'):raise ValueError('Conflicting reward-identity guard')
    if config['optimization']['gamma']!=1. or config['envs']!=16 or config['horizon']!=48:raise ValueError('Unexpected paired design')
    control_path=bound(spec['rollout'],root);c=load_torch(control_path)
    cp=load_torch(bound(spec['starting_policy'],root));exact(cp['model'],net.state_dict())
    own=load_torch(Path(out)/('optimizer-0000'+suffix));other=load_torch(bound(spec['optimizer0000'],root))
    if set(own)!=set(other):raise ValueError('Optimizer receipt schema differs')
    for k in own:
        if k!='checkpoint_sha256':exact(own[k],other[k])
    ownstart=Path(out)/'starting-policy.pt'
    if own['checkpoint_sha256']!=sha256(ownstart) or other['checkpoint_sha256']!=spec['starting_policy']['sha256']:
        raise ValueError('Initial optimizer checkpoint differs')
    if rollout['behavior_checkpoint_sha256']!=sha256(ownstart) or c['behavior_checkpoint_sha256']!=spec['starting_policy']['sha256']:
        raise ValueError('Behavior checkpoint differs')
    if set(c)!=set(rollout):raise ValueError('Rollout schema differs')
    for k in c:
        if k not in ('rewards','transition_receipts','behavior_checkpoint_sha256'):exact(c[k],rollout[k])
    if list(c['rewards'].shape)!=[48,16] or c['rewards'].dtype!=torch.float32:raise ValueError('Expected768 float32 rewards')
    expected=[]
    for t in range(48):
        row=[]
        for e in range(16):
            a=c['transition_receipts'][t][e];b=rollout['transition_receipts'][t][e]
            base=a['transition']['base_reward']
            if type(base) is not float or a['transition']['reward']!=base or a['transition']['decision_per_action']!=0.:
                raise ValueError('Control is not original base reward')
            target=base+COST
            altered=copy.deepcopy(a);altered['transition']['reward']=target;altered['transition']['decision_per_action']=COST
            exact(altered,b)
            if torch.tensor(base,dtype=torch.float32)!=c['rewards'][t,e]:raise ValueError('Control reward float32 construction differs')
            row.append(target)
        expected.append(row)
    exact(torch.tensor(expected,dtype=torch.float32),rollout['rewards'])
    return {'passed':True,'fresh_decisions':768,'all_actor_critic_initial_tensors_and_Adam_RNG_exact':True,
            'all_observations_actions_values_nextvalues_physical_image_reset_RNG_exact':True,
            'base_float64_rewards_exact':True,'treatment_reward_equals_base_plus_declared_cost_before_float32':True,
            'decision_per_action':COST,'intentional_reward_difference':True,'before_main_optimizer1':True,
            'control_rollout_sha256':sha256(control_path),'guard_source_sha256':sha256(Path(__file__))}
