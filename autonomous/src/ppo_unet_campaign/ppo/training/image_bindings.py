"""Immutable image-experiment source/checkpoint receipts. No implicit task freeze."""
import json
from pathlib import Path
import numpy as np
import torch
from image_backend import sha256
from image_environment import ImageTaskState,IMAGE_OBSERVATION_VERSION

ASSESSMENT_KEYS={'v1_source_sha256','v1_config_sha256','v2_source_sha256','v2_config_sha256'}
SOURCE_NAMES=('environment.py','geometry.py','policy.py','image_environment.py','image_policy.py','image_backend.py','image_bindings.py','image_ablation.py','image_evidence.py')

def _write_json_new(path,value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as stream:json.dump(value,stream,indent=2,allow_nan=False)

def validate_public_prior(atlas,image_config,public_prior_path=None):
    """Validate the shared prediction artifact; it never supplies ledger credit."""
    if image_config['prior_kind']=='upper_bound_only':
        if public_prior_path is not None:raise ValueError('Upper-bound prior must not bind a nominal artifact')
        return None
    if image_config['prior_kind']!='declared_nominal_estimate':raise ValueError('Unknown prior kind')
    if public_prior_path is None:raise ValueError('Declared nominal prior requires its bound public artifact')
    path=Path(public_prior_path);digest=sha256(path)
    if digest!=image_config['prior_sha256']:raise ValueError('Public prior hash differs from image config')
    prior=json.loads(path.read_text())
    if prior.get('schema')!='nominal-public-image-planning-prior-v1':raise ValueError('Unknown public prior schema')
    if prior.get('source_condition')!='fixed_2k' or prior.get('completed') is not True:raise ValueError('Public prior requires completed nominal fixed_2k evidence')
    if prior.get('planning_only') is not True or prior.get('supplies_ledger_credit') is not False or prior.get('uses_other_conditions') is not False:
        raise ValueError('Public prior must be shared nominal planning evidence only')
    if prior.get('component_ids')!=list(atlas.component_ids):raise ValueError('Public prior component order mismatch')
    ids=prior.get('view_ids')
    if not isinstance(ids,list) or any(type(v) is not int for v in ids) or ids!=list(range(atlas.n_views)):
        raise ValueError('Public prior view order mismatch')
    matrix=np.asarray(prior['predicted_acceptance_fraction'],dtype=np.float64)
    copied=np.asarray(image_config['unobserved_quality_prior'],dtype=np.float64)
    if matrix.shape!=(atlas.n_views,atlas.n_groups) or not np.isfinite(matrix).all() or np.any((matrix<0)|(matrix>1)) or not np.array_equal(matrix,copied):
        raise ValueError('Public prior matrix differs from image config')
    hashes=prior.get('source_hashes',{})
    if hashes.get('atlas_sha256')!=sha256(atlas.path/'atlas.npz') or hashes.get('atlas_config_sha256')!=sha256(atlas.path/'config.json'):
        raise ValueError('Public prior was built for another atlas/config')
    return digest


def freeze_experiment(out,atlas,image_config_path,macro_timing_path,image_reward_path,sources,assessment_files,extra_source_files=(),run_config=None,public_prior_path=None):
    """Called only after root freezes targets; never choose or default them here."""
    if set(assessment_files)!=ASSESSMENT_KEYS:raise ValueError('Both assessor versions and configs must be bound')
    if not sources:raise ValueError('Explicit training-source manifests required')
    expected_assessment={key:sha256(path) for key,path in assessment_files.items()}
    for source in sources:
        declared=source.manifest.get('assessment_bindings')
        if declared is not None and declared!=expected_assessment:raise ValueError('Cache assessor differs from frozen experiment assessor')
    image_path=Path(image_config_path);image_config=json.loads(image_path.read_text());ImageTaskState(atlas,image_config=image_config)
    prior_digest=validate_public_prior(atlas,image_config,public_prior_path)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);snapshot=out/'executed-source';snapshot.mkdir()
    task=Path(__file__).resolve().parent
    files=[task/name for name in SOURCE_NAMES]+[task.parent/'contracts.py']+list(map(Path,extra_source_files))
    if len({f.name for f in files})!=len(files):raise ValueError('Ambiguous source snapshot names')
    for source in files:
        with (snapshot/source.name).open('xb') as stream:stream.write(source.read_bytes())
    bindings={'schema':'image-experiment-binding-v1','observation_version':IMAGE_OBSERVATION_VERSION,
              'atlas_sha256':sha256(atlas.path/'atlas.npz'),'config_sha256':sha256(atlas.path/'config.json'),
              'image_config_sha256':sha256(image_path),'macro_timing_sha256':sha256(macro_timing_path),'image_reward_sha256':sha256(image_reward_path),
              'assessment_bindings':expected_assessment,
              'public_prior_sha256':prior_digest,
              'training_sources':[{'manifest_sha256':source.manifest_sha256,'path':str(source.path.resolve())} for source in sources],
              'source_hashes':{f.name:sha256(snapshot/f.name) for f in files},
              'source_interpretation':'Cached actual RGB/depth capture outcomes only; not native mission evidence'}
    for name,path in [('image-config.json',image_path),('macro-timing.json',macro_timing_path),('image-reward.json',image_reward_path)]:
        with (out/name).open('xb') as stream:stream.write(Path(path).read_bytes())
    if prior_digest is not None:
        with (out/'public-prior.json').open('xb') as stream:stream.write(Path(public_prior_path).read_bytes())
        bindings['public_prior']={'source_path':str(Path(public_prior_path).resolve()),'snapshot_path':'public-prior.json','sha256':prior_digest}
    if run_config is not None:
        _write_json_new(out/'run-config.json',run_config);bindings['run_config_sha256']=sha256(out/'run-config.json')
    _write_json_new(out/'binding.json',bindings)
    return bindings

def save_checkpoint(net,path,experiment_dir,stage,update,extra=None):
    experiment_dir=Path(experiment_dir);binding_path=experiment_dir/'binding.json';b=json.loads(binding_path.read_text())
    if b['observation_version']!=net.observation_version:raise ValueError('Observation schema mismatch')
    for name,digest in b['source_hashes'].items():
        if sha256(experiment_dir/'executed-source'/name)!=digest:raise ValueError('Executed source snapshot changed')
    for name,key in [('image-config.json','image_config_sha256'),('macro-timing.json','macro_timing_sha256'),('image-reward.json','image_reward_sha256')]:
        if sha256(experiment_dir/name)!=b[key]:raise ValueError('Frozen input changed')
    if b.get('public_prior_sha256') is not None and sha256(experiment_dir/'public-prior.json')!=b['public_prior_sha256']:
        raise ValueError('Frozen public prior changed')
    if 'run_config_sha256' in b and sha256(experiment_dir/'run-config.json')!=b['run_config_sha256']:raise ValueError('Prospective run recipe changed')
    saved={**b,'binding_sha256':sha256(binding_path),'architecture':net.architecture(),
           'model':{key:value.detach().cpu().clone() for key,value in net.state_dict().items()},'stage':stage,'update':int(update)}
    if extra:
        if set(extra)&set(saved):raise ValueError('Metadata cannot replace frozen binding fields')
        saved.update(extra)
    with Path(path).open('xb') as stream:torch.save(saved,stream)
    return sha256(path)
