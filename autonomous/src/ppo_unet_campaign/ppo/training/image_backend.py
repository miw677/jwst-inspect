"""Capture-only actual-render cache and explicitly approximate training plant.

Condition selection stays in this backend. ImageTaskState and policies never
receive the provider, cache arrays, future outcomes, or condition identifiers.
"""
import copy,hashlib,json
from pathlib import Path
import numpy as np
from environment import ApproximateMission,shell_distance,CaptureAssessment
from image_environment import ImageTaskState

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def json_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def mask_sha(mask):return hashlib.sha256(np.asarray(mask,dtype=np.bool_).tobytes()).hexdigest()

class CachedCaptureSource:
    """One persistent rendered physical condition with immutable source binding."""
    def __init__(self,manifest_path,atlas,allow_synthetic=False,project_root=None):
        self.path=Path(manifest_path);self.manifest=json.loads(self.path.read_text());m=self.manifest
        self._verified=set();self._root=self.path.parent
        original=m
        if m.get('schema')=='campaign-composite-v2-cache-loader-v1':
            if project_root is None or not m.get('root_relative_paths'):raise ValueError('Explicit project root required for composite cache')
            self._root=Path(project_root);m=self._normalize_composite(m);self.manifest=m
        if m.get('schema')!='actual-rgb-depth-training-cache-v1':raise ValueError('Unknown render cache schema')
        if m.get('synthetic_fixture') and not allow_synthetic:raise ValueError('Synthetic source forbidden for training')
        if m['atlas_sha256']!=sha256(atlas.path/'atlas.npz'):raise ValueError('Cache geometry alignment mismatch')
        self.manifest_sha256=sha256(self.path);self.atlas=atlas
        # This list must include every assessor dependency and configuration,
        # original render manifest, and the aligned assessment archive.
        roles={entry['role'] for entry in m['bound_files']}
        if not {'assessment_archive','render_manifest','scorer_bundle'}.issubset(roles):raise ValueError('Incomplete source binding')
        for entry in m['bound_files']:self._verify(entry)
        archives=[entry for entry in m['bound_files'] if entry['role']=='assessment_archive']
        if len(archives)!=1:raise ValueError('Expected one assessment archive')
        with np.load(self._path(archives[0])) as data:self._data={k:np.array(data[k],copy=True) for k in data.files}
        for key,contract in original.get('array_contract',{}).items():
            arr=self._data[key]
            if list(arr.shape)!=contract['shape'] or str(arr.dtype)!=contract['dtype'] or hashlib.sha256(arr.tobytes(order='C')).hexdigest()!=contract['c_order_raw_bytes_sha256']:
                raise ValueError('Array contract mismatch: '+key)
        self.rows={int(row['view_id']):row for row in m['captures']}
        if set(self.rows)!=set(range(atlas.n_views)):raise ValueError('Incomplete per-view capture provenance')
        ids=self._data['view_ids'].astype(int).tolist()
        if len(ids)!=atlas.n_views or set(ids)!=set(self.rows):raise ValueError('Archive view IDs mismatch')
        self._index={view:index for index,view in enumerate(ids)}
        for key in ('geometric','accepted','uncertain','rejected','quality','reason_codes'):
            if self._data[key].shape!=(atlas.n_views,len(atlas.points)):raise ValueError('Sample alignment mismatch: '+key)
        for view in range(atlas.n_views):
            i=self._index[view];geo=self._data['geometric'][i]
            self._assessment(i).validate(geo)
            if np.any(geo&~atlas.external):raise ValueError('Interior sample in cached eligibility')

    def _path(self,entry):return (self._root/entry['path']).resolve()

    def _normalize_composite(self,m):
        """Consume feedback's existing composite receipt, without rewriting it."""
        if m.get('assessor_version')!='v2' or not m['condition_metadata'].get('internal_only'):raise ValueError('Unsupported assessment exposure contract')
        bound=[{**m['source_corpus_manifest'],'role':'render_manifest'},{**m['assessment_arrays'],'role':'assessment_archive'},
               {**m['assessment_report'],'role':'assessment_report'},
               {'path':str(self.path.resolve()),'sha256':sha256(self.path),'role':'scorer_bundle'}]
        roles={'base RGB structure prerequisite':'v1_source_sha256','central RGB and depth-support extension':'v2_source_sha256',
               'base thresholds':'v1_config_sha256','extension thresholds':'v2_config_sha256'}
        bindings={}
        for item in m['composite_scorer_dependencies']:
            if item['role'] not in roles:raise ValueError('Unknown scorer dependency')
            key=roles[item['role']];bindings[key]=item['sha256'];bound.append({**item,'role':key})
        if set(bindings)!=set(roles.values()):raise ValueError('Incomplete composite scorer')
        for entry in bound:self._verify(entry)
        corpus_path=self._path(m['source_corpus_manifest']);corpus=json.loads(corpus_path.read_text())
        expected={int(row['view_id']):row for row in m['source_frames']};captures=[]
        for frame in corpus['frames']:
            view=int(frame['view_id']);record=expected[view]
            if json_sha(frame)!=record['source_frame_sha256'] or json_sha({'position_m':frame['camera_position_m'],'rotation':frame['camera_rotation']})!=record['camera_pose_sha256']:
                raise ValueError('Source frame/pose hash mismatch')
            for kind in ('image','depth'):
                if frame[kind+'_sha256']!=record[kind+'_sha256']:raise ValueError('Source image/depth binding mismatch')
            captures.append({'view_id':view,'frame_id':str(view),'camera_position_m':frame['camera_position_m'],'camera_rotation':frame['camera_rotation'],
                             **{kind:{'path':str((corpus_path.parent/frame[kind]).resolve()),'sha256':frame[kind+'_sha256']} for kind in ('image','depth')}})
        return {'schema':'actual-rgb-depth-training-cache-v1','atlas_sha256':m['atlas']['sha256'],'assessment_version':'composite-v2',
                'assessment_bindings':bindings,'bound_files':bound,'captures':captures,'readiness':copy.deepcopy(m['readiness'])}
    def _verify(self,entry):
        path=self._path(entry);key=(str(path),entry['sha256'])
        if key not in self._verified:
            if sha256(path)!=entry['sha256']:raise ValueError('Bound source hash mismatch: '+str(path))
            self._verified.add(key)
        return path
    def _assessment(self,i):
        return CaptureAssessment(*(self._data[k][i].copy() for k in ('accepted','uncertain','rejected','quality','reason_codes')),
                                 diagnostics={'source':'synthetic_api_fixture' if self.manifest.get('synthetic_fixture') else 'cached_actual_rgb_depth','native_mission_evidence':False})
    def capture(self,view,t_s,episode_id,capture_index):
        row=self.rows[int(view)];self._verify(row['image']);self._verify(row['depth']);i=self._index[int(view)]
        geo=self._data['geometric'][i].copy();assessment=self._assessment(i)
        provenance={'source':'cached_render_training','image_sha256':row['image']['sha256'],'depth_sha256':row['depth']['sha256'],
                    'frame_id':f'{episode_id}:{capture_index}:{view}','mission_time_s':float(t_s),
                    'camera_position_m':copy.deepcopy(row['camera_position_m']),'camera_rotation':copy.deepcopy(row['camera_rotation']),
                    'assessment_version':self.manifest['assessment_version'],'cache_manifest_sha256':self.manifest_sha256,
                    'assessment_archive_sha256':next(x['sha256'] for x in self.manifest['bound_files'] if x['role']=='assessment_archive'),
                    'source_frame_id':row['frame_id'],'source_view_id':int(view),'sample_mask_sha256':{k:mask_sha(self._data[k][i]) for k in ('geometric','accepted','uncertain','rejected')}}
        if self.manifest.get('synthetic_fixture'):provenance['synthetic_api_fixture']=True
        return geo,assessment,provenance

class ImageApproximateMission:
    backend='cached_actual_rgb_depth_macro_approximation_NOT_native_physics'
    def __init__(self,atlas,sources,image_config,macro_timing,image_reward,seed=0,training=True):
        if not sources:raise ValueError('Actual rendered assessment sources required')
        required={'calibration_sha256','travel_settle_s','capture_pointing_total_s','capture_stable_total_s','position_epsilon_m','aim_epsilon_rad'}
        if not required.issubset(macro_timing):raise ValueError('Explicit calibrated macro timing required')
        if not all(np.isfinite(macro_timing[k]) and macro_timing[k]>=0 for k in required-{'calibration_sha256'}):raise ValueError('Invalid timing')
        if macro_timing['capture_stable_total_s']<atlas.config['flight']['capture_dwell_s'] or macro_timing['capture_pointing_total_s']<=macro_timing['capture_stable_total_s']:
            raise ValueError('Pointing must cost time and stable dwell cannot be shortened')
        required_reward={'unique_accepted','completed_accepted_component'}
        if not required_reward.issubset(image_reward) or set(image_reward)-required_reward-{'time_per_s','decision_per_action'}:raise ValueError('Explicit accepted-evidence reward required; only time_per_s and explicit decision_per_action are supported')
        if not all(np.isfinite(v) for v in image_reward.values()):raise ValueError('Invalid image reward')
        if 'time_per_s' in image_reward and image_reward['time_per_s']>0:raise ValueError('Elapsed time cannot receive positive reward')
        self.atlas=atlas;self._sources=tuple(sources);self.image_config=copy.deepcopy(image_config);self.timing=copy.deepcopy(macro_timing)
        if 'decision_per_action' in image_reward and image_reward['decision_per_action']!=-abs(atlas.config['reward']['timeout'])/atlas.config['flight']['max_decisions']:
            raise ValueError('Decision cost must equal the declared timeout/max_decisions convention')
        self.image_reward=copy.deepcopy(image_reward);self.training=training;self.rng=np.random.default_rng(seed)
        self._geometry_reset=ApproximateMission(atlas,seed,training);self._episode=-1;self.reset()

    def reset(self,nominal=None,home=None,initial_known_fraction=None,source_index=None,initial_aim_view=None,initial_coverage=None):
        # Source index is an evaluation control, never a policy observation.
        self._geometry_reset.reset(nominal,home,initial_known_fraction);g=self._geometry_reset.state
        initial=g.seen if initial_coverage is None else np.asarray(initial_coverage)
        if initial.shape!=g.seen.shape or initial.dtype!=np.bool_ or np.any(initial&~self.atlas.external):raise ValueError('Invalid explicit initial geometric prior')
        self.state=ImageTaskState(self.atlas,g.home,initial,image_config=self.image_config)
        index=int(self.rng.integers(len(self._sources))) if source_index is None else int(source_index)
        if not 0<=index<len(self._sources):raise ValueError('Unknown source index')
        self._source=self._sources[index];self._episode+=1
        self._source_index=index
        self._pointing_view=initial_aim_view;self._settled_position=g.home.copy()
        self._orientation_ready=initial_aim_view is not None
        self.reset_receipt={'episode_id':self._episode,'source_manifest_sha256':self._source.manifest_sha256,
                            'initial_geometric_mask_sha256':mask_sha(self.state.initial_seen),'initial_accepted_mask_sha256':mask_sha(self.state.initial_accepted_seen),
                            'home_m':self.state.home.tolist(),'initial_aim_view':initial_aim_view,'backend':self.backend,
                            'source_identity_is_audit_only_not_observation':True}
        return self.state.observation()

    def get_rng_state(self):
        """Snapshot reset randomness; caller separately retains Torch sampling RNG."""
        return copy.deepcopy({'condition_rng':self.rng.bit_generator.state,'scenario_rng':self._geometry_reset.rng.bit_generator.state,'episode':self._episode})

    def set_rng_state(self,state):
        """Restore before reset, not a substitute for restoring a partial mission."""
        if set(state)!={'condition_rng','scenario_rng','episode'}:raise ValueError('Unknown environment RNG snapshot')
        self.rng.bit_generator.state=copy.deepcopy(state['condition_rng']);self._geometry_reset.rng.bit_generator.state=copy.deepcopy(state['scenario_rng']);self._episode=int(state['episode'])

    def _same_aim(self,left,right):
        if left is None:return False
        a=self.atlas;u=a.aims[left]-a.positions[left];v=a.aims[right]-a.positions[right]
        angle=np.arccos(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1))
        return bool(angle<=self.timing['aim_epsilon_rad'])

    def step(self,proposal):
        s=self.state;a=self.atlas;r=s.config['reward'];tm=self.timing
        if s.terminated or s.truncated:raise RuntimeError('Reset completed mission before stepping')
        if int(proposal)!=proposal or not 0<=proposal<s.n_actions:raise ValueError('Unknown action')
        proposal=int(proposal);start=s.t_s;before=s.coverage();accepted_before=s.accepted_coverage();receipt=None;intervention=None
        if proposal<a.n_views:
            moved=np.linalg.norm(s.position-a.positions[proposal])>tm['position_epsilon_m']
            distance=shell_distance(s.position,a.positions[proposal],a.center,a.radius) if moved else 0.
            dt=distance/s.config['flight']['cruise_mps']+(tm['travel_settle_s'] if moved else 0.)
            ready=(not moved and self._orientation_ready and self._same_aim(self._pointing_view,proposal))
            s.sync(a.positions[proposal],np.zeros(3),s.t_s+dt);s.arrive(proposal)
            if ready:s.sync_capture_readiness(proposal,0.,0.)
            self._orientation_ready=ready
        elif proposal==s.capture_action:
            stable=self._orientation_ready and s.last_view>=0 and self._same_aim(self._pointing_view,s.last_view)
            s.t_s+=tm['capture_stable_total_s'] if stable else tm['capture_pointing_total_s']
            if s.last_view<0:intervention='capture attempted before candidate arrival; no image or area credited'
            else:
                s.sync_capture_readiness(s.last_view,0.,0.)  # Explicit approximate settled plant, not native measurement.
                geo,assessment,provenance=self._source.capture(s.last_view,s.t_s,self._episode,len(s.feedback_history))
                receipt=s.capture_feedback(geo,assessment,provenance);self._pointing_view=s.last_view;self._orientation_ready=True
        else:
            moved=np.linalg.norm(s.position-s.home)>tm['position_epsilon_m']
            distance=shell_distance(s.position,s.home,a.center,a.radius) if moved else 0.
            dt=distance/s.config['flight']['cruise_mps']+(tm['travel_settle_s'] if moved else 0.)
            s.sync(s.home,np.zeros(3),s.t_s+dt);s.finish_return()
        s.decisions+=1;after=s.coverage();accepted_after=s.accepted_coverage()
        geo_gain=np.minimum(after,a.targets).sum()-np.minimum(before,a.targets).sum()
        image_gain=np.minimum(accepted_after,s.accepted_targets).sum()-np.minimum(accepted_before,s.accepted_targets).sum()
        reward=r['unique_coverage']*geo_gain+r['completed_component']*((before<a.targets)&(after>=a.targets)).sum()+self.image_reward.get('time_per_s',r['time_per_s'])*(s.t_s-start)
        reward+=self.image_reward['unique_accepted']*image_gain+self.image_reward['completed_accepted_component']*((accepted_before<s.accepted_targets)&(accepted_after>=s.accepted_targets)).sum()
        if proposal==s.capture_action and (receipt is None or receipt['new_accepted_samples']+receipt['geometric']['new_samples']==0):reward+=r['empty_capture']
        if s.terminated:reward+=r['successful_return'] if s.success else r['incomplete_return']
        if not s.terminated and (s.t_s>=s.config['flight']['max_time_s'] or s.decisions>=s.config['flight']['max_decisions']):
            s.truncated=True;s.reason='mission_budget';reward+=r['timeout']
        base_reward=float(reward);decision_cost=float(self.image_reward.get('decision_per_action',0.))
        reward=base_reward+decision_cost
        info={'t_s':start,'end_t_s':s.t_s,'proposed_action':proposal,'executed_action':proposal,'intervention_reason':intervention,
              'reward':float(reward),'base_reward':base_reward,'decision_per_action':decision_cost,'coverage_fraction':after.tolist(),'accepted_coverage_fraction':accepted_after.tolist(),
              'orientation_ready':s.orientation_ready,'capture_readiness':copy.deepcopy(s.last_readiness),'assessment_receipt':receipt,'assessment_receipt_sha256':None if receipt is None else json_sha(receipt),'backend':self.backend}
        s.history.append(info)
        return s.observation(),float(reward),s.terminated,s.truncated,info
