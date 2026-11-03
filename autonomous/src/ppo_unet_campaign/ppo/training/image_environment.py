"""Image-aware task scaffold. Explicit target/config required; no default success task.

Only measured capture assessments enter the accepted ledger. The state has no
reference to a condition-specific render cache or unvisited actual quality.
"""
import copy
import numpy as np
from environment import TaskState as GeometryTaskState, shell_distances

IMAGE_OBSERVATION_VERSION='full-jwst-measured-image-state-v3'

class ImageTaskState(GeometryTaskState):
    def __init__(self,atlas,home=None,initial_coverage=None,initial_accepted_coverage=None,image_config=None):
        image_config=atlas.config.get('image_task') if image_config is None else image_config
        if image_config is None:raise ValueError('Image task targets/config have not been frozen')
        required={'schema','observation_version','accepted_targets','prior_kind','prior_sha256','unobserved_quality_prior','uncertain_retry_fraction','max_consecutive_no_new_captures','capture_readiness'}
        if not required.issubset(image_config):raise ValueError('Missing explicit image task settings: '+str(sorted(required-set(image_config))))
        if image_config['schema']!='jwst-image-task-v1' or image_config['observation_version']!=IMAGE_OBSERVATION_VERSION:
            raise ValueError('Unsupported image task schema')
        self.area_arithmetic=image_config.get('area_arithmetic','normalized_weight_dot_legacy')
        if self.area_arithmetic not in ('normalized_weight_dot_legacy','raw_area_then_divide_v1'):
            raise ValueError('Unknown area arithmetic mode')
        self._raw_group_weights=None
        if self.area_arithmetic=='raw_area_then_divide_v1':
            self._raw_group_weights=np.stack([np.where(atlas.sample_groups==g,atlas.sample_weights,0.) for g in range(atlas.n_groups)])
        if set(image_config['accepted_targets'])!=set(atlas.component_ids):raise ValueError('Explicit accepted target required for every component')
        targets=np.array([image_config['accepted_targets'][name] for name in atlas.component_ids],float)
        if not np.isfinite(targets).all() or np.any((targets<=0)|(targets>1)):raise ValueError('Accepted targets must be in(0,1]')
        prior=np.asarray(image_config['unobserved_quality_prior'],float)
        if prior.shape==(atlas.n_groups,):prior=np.tile(prior,(atlas.n_views,1))
        if prior.shape!=(atlas.n_views,atlas.n_groups) or not np.isfinite(prior).all() or np.any((prior<0)|(prior>1)):
            raise ValueError('Prior must be explicit per-component or per-view/component rates in[0,1]')
        kind=image_config['prior_kind']
        if kind not in ('upper_bound_only','declared_nominal_estimate'):raise ValueError('Unrecognized public quality prior')
        if kind=='upper_bound_only' and (not np.all(prior==1) or image_config['prior_sha256'] is not None):
            raise ValueError('Unknown quality uses only a declared upper bound, not an implicit forecast')
        if kind=='declared_nominal_estimate':
            digest=image_config['prior_sha256']
            if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Nominal prior requires a separately bound source hash')
        retry=float(image_config['uncertain_retry_fraction'])
        if not np.isfinite(retry) or not 0<=retry<=1:raise ValueError('Explicit uncertain retry fraction must be in[0,1]')
        limit=image_config['max_consecutive_no_new_captures']
        if isinstance(limit,bool) or not isinstance(limit,int) or limit<1:raise ValueError('Explicit positive integer no-new-evidence retry limit required')
        readiness=image_config['capture_readiness']
        if set(readiness)!={'position_tolerance_m','speed_tolerance_mps','pointing_tolerance_rad','angular_speed_tolerance_rad_s'} or not all(np.isfinite(v) and v>0 for v in readiness.values()):
            raise ValueError('Explicit positive physical capture-readiness tolerances required')
        super().__init__(atlas,home,initial_coverage,initial_accepted_coverage)
        self.image_config=copy.deepcopy(image_config);self.accepted_targets=targets;self.public_quality_prior=prior.copy()
        self.image_observation_version=IMAGE_OBSERVATION_VERSION
        self.observation_version=IMAGE_OBSERVATION_VERSION
        self.measured_accepted_by_view={};self.measured_uncertain_by_view={}
        self.consecutive_no_new_captures=np.zeros(atlas.n_views,np.int64)
        self.orientation_ready=False
        self.last_readiness=None

    @property
    def image_global_dim(self):return 8*self.atlas.n_groups+22
    @property
    def image_view_dim(self):return 4*self.atlas.n_groups+15
    @property
    def image_observation_dim(self):return self.image_global_dim+self.atlas.n_views*self.image_view_dim
    @property
    def global_dim(self):return self.image_global_dim
    @property
    def view_dim(self):return self.image_view_dim
    @property
    def observation_dim(self):return self.image_observation_dim

    def coverage(self):
        if self.area_arithmetic=='normalized_weight_dot_legacy':return super().coverage()
        return (self._raw_group_weights@self.seen)/self.atlas.denominators

    def accepted_coverage(self):
        if self.area_arithmetic=='normalized_weight_dot_legacy':return super().accepted_coverage()
        return (self._raw_group_weights@self.accepted_seen)/self.atlas.denominators

    def sync(self,position,velocity,t_s):
        super().sync(position,velocity,t_s);self.orientation_ready=False;self.last_readiness=None

    def arrive(self,view):
        super().arrive(view);self.orientation_ready=False;self.last_readiness=None

    def sync_capture_readiness(self,target_view_id,pointing_error_rad,angular_speed_rad_s):
        """Native supplies recorded actual pointing error/angular speed at sync time.

        Position and speed derive from the already-synced physical state. Target
        identity must match the selected arrival. This method grants no coverage
        and does not prove the required dwell interval by itself.
        """
        if int(target_view_id)!=target_view_id or not 0<=target_view_id<self.atlas.n_views:raise ValueError('Unknown readiness target')
        if not np.isfinite(pointing_error_rad) or not 0<=pointing_error_rad<=np.pi or not np.isfinite(angular_speed_rad_s) or angular_speed_rad_s<0:
            raise ValueError('Invalid measured pointing or angular speed')
        target=int(target_view_id);r=self.image_config['capture_readiness']
        position_error=float(np.linalg.norm(self.position-self.atlas.positions[target]));speed=float(np.linalg.norm(self.velocity))
        ready=target==self.last_view and position_error<=r['position_tolerance_m'] and speed<=r['speed_tolerance_mps'] and pointing_error_rad<=r['pointing_tolerance_rad'] and angular_speed_rad_s<=r['angular_speed_tolerance_rad_s']
        self.orientation_ready=bool(ready)
        self.last_readiness={'target_view_id':target,'pointing_error_rad':float(pointing_error_rad),'angular_speed_rad_s':float(angular_speed_rad_s),
                             'position_error_m':position_error,'speed_mps':speed,'t_s':self.t_s,'qualified_instantaneous':bool(ready)}
        return copy.deepcopy(self.last_readiness)

    def image_opportunities(self):
        """Return known geometric upper bounds and declared/history predictions.

        Unvisited actual acceptance is unavailable. For visited views, previously
        an explicit uncertain retry factor replaces the nominal prior. Previously
        accepted samples are already in the union and contribute zero remaining
        gain. Rejected samples are not predicted to improve under
        unchanged viewing conditions, but their actions remain legal.
        """
        a=self.atlas;eligible=a.visibility&~self.accepted_seen
        for view,mask in self.observed_view_masks.items():eligible[view]=mask&~self.accepted_seen
        potential=eligible@a.group_weights.T
        expected=potential*self.public_quality_prior
        retry=self.image_config['uncertain_retry_fraction']
        for view,accepted in self.measured_accepted_by_view.items():
            expected[view]=retry*((self.measured_uncertain_by_view[view]&~self.accepted_seen)@a.group_weights.T)
        return potential,expected

    def all_targets_met(self):
        return bool(np.all(self.coverage()>=self.atlas.targets) and np.all(self.accepted_coverage()>=self.accepted_targets))

    def capture_feedback(self,geometric_eligible,assessment,provenance):
        if not self.orientation_ready or self.last_readiness is None or self.last_readiness['t_s']!=self.t_s:
            raise ValueError('Feedback requires synchronized physical capture-readiness measurements')
        receipt=super().capture_feedback(geometric_eligible,assessment,provenance)
        self.measured_accepted_by_view[self.last_view]=assessment.accepted.copy()
        self.measured_uncertain_by_view[self.last_view]=assessment.uncertain.copy()
        new=receipt['new_accepted_samples']+receipt['geometric']['new_samples']
        self.consecutive_no_new_captures[self.last_view]=0 if new else self.consecutive_no_new_captures[self.last_view]+1
        receipt['consecutive_no_new_captures']=int(self.consecutive_no_new_captures[self.last_view])
        receipt['capture_readiness']=copy.deepcopy(self.last_readiness)
        receipt['geometry_only_policy_observation_unchanged_schema']=False
        receipt['image_observation_version']=IMAGE_OBSERVATION_VERSION
        return receipt

    def observation(self):
        # Base initialization never calls this before image fields exist.
        a=self.atlas;geo=self.coverage();accepted=self.accepted_coverage()
        gd=np.maximum(a.targets-geo,0);ad=np.maximum(self.accepted_targets-accepted,0)
        potential,expected=self.image_opportunities();gains=self.gains()
        history=np.column_stack([self.feedback_observation()[a.n_groups:].reshape(a.n_views,7),
                                 np.minimum(self.consecutive_no_new_captures/self.image_config['max_consecutive_no_new_captures'],1.)])
        current_history=history[self.last_view] if self.last_view>=0 else np.zeros(8)
        cg=0. if self.last_view<0 else float(np.minimum(gains[self.last_view],gd).sum())
        ci=0. if self.last_view<0 else float(np.minimum(expected[self.last_view],ad).sum())
        ready=self.last_view>=0 and np.linalg.norm(self.position-a.positions[max(0,self.last_view)])<self.config['flight']['capture_position_tolerance_m']
        home=(self.home-self.position)/a.radius
        glob=np.concatenate([geo,a.targets,gd,geo>=a.targets,accepted,self.accepted_targets,ad,accepted>=self.accepted_targets,home,
            [np.linalg.norm(home),max(0,1-self.t_s/self.config['flight']['max_time_s']),max(0,1-self.decisions/self.config['flight']['max_decisions']),
             cg,ci,float(ready),np.linalg.norm(self.velocity)/self.config['flight']['cruise_mps'],float(self.all_targets_met()),float(cg+ci>1e-9)],
            current_history,[float(self.image_config['prior_kind']=='declared_nominal_estimate'),float(self.orientation_ready)]])
        distance=shell_distances(self.position,a.positions,a.center,a.radius)/a.radius
        views=np.column_stack([(a.positions-self.position)/a.radius,distance,gains,potential,expected,self.public_quality_prior,
            np.arange(a.n_views)==self.last_view,np.minimum(gains,gd).sum(1)>1e-9,np.minimum(expected,ad).sum(1)>1e-9,history])
        result=np.concatenate([glob,views.ravel()]).astype(np.float32)
        assert len(glob)==self.image_global_dim and views.shape[1]==self.image_view_dim
        return result

    def finish_return(self):
        safe=np.linalg.norm(self.position-self.home)<=self.config['flight']['home_radius_m'] and np.linalg.norm(self.velocity)<=self.config['flight']['home_speed_max_mps']
        self.success=bool(safe and self.all_targets_met() and self.t_s<=self.config['flight']['max_time_s'])
        self.terminated=True;self.reason='complete' if self.success else 'incomplete_image_or_geometric_evidence_or_unsafe_return'
        return self.success

    def summary(self):
        result=super().summary();result.update(image_observation_version=IMAGE_OBSERVATION_VERSION,
            accepted_targets=dict(zip(self.atlas.component_ids,map(float,self.accepted_targets))),
            completion_requires_both_ledgers=True,accepted_evidence_interpretation='Declared RGB/depth local-detail proxy; not readable area or defect detectability')
        return result

def image_reference_action(state):
    """Explicit adaptive comparator using only the same public/observed inputs."""
    if state.all_targets_met():return state.return_action
    gd=np.maximum(state.atlas.targets-state.coverage(),0);ad=np.maximum(state.accepted_targets-state.accepted_coverage(),0)
    _,expected=state.image_opportunities();gain=np.minimum(state.gains(),gd).sum(1)+np.minimum(expected,ad).sum(1)
    distance=shell_distances(state.position,state.atlas.positions,state.atlas.center,state.atlas.radius)
    score=gain/(40+distance/state.config['flight']['cruise_mps'])**.65
    # Comparator-only retry rule based on observed history. The learned actor
    # sees the same counter; its action distribution is never masked/overridden.
    exhausted=state.consecutive_no_new_captures>=state.image_config['max_consecutive_no_new_captures']
    score[exhausted]=0.
    if not(score>1e-12).any():return state.return_action  # Honest incomplete return if measured opportunity is exhausted.
    best=int(score.argmax())
    return state.capture_action if best==state.last_view else best
