"""Shared task state and explicitly approximate macro-action training plant.

Native mission runner calls sync/arrive/capture using its measured simulator
state. ApproximateMission is never acceptable as physical mission evidence.
"""
from pathlib import Path
import json
import copy
import sys
import numpy as np
from geometry import visibility_mask
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contracts import CaptureAssessment, validate_capture_provenance, CONTRACT_VERSION


class Atlas:
    def __init__(self,path):
        self.path=Path(path)
        self.meta=json.loads((self.path/'atlas.json').read_text())
        self.config=json.loads((self.path/'config.json').read_text())
        data=np.load(self.path/'atlas.npz')
        for key in data.files:setattr(self,key,data[key])
        self.radius=float(self.radius)
        self.n_views=len(self.positions);self.n_groups=len(self.denominators)
        self.targets=np.array([c['target_fraction'] for c in self.config['components']])
        self.component_ids=[c['id'] for c in self.config['components']]
        self.normalized_weights=self.sample_weights/self.denominators[self.sample_groups]
        self.group_weights=np.stack([np.where(self.sample_groups==g,self.normalized_weights,0.) for g in range(self.n_groups)])


def shell_distance(a,b,center,radius):
    a=np.asarray(a)-center;b=np.asarray(b)-center
    dot=np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-10)
    return float(radius*np.arccos(np.clip(dot,-1,1))+abs(np.linalg.norm(a)-radius)+abs(np.linalg.norm(b)-radius))


def shell_distances(a,positions,center,radius):
    """Same analytic distances, batched to avoid 96 Python calls per observation."""
    delta=np.asarray(a)-center;targets=np.asarray(positions)-center
    length=np.linalg.norm(delta);lengths=np.linalg.norm(targets,axis=1)
    dots=(targets*delta).sum(axis=1)/np.maximum(length*lengths,1e-10)
    return radius*np.arccos(np.clip(dots,-1,1))+abs(length-radius)+np.abs(lengths-radius)


class TaskState:
    """No hidden route. Policy observes known geometry and unique seen bits."""
    observation_version='full-jwst-geometric-state-v1'
    def __init__(self,atlas,home=None,initial_coverage=None,initial_accepted_coverage=None):
        self.atlas=atlas;self.config=atlas.config
        self.observation_version=self.config.get('observation_version',type(self).observation_version)
        self.explicit_completion=self.observation_version in ('full-jwst-geometric-state-v2','full-jwst-geometric-state-v3','full-jwst-geometric-state-v4-binary','full-jwst-geometric-state-v4-binary-signed')
        self.explicit_decision_budget=self.observation_version=='full-jwst-geometric-state-v3'
        self.explicit_gain_bits=self.observation_version in ('full-jwst-geometric-state-v4-binary','full-jwst-geometric-state-v4-binary-signed')
        self.home=np.array(atlas.home if home is None else home,dtype=float)
        self.seen=np.zeros(len(atlas.points),bool) if initial_coverage is None else np.array(initial_coverage,dtype=bool)
        if self.seen.shape!=(len(atlas.points),):raise ValueError('Expected per-sample initial coverage bitset')
        self.initial_seen=self.seen.copy();self.position=self.home.copy();self.velocity=np.zeros(3)
        self.t_s=0.;self.last_view=-1;self.decisions=0;self.terminated=False;self.truncated=False;self.success=False
        self.reason=None;self.history=[]
        self._gains=None
        self.observed_view_masks={}
        # Geometry and useful RGB evidence are separate monotone ledgers.
        # An initially geometrically known sample is not implicitly image-accepted.
        self.geometric_seen=self.seen
        self.accepted_seen=np.zeros_like(self.seen) if initial_accepted_coverage is None else np.array(initial_accepted_coverage,dtype=bool)
        if self.accepted_seen.shape!=self.seen.shape or np.any(self.accepted_seen&~self.seen):
            raise ValueError('Initial accepted samples must be a subset of initial geometric samples')
        self.initial_accepted_seen=self.accepted_seen.copy()
        self.feedback_attempts=np.zeros(atlas.n_views,np.int64)
        self.feedback_last_time=np.full(atlas.n_views,-1.,float)
        # Per-view fractions refer only to that actual capture's eligible area.
        self.feedback_last_fractions=np.zeros((atlas.n_views,3),float)
        self.feedback_last_quality=np.zeros(atlas.n_views,float)
        self.feedback_history=[]
        self._feedback_frame_keys=set()
        self.last_assessment=None

    @property
    def capture_action(self):return self.atlas.n_views
    @property
    def return_action(self):return self.atlas.n_views+1
    @property
    def n_actions(self):return self.atlas.n_views+2
    @property
    def global_dim(self):return (4 if self.explicit_completion else 3)*self.atlas.n_groups+8+int(self.explicit_decision_budget)+2*int(self.explicit_gain_bits)
    @property
    def view_dim(self):return self.atlas.n_groups+5+int(self.explicit_gain_bits)
    @property
    def observation_dim(self):return self.global_dim+self.atlas.n_views*self.view_dim

    def action_name(self,action):
        return 'capture' if action==self.capture_action else 'return_home' if action==self.return_action else f'view_{action:03d}'

    def sync(self,position,velocity,t_s):
        if t_s<self.t_s-1e-8:raise ValueError('Reversed mission clock')
        self.position=np.asarray(position,dtype=float).copy();self.velocity=np.asarray(velocity,dtype=float).copy();self.t_s=float(t_s)

    def arrive(self,view):
        self.last_view=int(view)

    def coverage(self):return self.atlas.group_weights@self.seen

    def accepted_coverage(self):return self.atlas.group_weights@self.accepted_seen

    def feedback_observation(self):
        """Measured history only, separate until an RGB policy schema is frozen.

        Layout: accepted component fractions, then rows per view containing
        observed flag, attempts/10(clipped), age/max_time, last accepted,
        uncertain,rejected fractions, and mean measured quality. Missing
        history has all zeros and observed flag zero. No future image quality.
        """
        observed=self.feedback_attempts>0
        age=np.where(observed,np.maximum(0,self.t_s-self.feedback_last_time)/self.config['flight']['max_time_s'],0.)
        rows=np.column_stack([observed,np.minimum(self.feedback_attempts/10,1),np.minimum(age,1),self.feedback_last_fractions,self.feedback_last_quality])
        return np.concatenate([self.accepted_coverage(),rows.ravel()]).astype(np.float32)

    def capture_feedback(self,geometric_eligible,assessment,provenance):
        """Synchronously commit actual assessed capture before the next decision.

        Validation happens before either ledger changes. Native callers supply
        measured dwell eligibility and fresh RGB; cached sources are explicitly
        training-only in provenance. The return/capture action is never changed.
        """
        eligible=np.asarray(geometric_eligible)
        if eligible.shape!=self.seen.shape:raise ValueError('Sample alignment mismatch')
        assessment.validate(eligible);validate_capture_provenance(provenance)
        if np.any(eligible&~self.atlas.external):raise ValueError('Only declared exterior samples can be credited')
        if self.last_view<0:raise ValueError('Feedback capture requires a recorded candidate arrival')
        if abs(float(provenance['mission_time_s'])-self.t_s)>1e-6:raise ValueError('Capture timestamp differs from synchronized task time')
        frame_key=(provenance['source'],str(provenance['frame_id']))
        if frame_key in self._feedback_frame_keys:
            raise ValueError('A capture frame cannot be committed twice within one mission')
        before=self.accepted_coverage();new=assessment.accepted&~self.accepted_seen
        geometry=self.capture(eligible=eligible)
        self.accepted_seen|=assessment.accepted
        view=self.last_view;weights=self.atlas.sample_weights;area=float(weights[eligible].sum())
        fractions=np.array([weights[m].sum()/area if area else 0. for m in (assessment.accepted,assessment.uncertain,assessment.rejected)])
        quality=float(np.dot(weights[eligible],np.asarray(assessment.quality)[eligible])/area) if area else 0.
        self.feedback_attempts[view]+=1;self.feedback_last_time[view]=self.t_s
        self.feedback_last_fractions[view]=fractions;self.feedback_last_quality[view]=quality
        receipt={'contract_version':CONTRACT_VERSION,'view_id':int(view),'capture_index':len(self.feedback_history),
                 'provenance':copy.deepcopy(provenance),'assessment_diagnostics':copy.deepcopy(assessment.diagnostics),
                 'geometric':geometry,'accepted_coverage_before':before.tolist(),'accepted_coverage_after':self.accepted_coverage().tolist(),
                 'new_accepted_samples':int(new.sum()),'new_accepted_area_m2':{name:float(weights[new&(self.atlas.sample_groups==g)].sum()) for g,name in enumerate(self.atlas.component_ids)},
                 'eligible_area_m2':area,'observed_accepted_uncertain_rejected_fractions':fractions.tolist(),'observed_mean_quality':quality,
                 'geometry_only_policy_observation_unchanged_schema':True}
        self.last_assessment={'accepted':assessment.accepted.copy(),'uncertain':assessment.uncertain.copy(),'rejected':assessment.rejected.copy(),
                              'quality':np.array(assessment.quality,copy=True),'reason_codes':np.array(assessment.reason_codes,copy=True)}
        self.feedback_history.append(receipt)
        self._feedback_frame_keys.add(frame_key)
        return receipt

    def gains(self):
        if self._gains is None:
            unseen=self.atlas.visibility&~self.seen
            for view,mask in self.observed_view_masks.items():unseen[view]=mask&~self.seen
            self._gains=unseen@self.atlas.group_weights.T
        return self._gains

    def observation(self):
        a=self.atlas;coverage=self.coverage();deficit=np.maximum(a.targets-coverage,0.)
        gains=self.gains();ready=self.last_view>=0 and np.linalg.norm(self.position-a.positions[max(self.last_view,0)])<self.config['flight']['capture_position_tolerance_m']
        current_gain=0. if self.last_view<0 else float(np.minimum(gains[self.last_view],deficit).sum())
        home_delta=(self.home-self.position)/a.radius
        component_features=[coverage,a.targets,deficit]+([coverage>=a.targets] if self.explicit_completion else [])
        global_features=np.concatenate(component_features+[home_delta,
            [np.linalg.norm(home_delta),max(0.,1-self.t_s/self.config['flight']['max_time_s']),current_gain,float(ready),np.linalg.norm(self.velocity)/self.config['flight']['cruise_mps']]])
        if self.explicit_decision_budget:
            global_features=np.concatenate([global_features,[max(0.,1-self.decisions/self.config['flight']['max_decisions'])]])
        if self.explicit_gain_bits:
            global_features=np.concatenate([global_features,[float(np.all(coverage>=a.targets)),float(current_gain>1e-9)]])
        distance=shell_distances(self.position,a.positions,a.center,a.radius)/a.radius
        view_features=np.column_stack([(a.positions-self.position)/a.radius,distance,gains,np.arange(a.n_views)==self.last_view])
        if self.explicit_gain_bits:
            view_features=np.column_stack([view_features,np.minimum(gains,deficit).sum(1)>1e-9])
        return np.concatenate([global_features,view_features.ravel()]).astype(np.float32)

    def features(self,position=None,velocity=None,time=None):
        if position is not None:self.sync(position,np.zeros(3) if velocity is None else velocity,self.t_s if time is None else time)
        return self.observation()

    def capture(self,camera_position=None,camera_rotation=None,raycast=None,eligible=None):
        """Native caller supplies actual camera pose + rays after settled dwell.

        An explicit eligible mask is allowed for atlas approximation/testing;
        native callers must never substitute a nominal candidate's mask.
        """
        if eligible is None:
            if raycast is None or camera_position is None or camera_rotation is None:
                raise ValueError('Actual camera pose and full-geometry raycast required')
            eligible=visibility_mask(self.atlas.points,self.atlas.normals,camera_position,camera_rotation,
                self.atlas.meta['camera'],self.config['view_quality'],raycast)&self.atlas.external
        before=self.coverage();new=np.asarray(eligible,dtype=bool)&~self.seen
        self.seen|=np.asarray(eligible,dtype=bool)
        if self.last_view>=0:self.observed_view_masks[self.last_view]=np.array(eligible,dtype=bool)
        self._gains=None
        return {'new_area_m2':{name:float(self.atlas.sample_weights[new&(self.atlas.sample_groups==g)].sum()) for g,name in enumerate(self.atlas.component_ids)},
                'coverage_before':before.tolist(),'coverage_after':self.coverage().tolist(),'new_samples':int(new.sum())}

    def finish_return(self):
        safe=np.linalg.norm(self.position-self.home)<=self.config['flight']['home_radius_m'] and np.linalg.norm(self.velocity)<=self.config['flight']['home_speed_max_mps']
        self.success=bool(safe and np.all(self.coverage()>=self.atlas.targets) and self.t_s<=self.config['flight']['max_time_s'])
        self.terminated=True;self.reason='complete' if self.success else 'incomplete_or_unsafe_return'
        return self.success

    def summary(self):
        return {'success':self.success,'terminated':self.terminated,'truncated':self.truncated,'reason':self.reason,'mission_time_s':self.t_s,
                'coverage_fraction':dict(zip(self.atlas.component_ids,map(float,self.coverage()))),
                'accepted_coverage_fraction':dict(zip(self.atlas.component_ids,map(float,self.accepted_coverage()))),
                'accepted_area_m2':dict(zip(self.atlas.component_ids,map(float,self.accepted_coverage()*self.atlas.denominators))),
                'assessed_captures':len(self.feedback_history),
                'covered_area_m2':dict(zip(self.atlas.component_ids,map(float,self.coverage()*self.atlas.denominators))),
                'home_error_m':float(np.linalg.norm(self.position-self.home)),'speed_mps':float(np.linalg.norm(self.velocity)),
                'decisions':self.decisions,'initial_known_area_m2':float(self.atlas.sample_weights[self.initial_seen].sum())}


def reference_action(state):
    """Explicit adaptive greedy scripted comparator; never used inside PPO."""
    deficit=np.maximum(state.atlas.targets-state.coverage(),0.)
    if not (deficit>0).any():return state.return_action
    gains=np.minimum(state.gains(),deficit).sum(1)
    if state.last_view>=0 and gains[state.last_view]>1e-9:return state.capture_action
    distance=np.array([shell_distance(state.position,p,state.atlas.center,state.atlas.radius) for p in state.atlas.positions])
    # A travel-time-aware comparator, not a fixed lookup route.
    score=gains/(40.+distance/state.config['flight']['cruise_mps'])**.65
    return int(score.argmax())


class ApproximateMission:
    backend='geometry_atlas_macro_approximation_NOT_native_physics'
    def __init__(self,atlas,seed=0,training=True):
        self.atlas=atlas;self.rng=np.random.default_rng(seed);self.training=training;self.reset()

    def reset(self,nominal=None,home=None,initial_known_fraction=None):
        a=self.atlas
        training=a.config.get('training',{})
        if nominal is None:nominal=bool(self.training and self.rng.random()<training.get('nominal_start_probability',0.))
        if home is None:
            home=a.home.copy() if nominal else a.positions[int(self.rng.integers(a.n_views))].copy()
            if not nominal:
                offset=self.rng.normal(0,.025,3)
                direction=home-a.center+offset*a.radius;home=a.center+direction/np.linalg.norm(direction)*a.radius
        initial=np.zeros(len(a.points),bool)
        fraction=(0. if nominal else float(self.rng.uniform(0,.1))) if initial_known_fraction is None else initial_known_fraction
        if self.training and initial_known_fraction is None and self.rng.random()<training.get('all_unseen_probability',0.):fraction=0.
        if fraction:
            initial=(self.rng.random(len(initial))<fraction)&a.external
        self.state=TaskState(a,home,initial);return self.state.observation()

    def step(self,proposal):
        s=self.state;a=self.atlas;cfg=s.config;r=cfg['reward'];before=s.coverage();start=s.t_s
        if s.terminated or s.truncated:raise RuntimeError('Reset completed mission before stepping')
        if proposal<0 or proposal>=s.n_actions:raise ValueError('Unknown action')
        intervention=None;executed=int(proposal);capture=None
        if proposal<a.n_views:
            dt=shell_distance(s.position,a.positions[proposal],a.center,a.radius)/cfg['flight']['cruise_mps']+cfg['flight']['settle_time_approx_s']
            s.sync(a.positions[proposal],np.zeros(3),s.t_s+dt);s.arrive(proposal)
        elif proposal==s.capture_action:
            s.t_s+=cfg['flight']['capture_dwell_s']
            if s.last_view<0:
                intervention='capture attempted before any candidate arrival; no area credited'
                capture={'new_samples':0}
            else:capture=s.capture(eligible=a.visibility[s.last_view])
        else:
            dt=shell_distance(s.position,s.home,a.center,a.radius)/cfg['flight']['cruise_mps']+cfg['flight']['settle_time_approx_s']
            s.sync(s.home,np.zeros(3),s.t_s+dt);s.finish_return()
        s.decisions+=1;after=s.coverage()
        component_cross=((before<a.targets)&(after>=a.targets)).sum()
        gain=np.minimum(after,a.targets).sum()-np.minimum(before,a.targets).sum()
        reward=r['unique_coverage']*gain+r['completed_component']*component_cross+r['time_per_s']*(s.t_s-start)
        if capture is not None and not capture['new_samples']:reward+=r['empty_capture']
        if s.terminated:reward+=r['successful_return'] if s.success else r['incomplete_return']
        if not s.terminated and (s.t_s>=cfg['flight']['max_time_s'] or s.decisions>=cfg['flight']['max_decisions']):
            s.truncated=True;s.reason='mission_budget';reward+=r['timeout']
        info={'t_s':start,'end_t_s':s.t_s,'proposed_action':int(proposal),'executed_action':executed,
              'intervention_reason':intervention,'reward':float(reward),'coverage_fraction':after.tolist(),'backend':self.backend}
        s.history.append(info)
        return s.observation(),float(reward),s.terminated,s.truncated,info
