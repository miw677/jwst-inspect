"""Public-geometry global cover/tour comparator; never a learned-action wrapper.

Three deterministic constructive selections, redundant-view removal and exact
best-improvement 2-opt. Image probabilities are declared prior/observed-history
predictions only. They never grant evidence. Replan after each actual capture.
"""
import copy
import hashlib
import time
import numpy as np

REFERENCE_VERSION='jwst-global-cover-tour-v1'
GUARDED_REFERENCE_VERSION='jwst-global-cover-tour-v2-image-guard'
IMAGE_FORECAST_GUARD_FRACTION=.01
# Qualified complete-scene/probe enclosing radii, retained in live-baseline-v1.
TARGET_RADIUS_M=14.444008827209473
PROBE_RADIUS_M=1.7382200551027986
SOURCE_GEOMETRY_SHA256='a18cd702ed6f20865096f15918e043b4ca30d621681cc836d262f787aa4d60f5'


def shell_cost_matrix(points,center,minimum_radius,max_angle_degrees=8.):
    """Analytic length of the unchanged archived conservative shell_route."""
    vectors=np.asarray(points,float)-center;r=np.linalg.norm(vectors,axis=1)
    if np.min(r)<minimum_radius-1e-6:raise ValueError('Planner point inside native safety sphere')
    unit=vectors/r[:,None];angles=np.arccos(np.clip(unit@unit.T,-1,1))
    count=np.maximum(1,np.ceil(angles/np.deg2rad(max_angle_degrees)))
    radius=np.maximum(np.maximum(r[:,None],r[None,:]),(minimum_radius+.5)/np.cos(np.deg2rad(max_angle_degrees)/2))
    cost=(radius-r[:,None])+(radius-r[None,:])+2*radius*count*np.sin(angles/(2*count))
    # The native travel function does not execute a route when already arrived.
    distance=np.linalg.norm(np.asarray(points)[:,None,:]-np.asarray(points)[None,:,:],axis=-1)
    cost[distance<1e-7]=0.
    return cost


def tour_cost(order,cost,start,end):
    nodes=[start,*order,end]
    return float(sum(cost[a,b] for a,b in zip(nodes,nodes[1:])))


def two_opt(order,cost,start,end):
    result=list(map(int,order));before=tour_cost(result,cost,start,end);reversals=0
    while len(result)>1:
        nodes=[start,*result,end];best=-1e-9;pair=None
        for i in range(len(result)-1):
            for j in range(i+1,len(result)):
                delta=cost[nodes[i],nodes[j+1]]+cost[nodes[i+1],nodes[j+2]]-cost[nodes[i],nodes[i+1]]-cost[nodes[j+1],nodes[j+2]]
                if delta<best:best=float(delta);pair=(i,j)
        if pair is None:break
        i,j=pair;result[i:j+1]=reversed(result[i:j+1]);reversals+=1
    return result,{'before_m':before,'after_m':tour_cost(result,cost,start,end),'reversals':reversals}


def _predictions(state):
    a=state.atlas;geo=a.visibility.copy()
    for view,mask in state.observed_view_masks.items():geo[view]=mask
    image=hasattr(state,'accepted_targets')
    predicted=None
    if image:
        predicted=geo.astype(np.float32)*state.public_quality_prior[:,a.sample_groups]
        for view in state.measured_accepted_by_view:
            predicted[view]=state.measured_accepted_by_view[view].astype(np.float32)
            predicted[view]+=state.image_config['uncertain_retry_fraction']*state.measured_uncertain_by_view[view]
        blocked=state.consecutive_no_new_captures>=state.image_config['max_consecutive_no_new_captures']
        predicted[blocked]=0.;geo[blocked]=False
    return geo,predicted


def build_global_plan(state):
    started=time.perf_counter();a=state.atlas;geo,predicted=_predictions(state);image=predicted is not None
    if a.meta['source_geometry_sha256']!=SOURCE_GEOMETRY_SHA256:raise ValueError('Global-reference physical radius binding differs from atlas geometry')
    points=np.concatenate([a.positions,state.position[None],state.home[None]])
    safe=TARGET_RADIUS_M+PROBE_RADIUS_M+state.config['flight']['clearance_m']
    costs=shell_cost_matrix(points,a.center,safe);start=a.n_views;end=start+1
    speed=state.config['flight']['cruise_mps'];weights=a.group_weights.T
    initial_geo=state.seen.copy();initial_image=state.accepted_seen.astype(np.float32) if image else None
    candidates=[];max_views=max(1,min(a.n_views,(state.config['flight']['max_decisions']-state.decisions-1)//2))

    def coverage(order):
        seen=initial_geo.copy();accepted=initial_image.copy() if image else None
        for v in order:
            seen|=geo[v]
            if image:accepted=1-(1-accepted)*(1-predicted[v])
        g=seen@weights;im=accepted@weights if image else None
        missing=float(np.maximum(a.targets-g,0).sum())
        if image:missing+=float(np.maximum(state.accepted_targets-im,0).sum())
        return g,im,missing

    for method in ('gain','local_greedy','insertion'):
        order=[];seen=initial_geo.copy();accepted=initial_image.copy() if image else None;available=np.ones(a.n_views,bool)
        for _ in range(max_views):
            gd=np.maximum(a.targets-seen@weights,0)
            gain=np.minimum((geo&~seen)@weights,gd).sum(1)
            if image:
                ad=np.maximum(state.accepted_targets-accepted@weights,0)
                gain+=np.minimum((predicted*(1-accepted))@weights,ad).sum(1)
            gain[~available]=0.
            if gain.max()<=1e-9:break
            nodes=[start,*order,end]
            insertions=costs[np.arange(a.n_views)[:,None],np.array(nodes[1:])[None,:]]+costs[np.array(nodes[:-1])[None,:],np.arange(a.n_views)[:,None]]-costs[np.array(nodes[:-1]),np.array(nodes[1:])][None,:]
            if method=='gain':score=gain
            elif method=='local_greedy':score=gain/(40+costs[nodes[-2],:a.n_views]/speed)**.65
            else:score=gain/(12.2+np.maximum(insertions.min(1),0)/speed)**.65
            v=int(score.argmax());available[v]=False
            if method=='insertion':order.insert(int(insertions[v].argmin()),v)
            else:order.append(v)
            seen|=geo[v]
            if image:accepted=1-(1-accepted)*(1-predicted[v])
            if np.all(seen@weights>=a.targets) and (not image or np.all(accepted@weights>=state.accepted_targets)):break
        # Remove a now-redundant inspection only when the same predicted targets
        # remain met. Actual execution still assesses every selected capture.
        removed=[]
        if coverage(order)[2]<=1e-9:
            for v in list(reversed(order)):
                reduced=[x for x in order if x!=v]
                if coverage(reduced)[2]<=1e-9:order=reduced;removed.append(v)
        order,opt=two_opt(order,costs,start,end)
        g,im,missing=coverage(order)
        estimate=tour_cost(order,costs,start,end)/speed+len(order)*(12.2+9.75553376549)
        candidates.append({'method':method,'order':order,'forecast_missing_fraction_sum':missing,
            'predicted_geometry':g.tolist(),'predicted_accepted':None if im is None else im.tolist(),
            'geometric_shell_path_m':tour_cost(order,costs,start,end),'estimated_time_s':estimate,
            'two_opt':opt,'redundant_views_removed':removed})
    chosen=min(candidates,key=lambda c:(c['forecast_missing_fraction_sum']>1e-8,c['forecast_missing_fraction_sum'] if c['forecast_missing_fraction_sum']>1e-8 else 0,c['estimated_time_s']))
    return {'version':REFERENCE_VERSION,'selected':chosen,'alternatives':candidates,'wall_s':time.perf_counter()-started,
            'scope':'Public geometric masks and declared/history image predictions; forecast only, never credited area or native time',
            'safe_radius_m':safe,'replans_after_actual_captures':True}


def global_reference_action(state):
    complete=state.all_targets_met() if hasattr(state,'all_targets_met') else np.all(state.coverage()>=state.atlas.targets)
    if complete:return state.return_action
    # Cache only between capture and move decisions. Every changed measured
    # ledger/history invalidates it, including repeated failed image captures.
    token=(hashlib.sha256(np.packbits(state.seen).tobytes()).hexdigest(),len(state.feedback_history))
    saved=getattr(state,'_global_reference_plan',None)
    deviated=False
    if saved is not None:
        order=saved['report']['selected']['order']
        near_start=np.linalg.norm(state.position-saved['start_position'])<=state.config['flight']['capture_position_tolerance_m']
        at_planned_view=bool(order) and state.last_view==order[0] and np.linalg.norm(state.position-state.atlas.positions[order[0]])<=state.config['flight']['capture_position_tolerance_m']
        deviated=not near_start and not at_planned_view
    if saved is None or saved['token']!=token or deviated:
        saved={'token':token,'start_position':state.position.copy(),'report':build_global_plan(state)};state._global_reference_plan=saved
    order=saved['report']['selected']['order']
    if not order:return state.return_action
    view=order[0]
    return state.capture_action if view==state.last_view else int(view)


def guarded_global_reference_action(state):
    """One-point forecast guard for image-only residuals; no credited margin.

    The v1 rule caps predicted marginal gain at a tiny remaining target and can
    prefer a nearby view with little expected evidence. Once geometry is done,
    require a one-percentage-point planning margin on each unmet image target.
    Actual capture, completion, reward, time and decision budgets are untouched.
    """
    if not hasattr(state,'accepted_targets'):
        raise ValueError('Guarded reference requires the declared image task')
    if state.all_targets_met():return state.return_action
    active=bool(np.all(state.coverage()>=state.atlas.targets))
    if active:
        shadow=copy.copy(state)
        shadow.accepted_targets=state.accepted_targets+IMAGE_FORECAST_GUARD_FRACTION*(state.accepted_coverage()<state.accepted_targets)
        saved=getattr(shadow,'_global_reference_plan',None)
        if saved is not None and not saved['report'].get('image_forecast_guard_active',False):
            shadow.__dict__.pop('_global_reference_plan',None)
        action=global_reference_action(shadow)
        state._global_reference_plan=shadow._global_reference_plan
    else:
        action=global_reference_action(state)
    report=state._global_reference_plan['report']
    report.update(version=GUARDED_REFERENCE_VERSION,image_forecast_guard_active=active,
                  planning_margin_fraction=IMAGE_FORECAST_GUARD_FRACTION if active else 0.,
                  actual_accepted_targets=state.accepted_targets.tolist(),
                  forecast_margin_grants_ledger_credit=False)
    return action
