"""Frozen single v2 hypothesis: central sharp detail with tangent-plane depth support.

No accepted result is emitted without aligned renderer depth. The RGB-only
counterfactual is diagnostic, explicitly provisional, and never credited.
"""
import hashlib,json
import numpy as np
from campaign.contracts import CaptureAssessment
from campaign.feedback.quality import assess_capture_detailed

CONFIG_V2={
    'schema':'jwst-rgb-center-depth-v2-candidate',
    'reference_fx_px':4637.68115942029,'central_radius_px':3,
    'minimum_central_contrast_code':4.,'minimum_highpass_contrast_code':2.,
    'minimum_depth_supported_fraction':.8,'minimum_supported_residual_pixels':9,
    'depth_tolerance_pixel_footprints':2.,'geometric_ray_tolerance_m':.003,
}

def assess_capture_v2(rgb, *, depth_image_plane_m=None, depth_source_sha256=None,
                      config_v2=None, **kwargs):
    """Same shared capture inputs as v1; add aligned positive image-plane depth.

    `depth_image_plane_m` must describe this exact RGB acquisition, in meters.
    A missing depth frame yields zero accepted samples, with RGB candidates
    reported in diagnostics only. Caller binds the immutable depth and image.
    """
    cfg=dict(CONFIG_V2 if config_v2 is None else config_v2)
    if set(cfg)!=set(CONFIG_V2):raise ValueError('Complete versioned v2 configuration required')
    eligible=kwargs['geometric_eligible'];base_kwargs=dict(kwargs)
    base_kwargs['geometric_mask']=base_kwargs.pop('geometric_eligible')
    base=assess_capture_detailed(rgb,**base_kwargs);a=base['arrays'];n=len(eligible)
    h,w=rgb.shape[:2];intr=kwargs['intrinsics'];fx,fy,cx,cy=[float(intr[k]) for k in ['fx','fy','cx','cy']]
    radius=max(2,round(cfg['central_radius_px']*min(fx,fy)/cfg['reference_fx_px']))
    gray=np.asarray(rgb,dtype=np.float32)@np.asarray([.2126,.7152,.0722],np.float32)
    depth=None if depth_image_plane_m is None else np.asarray(depth_image_plane_m)
    if depth is not None:
        if depth.shape!=(h,w) or not np.issubdtype(depth.dtype,np.floating):raise ValueError('Aligned floating image-plane depth HxW required')
        if not isinstance(depth_source_sha256,str) or len(depth_source_sha256)!=64:raise ValueError('Immutable depth SHA256 required')
    points=np.asarray(kwargs['sample_positions_m']);normals=np.asarray(kwargs['sample_normals'])
    rotation=np.asarray(kwargs['camera_rotation']);position=np.asarray(kwargs['camera_position_m'])
    local=(points-position)@rotation;normal_local=normals@rotation
    provisional=np.zeros(n,bool);accepted=np.zeros(n,bool)
    reasons=a['reason'].copy();quality=a['quality'].copy()
    detail=np.full(n,np.nan,np.float32);contrast=np.full(n,np.nan,np.float32)
    center_error=np.full(n,np.nan,np.float32);support_fraction=np.full(n,np.nan,np.float32)
    depth_support=np.zeros(n,bool)
    for i in np.flatnonzero(a['accepted_mask']):
        x,y=np.rint(a['projected_uv_px'][i]).astype(int)
        if x<radius or x>=w-radius or y<radius or y>=h-radius:continue
        patch=gray[y-radius:y+radius+1,x-radius:x+radius+1]
        low=sum(patch[dy:patch.shape[0]-2+dy,dx:patch.shape[1]-2+dx] for dy in range(3) for dx in range(3))/9
        residual=patch[1:-1,1:-1]-low
        contrast[i]=np.quantile(patch,.9)-np.quantile(patch,.1)
        detail[i]=np.quantile(residual,.9)-np.quantile(residual,.1)
        provisional[i]=contrast[i]>=cfg['minimum_central_contrast_code'] and detail[i]>=cfg['minimum_highpass_contrast_code']
        if not provisional[i]:reasons[i]=20;continue
        if depth is None:reasons[i]=21;continue
        yy,xx=np.mgrid[y-radius:y+radius+1,x-radius:x+radius+1]
        rays=np.stack([(xx+.5-cx)/fx,-(yy+.5-cy)/fy,-np.ones_like(xx)],axis=-1)
        denom=rays@normal_local[i]
        plane=np.divide(float(local[i]@normal_local[i]),denom,out=np.full(denom.shape,np.nan),where=np.abs(denom)>1e-10)
        observed=depth[y-radius:y+radius+1,x-radius:x+radius+1]
        tolerance=cfg['geometric_ray_tolerance_m']+cfg['depth_tolerance_pixel_footprints']*max(-local[i,2],0)/min(fx,fy)
        support=np.isfinite(observed)&(observed>0)&np.isfinite(plane)&(plane>0)&(np.abs(observed-plane)<=tolerance)
        center_error[i]=abs(observed[radius,radius]-plane[radius,radius]);support_fraction[i]=support.mean()
        # Every pixel contributing to a residual must support the same local plane.
        residual_support=np.logical_and.reduce([support[dy:support.shape[0]-2+dy,dx:support.shape[1]-2+dx] for dy in range(3) for dx in range(3)])
        valid=residual[residual_support]
        depth_support[i]=bool(support[radius,radius] and support.mean()>=cfg['minimum_depth_supported_fraction'] and len(valid)>=cfg['minimum_supported_residual_pixels'])
        if not depth_support[i]:reasons[i]=22;continue
        supported_detail=float(np.quantile(valid,.9)-np.quantile(valid,.1))
        if supported_detail<cfg['minimum_highpass_contrast_code']:reasons[i]=23;continue
        accepted[i]=True;reasons[i]=24
        quality[i]=min(quality[i],min(1.,supported_detail/(2*cfg['minimum_highpass_contrast_code'])))
    rejected=a['rejected_mask'];uncertain=np.asarray(eligible)&~accepted&~rejected
    quality[uncertain]=np.minimum(quality[uncertain],.49);quality[rejected|~np.asarray(eligible)]=0
    groups=np.asarray(kwargs['sample_groups']);weights=np.asarray(kwargs['sample_weights_m2']);component_summary=[]
    for g,name in enumerate(kwargs['component_ids']):
        member=(groups==g)&eligible;row={'component_id':name}
        for label,mask in [('eligible',eligible),('v1_accepted',a['accepted_mask']),('provisional_rgb_only',provisional),('accepted',accepted),('uncertain',uncertain),('rejected',rejected)]:
            row[label+'_sample_count']=int(np.sum(member&mask));row[label+'_proxy_area_m2']=float(weights[member&mask].sum())
        component_summary.append(row)
    diagnostic=dict(schema=cfg['schema'],mode='rgb_center_and_depth_support' if depth is not None else 'missing_depth_no_trusted_acceptance',config=cfg,config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest(),v1=base['summary'],depth_source_sha256=depth_source_sha256,component_summary=component_summary,reason_codes={'central_detail_insufficient':20,'depth_missing':21,'depth_support_insufficient':22,'supported_detail_insufficient':23,'central_depth_supported_detail':24},provisional_rgb_only_sample_ids=np.flatnonzero(provisional).tolist(),central_metrics=[{'sample_id':int(i),'central_contrast_code':float(contrast[i]),'highpass_contrast_code':float(detail[i]),'depth_supported':bool(depth_support[i]),'depth_support_fraction':float(support_fraction[i]) if np.isfinite(support_fraction[i]) else None,'center_depth_error_m':float(center_error[i]) if np.isfinite(center_error[i]) else None} for i in np.flatnonzero(a['accepted_mask'])],interpretation='Conservative local sharp-detail proxy with same-surface depth support. Still not semantic recognition, defect detectability, or validated readable area. Provisional RGB-only candidates receive no accepted credit.')
    return CaptureAssessment(accepted,uncertain,rejected,quality,reasons,diagnostic).validate(eligible)
