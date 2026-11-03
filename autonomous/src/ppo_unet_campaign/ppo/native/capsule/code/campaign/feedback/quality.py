"""Conservative local-structure evidence from actual RGB; not semantic or defect qualification.

Pure NumPy. Geometry establishes sample identity/visibility; RGB supplies only
the declared local evidence proxy. Smooth/dark material is not a defect label.
"""
from __future__ import annotations
import hashlib,json,time
import numpy as np

DEFAULT_CONFIG={
    'schema':'jwst-rgb-local-structure-v1-candidate',
    'reference_fx_px':4637.68115942029,'reference_patch_radius_px':8,
    'floor_code':2.0,'white_code':253.0,'irrecoverable_fraction':0.98,
    'minimum_coarse_contrast_code':4.0,'minimum_relative_contrast':0.08,
    'minimum_edge_strength_code':1.0,'minimum_edge_coherence':0.20,
    'minimum_texture_coarse_contrast_code':10.0,'minimum_texture_retention':0.55,
    'minimum_plane_residual_code':2.5,'minimum_plane_residual_fraction':0.15,
    'maximum_white_fraction':0.10,
}
STATUS={'unobserved':0,'accepted':1,'uncertain':2,'rejected':3}
REASONS={'unobserved':0,'local_structure':1,'low_information':2,
         'quantized_black':3,'white_clipped':4,'frame_boundary':5,
         'noise_or_ambiguous_texture':6,'clipping_ambiguity':7}

def _hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def assess_capture_detailed(rgb,*,camera_position_m,camera_rotation,intrinsics,
                   sample_positions_m,sample_groups,sample_weights_m2,
                   geometric_mask,component_ids,capture_id,t_s,view_id,
                   source_png_sha256=None,sample_normals=None,config=None):
    """Return {'arrays': N-length masks/metrics, 'summary': JSON-serializable receipt}.

    camera_rotation is camera-to-world (local -Z forward, +Y up).
    intrinsics has fx,fy,cx,cy,width,height at actual RGB resolution.
    geometric_mask must be the exact externally visible native dwell mask.
    Call synchronously after saving capture and before next policy observation.
    """
    started=time.perf_counter();cfg=dict(DEFAULT_CONFIG if config is None else config)
    if set(cfg)!=set(DEFAULT_CONFIG):raise ValueError('Complete versioned quality configuration required')
    if any(not np.isfinite(v) or v<=0 for k,v in cfg.items() if k!='schema'):raise ValueError('Positive finite configuration thresholds required')
    rgb=np.asarray(rgb)
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('uint8 HxWx3 RGB required')
    h,w=rgb.shape[:2]
    if (w,h)!=(intrinsics['width'],intrinsics['height']):raise ValueError('Intrinsics/image resolution mismatch')
    points=np.asarray(sample_positions_m,dtype=np.float64);groups=np.asarray(sample_groups)
    weights=np.asarray(sample_weights_m2,dtype=np.float64);geom=np.asarray(geometric_mask)
    if geom.dtype!=np.bool_:raise ValueError('Boolean geometric eligibility required')
    n=len(points);rot=np.asarray(camera_rotation,dtype=np.float64);pos=np.asarray(camera_position_m,dtype=np.float64)
    if pos.shape!=(3,) or not np.isfinite(pos).all():raise ValueError('Finite camera position required')
    if points.shape!=(n,3) or groups.shape!=(n,) or weights.shape!=(n,) or geom.shape!=(n,):raise ValueError('Sample alignment mismatch')
    if not np.isfinite(points).all() or not np.isfinite(weights).all() or np.any(weights<0):raise ValueError('Invalid samples/weights')
    if sample_normals is not None and (np.asarray(sample_normals).shape!=(n,3) or not np.isfinite(sample_normals).all()):raise ValueError('Invalid sample normals')
    if rot.shape!=(3,3) or not np.allclose(rot.T@rot,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rot),1,atol=1e-5):raise ValueError('Proper camera-to-world rotation required')
    if not np.issubdtype(groups.dtype,np.integer) or np.any(groups<0) or np.any(groups>=len(component_ids)):raise ValueError('Undeclared integer component group')
    fx,fy,cx,cy=(float(intrinsics[k]) for k in ('fx','fy','cx','cy'))
    if not np.isfinite([fx,fy,cx,cy]).all() or min(fx,fy)<=0:raise ValueError('Finite intrinsics and positive focal length required')
    local=(points-pos)@rot;depth=-local[:,2]
    uv=np.column_stack([fx*local[:,0]/np.maximum(depth,1e-12)+cx,-fy*local[:,1]/np.maximum(depth,1e-12)+cy])
    radius=max(3,int(round(cfg['reference_patch_radius_px']*min(fx,fy)/cfg['reference_fx_px'])))
    status=np.zeros(n,np.uint8);reason=np.zeros(n,np.uint8);status[geom]=2;reason[geom]=REASONS['frame_boundary']
    metrics={k:np.full(n,np.nan,np.float32) for k in ['median_code','coarse_contrast_code','relative_contrast','edge_strength_code','edge_coherence','texture_retention','black_fraction','white_fraction','margin','plane_residual_code','plane_residual_fraction']}
    gray=rgb.astype(np.float32)@np.array([.2126,.7152,.0722],np.float32)
    for i in np.flatnonzero(geom):
        if depth[i]<=0:continue
        x,y=np.rint(uv[i]).astype(int)
        if x<radius or y<radius or x>=w-radius or y>=h-radius:continue
        patch=gray[y-radius:y+radius+1,x-radius:x+radius+1]
        color=rgb[y-radius:y+radius+1,x-radius:x+radius+1]
        coarse=sum(patch[dy:patch.shape[0]-2+dy,dx:patch.shape[1]-2+dx] for dy in range(3) for dx in range(3))/9
        median=float(np.median(patch));raw=float(np.quantile(patch,.9)-np.quantile(patch,.1))
        contrast=float(np.quantile(coarse,.9)-np.quantile(coarse,.1));relative=contrast/(median+8)
        grid=np.arange(coarse.shape[0],dtype=np.float32)-(coarse.shape[0]-1)/2
        xxgrid,yygrid=np.meshgrid(grid,grid)
        plane=coarse.mean()+xxgrid*np.sum(coarse*xxgrid)/np.sum(xxgrid*xxgrid)+yygrid*np.sum(coarse*yygrid)/np.sum(yygrid*yygrid)
        residual=coarse-plane;residual_contrast=float(np.quantile(residual,.9)-np.quantile(residual,.1));residual_fraction=residual_contrast/(contrast+1e-8)
        gy,gx=np.gradient(coarse);xx=float(np.mean(gx*gx));yy=float(np.mean(gy*gy));xy=float(np.mean(gx*gy))
        coherence=float(np.sqrt((xx-yy)**2+4*xy*xy)/(xx+yy+1e-8))
        edge=float(np.quantile(np.hypot(gx,gy),.8));retention=contrast/(raw+1e-8)
        black=float(np.mean(np.max(color,axis=2)<=cfg['floor_code']))
        white=float(np.mean(np.min(color,axis=2)>=cfg['white_code']))
        ratios=[contrast/cfg['minimum_coarse_contrast_code'],relative/cfg['minimum_relative_contrast'],edge/cfg['minimum_edge_strength_code'],residual_contrast/cfg['minimum_plane_residual_code'],residual_fraction/cfg['minimum_plane_residual_fraction']]
        structural=coherence>=cfg['minimum_edge_coherence'] or (contrast>=cfg['minimum_texture_coarse_contrast_code'] and retention>=cfg['minimum_texture_retention'])
        margin=min(ratios)-1
        if black>=cfg['irrecoverable_fraction']:status[i]=3;reason[i]=REASONS['quantized_black']
        elif white>=cfg['irrecoverable_fraction']:status[i]=3;reason[i]=REASONS['white_clipped']
        elif white>cfg['maximum_white_fraction']:reason[i]=REASONS['clipping_ambiguity']
        elif min(ratios)>=1 and structural:status[i]=1;reason[i]=REASONS['local_structure']
        elif min(ratios)>=1:reason[i]=REASONS['noise_or_ambiguous_texture']
        else:reason[i]=REASONS['low_information']
        for key,value in zip(metrics,[median,contrast,relative,edge,coherence,retention,black,white,margin,residual_contrast,residual_fraction]):metrics[key][i]=value
    accepted=status==1;uncertain=status==2;rejected=status==3
    # Bounded threshold margin score, explicitly NOT a calibrated probability.
    quality=np.nan_to_num(np.clip((metrics['margin']+1)/2,0,1),nan=0).astype(np.float32)
    quality[uncertain]=np.minimum(quality[uncertain],.49);quality[rejected|~geom]=0
    assert not np.any(accepted&~geom) and np.array_equal(accepted|uncertain|rejected,geom)
    summaries=[]
    for g,name in enumerate(component_ids):
        mask=(groups==g)&geom;den=float(weights[mask].sum())
        row={'component_id':name,'geometric_visible_sample_count':int(mask.sum()),'geometric_visible_area_m2':den}
        for label,selected in [('accepted',accepted),('uncertain',uncertain),('rejected',rejected)]:
            area=float(weights[mask&selected].sum());row[label+'_sample_count']=int((mask&selected).sum());row[label+'_proxy_area_m2']=area;row[label+'_fraction_of_geometric_visible_area']=area/den if den else None
        summaries.append(row)
    summary={'schema':cfg['schema'],'capture_id':capture_id,'t_s':float(t_s),'view_id':int(view_id),'image_shape':list(rgb.shape),'source_png_sha256':source_png_sha256,'rgb_pixel_sha256':_hash_array(rgb),'geometric_mask_sha256':_hash_array(geom),'accepted_mask_sha256':_hash_array(accepted),'config':cfg,'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'patch_radius_px':radius,'component_summary':summaries,'status_codes':STATUS,'reason_codes':REASONS,'wall_s':time.perf_counter()-started,'interpretation':'Accepted means this declared RGB local-structure proxy passes at a geometrically visible sample. It is not semantic identification, calibrated defect detectability or independently validated RGB-qualified area. Smooth surfaces remain uncertain; darkness alone does not reject structured dark material.','uncertainty':'Threshold margins are diagnostics, not calibrated probabilities. Missing local contrast may reflect smooth material, shadow or exposure; no causal label is asserted.'}
    summary['quality_score_interpretation']='Float[0,1] bounded contrast/edge threshold-margin score; accepted>=0.5, uncertainty capped at0.49, rejected/unobserved0. Not a calibrated probability.'
    return {'arrays':{'status':status,'reason':reason,'accepted_mask':accepted,'uncertain_mask':uncertain,'rejected_mask':rejected,'quality':quality,'projected_uv_px':uv,**metrics},'summary':summary}


def assess_capture(rgb, *, camera_position_m, camera_rotation, intrinsics,
                   sample_positions_m, sample_normals, sample_groups,
                   sample_weights_m2, geometric_eligible, component_ids,
                   capture_id, t_s, view_id, source_png_sha256, config=None):
    """Synchronous runtime API returning campaign.contracts.CaptureAssessment.

    Rotation is camera-to-world, local -Z forward/+Y up. Intrinsics describe
    these exact RGB bytes. The caller separately binds immutable PNG and live
    acquisition provenance; no geometry or native state is modified here.
    """
    from campaign.contracts import CaptureAssessment
    result=assess_capture_detailed(rgb,camera_position_m=camera_position_m,
        camera_rotation=camera_rotation,intrinsics=intrinsics,
        sample_positions_m=sample_positions_m,sample_normals=sample_normals,
        sample_groups=sample_groups,sample_weights_m2=sample_weights_m2,
        geometric_mask=geometric_eligible,component_ids=component_ids,
        capture_id=capture_id,t_s=t_s,view_id=view_id,
        source_png_sha256=source_png_sha256,config=config)
    a=result['arrays']
    return CaptureAssessment(a['accepted_mask'],a['uncertain_mask'],
        a['rejected_mask'],a['quality'],a['reason'],result['summary']).validate(geometric_eligible)
