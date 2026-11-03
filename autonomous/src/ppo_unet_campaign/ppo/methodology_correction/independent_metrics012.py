"""CPU pixel/camera/selection arithmetic for actual incoming study evidence.

No I/O, model load, inference, renderer or permissive acceptance defaults.
Missing/absent classes remain explicit. Callers bind actual source hashes and
the frozen engineering contract; these functions do not grant qualification.
"""
import numpy as np
from PIL import Image

def _rgb(a):
    a=np.asarray(a)
    assert a.ndim==3 and a.shape[2]==3 and a.dtype==np.uint8
    return a

def _gt(a):
    a=np.asarray(a);assert a.ndim==2 and a.dtype==np.uint8
    assert set(np.unique(a)).issubset(set(range(10))|{255})
    return a

def rgb_regions(a,b,gt):
    a=_rgb(a);b=_rgb(b);gt=_gt(gt);assert a.shape==b.shape and a.shape[:2]==gt.shape
    diff=np.abs(a.astype(np.int16)-b.astype(np.int16));out={}
    masks=[('body',(gt>0)&(gt<9)),('background',gt==0)]+[(str(c),gt==c) for c in range(1,10)]
    for key,mask in masks:
        n=int(mask.sum())
        if not n:out[key]={'pixels':0,'MAE_counts':None,'P99_counts':None,'hard_gate_pass':None};continue
        d=diff[mask];mae=float(d.mean(dtype=np.float64));p99=float(np.percentile(d,99));passed=(mae<=2 and p99<=20) if key=='body' else mae<=3 if key!='background' else None
        out[key]={'pixels':n,'MAE_counts':mae,'P99_counts':p99,'hard_gate_pass':passed}
    return out

def exact_input_pair(a,b,gt,width=1920,height=1080):
    a=_rgb(a);b=_rgb(b);gt=_gt(gt);assert a.shape==b.shape and a.shape[:2]==gt.shape
    h,w=gt.shape;scale=min(width/w,height/h);nw,nh=round(w*scale),round(h*scale);left,top=(width-nw)//2,(height-nh)//2;images=[]
    for rgb in [a,b]:
        im=Image.new('RGB',(width,height),0);im.paste(Image.fromarray(rgb).resize((nw,nh),Image.Resampling.BICUBIC),(left,top));images.append(np.asarray(im))
    target=np.full((height,width),255,np.uint8);target[top:top+nh,left:left+nw]=np.asarray(Image.fromarray(gt).resize((nw,nh),Image.Resampling.NEAREST))
    disappearing=[c for c in range(1,10) if np.any(gt==c) and not np.any(target==c)]
    return images[0],images[1],target,{'letterbox':[left,top,nw,nh],'padding_pixels_ignored':int((target==255).sum()),'native_visible_classes_disappearing':disappearing}

def hdr_regions(a,b,gt):
    gt=_gt(gt);a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape and a.shape[:2]==gt.shape and a.shape[2]>=3
    assert np.isfinite(a).all() and np.isfinite(b).all();out={}
    for key,mask in [('body',(gt>0)&(gt<9)),('background',gt==0)]+[(str(c),gt==c) for c in range(1,10)]:
        n=int(mask.sum())
        if not n:out[key]={'pixels':0,'relative_L1':None,'absolute_mean_RGB_change':None,'hard_gate_pass':None,'old10percent_sensitivity_pass':None,'proposed15percent_sensitivity_pass':None};continue
        av=a[mask,:3].astype(np.float64);bv=b[mask,:3].astype(np.float64);delta=np.abs(av-bv);den=float(np.abs(bv).sum());rel=float(delta.sum()/max(1e-6,den))
        out[key]={'pixels':n,'reference_abs_RGB_sum':den,'relative_L1':rel,'absolute_mean_RGB_change':float(delta.mean()),
          'hard_gate_pass':rel<=.05 if key=='body' else None,
          'old10percent_sensitivity_pass':rel<=.10 if key not in ['body','background'] else None,
          'proposed15percent_sensitivity_pass':rel<=.15 if key not in ['body','background'] else None}
    return out

def decoded_pair(a,b,ga,gb,ha,hb):
    ga=_gt(ga);gb=_gt(gb);assert ga.shape==gb.shape
    native=rgb_regions(a,b,gb);ia,ib,ig,info=exact_input_pair(a,b,gb);model=rgb_regions(ia,ib,ig);linear=hdr_regions(ha,hb,gb)
    mismatch=int(np.count_nonzero(ga!=gb));passed=not mismatch and linear['body']['hard_gate_pass'] is True and all(r['hard_gate_pass'] is not False for r in native.values()) and all(r['hard_gate_pass'] is not False for r in model.values())
    return {'GT_mismatch_pixels':mismatch,'native_RGB':native,'model_input_RGB':model,'model_input':info,'HDR':linear,'retained_pair_numeric_hard_gates_pass':passed,'component_HDR_is_diagnostic_only':True,'full_qualification':False}

def confusion(gt,prediction):
    gt=_gt(gt);prediction=np.asarray(prediction);assert prediction.shape==gt.shape and prediction.dtype==np.uint8 and np.all(prediction<10)
    valid=gt!=255;return np.bincount(10*gt[valid].astype(np.int64)+prediction[valid].astype(np.int64),minlength=100).reshape(10,10)

def summary(cm,require_core=True):
    c=np.asarray(cm);assert c.shape==(10,10) and np.issubdtype(c.dtype,np.integer) and np.all(c>=0)
    target=c.sum(1);pred=c.sum(0);diag=np.diag(c);union=target+pred-diag
    iou=[float(diag[k]/union[k]) if union[k] else None for k in range(10)]
    recall=[float(diag[k]/target[k]) if target[k] else None for k in range(10)]
    precision=[float(diag[k]/pred[k]) if pred[k] else None for k in range(10)]
    core_present=all(iou[k] is not None for k in [1,3,4])
    if require_core:assert core_present
    total=int(c.sum());fg=int(target[1:9].sum())
    return {'core':float(np.mean([iou[k] for k in [1,3,4]])) if core_present else None,'bus':iou[4],'IoU_per_class':iou,'recall_per_class':recall,'precision_per_class':precision,
      'GT_support':target.tolist(),'prediction_support':pred.tolist(),'valid_pixels':total,'pixel_accuracy':float(diag.sum()/total) if total else None,
      'background_predicted_nonbackground_fraction':float(c[0,1:].sum()/target[0]) if target[0] else None,
      'background_predicted_sunshield_fraction':float(c[0,3]/target[0]) if target[0] else None,
      'target_predicted_background_fraction':float(c[1:9,0].sum()/fg) if fg else None}

def camera_check(parameters,pose):
    R=np.asarray(pose['camera_to_world_rotation']);origin=np.asarray(pose['camera_position_m']);k=pose['intrinsics'];view=np.asarray(parameters['cameraViewTransform']).reshape(4,4);proj=np.asarray(parameters['cameraProjection']).reshape(4,4)
    expected=np.eye(4);expected[:3,:3]=R;expected[3,:3]=-origin@R;matrix_error=float(np.abs(view-expected).max());errors=[]
    for x in [-.1,0,.1]:
        for y in [-.1,0,.1]:
            clip=np.append(origin+R@np.array([10*x,10*y,-10.]),1)@view@proj;ndc=clip[:3]/clip[3];pixel=np.array([(ndc[0]+1)*k['width']/2,(1-ndc[1])*k['height']/2]);want=np.array([k['cx']+k['fx']*x,k['cy']-k['fy']*y]);errors.append(float(np.abs(pixel-want).max()))
    units=float(parameters['metersPerSceneUnit']);return {'matrix_max_error':matrix_error,'nine_point_max_pixel_error':max(errors),'metersPerSceneUnit':units,'original_tolerances_pass':matrix_error<=1e-4 and max(errors)<=.002 and units==1}

def audit_selection(history,freeze,epochs=30,updates=1950):
    assert len(history)==epochs and [r['epoch'] for r in history]==list(range(1,epochs+1));assert history[-1]['updates']==updates and freeze['updates']==updates and freeze['epochs']==epochs
    keys=[]
    for row in history:
        got=summary(np.asarray(row['validation']['confusion'],np.int64));reported=row['validation']['summary'];assert abs(got['core']-reported['core'])<1e-12 and abs(got['bus']-reported['bus'])<1e-12
        key=(got['core'],got['bus'],-row['epoch']);assert tuple(row['selection_key'])==key;keys.append(key)
    chosen=history[max(range(len(keys)),key=lambda j:keys[j])];assert chosen['epoch']==freeze['selected_epoch'] and chosen['checkpoint_sha256']==freeze['weights_sha256']
    return {'all_epoch_metrics_recomputed':True,'epochs':epochs,'updates':updates,'selected_epoch':chosen['epoch'],'own_domain_core_bus_earliest_selection_match':True}
