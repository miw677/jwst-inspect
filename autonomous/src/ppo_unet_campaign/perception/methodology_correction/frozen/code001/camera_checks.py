import numpy as np
def serial(value):
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    return str(value)

def validate_camera_parameters(parameters,position,rotation,intrinsics):
    """Check fixed USD row-vector world-to-camera convention against live state.

    This is validation only; it never moves the camera or selects a transform.
    Also project nine independent camera-space points through renderer matrices
    and compare their pixels with the calibrated pinhole scoring model.
    """
    view=np.asarray(parameters['cameraViewTransform'],float).reshape(4,4)
    projection=np.asarray(parameters['cameraProjection'],float).reshape(4,4)
    expected=np.eye(4);expected[:3,:3]=rotation;expected[3,:3]=-np.asarray(position)@rotation
    local=np.array([[x,y,-10.] for x in [-1.,0.,1.] for y in [-1.,0.,1.]])
    world=local@np.asarray(rotation).T+position
    clip=np.c_[world,np.ones(len(world))]@view@projection
    ndc=clip[:,:2]/clip[:,3,None]
    pixels=np.c_[(ndc[:,0]+1)*intrinsics['width']/2,(1-ndc[:,1])*intrinsics['height']/2]
    calibrated=np.c_[intrinsics['fx']*local[:,0]/-local[:,2]+intrinsics['cx'],
                     -intrinsics['fy']*local[:,1]/-local[:,2]+intrinsics['cy']]
    error=float(np.max(np.abs(pixels-calibrated)))
    transform_error=float(np.max(np.abs(view-expected)))
    valid=(np.isfinite(view).all() and np.isfinite(projection).all()
           and np.allclose(view,expected,rtol=0,atol=1e-4) and error<.002
           and list(parameters['renderProductResolution'])==[intrinsics['width'],intrinsics['height']]
           and parameters['cameraModel']=='pinhole')
    return {'passed':bool(valid),'world_to_camera_convention':'USD row vectors; R in upper-left, -position@R in last row',
            'max_view_transform_absolute_error':transform_error,'max_projection_pixel_error':error,
            'view_transform_tolerance':1e-4,'projection_pixel_tolerance':.002,'test_points':9}

