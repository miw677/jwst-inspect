"""Mounted RTX RGB captured inside the running native mission.

Replicator's documented delta_time=0 capture does not represent a physics step.
Every acquisition verifies the live rigid transform and velocity stayed exact.
No pose is set, replayed, interpolated, or copied into the vehicle by this module.
"""
import hashlib,json,time
from pathlib import Path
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

def configure_lighting(stage,mode):
    import carb
    from pxr import Gf,UsdGeom,UsdLux
    settings=carb.settings.get_settings()
    supplied=mode if isinstance(mode,dict) else None
    lighting={'mode':supplied.get('condition_id') if supplied else mode,'source_lights_preserved':True}
    if supplied or mode=='fixed_2k':
        config=supplied or {'condition_id':'fixed_2k','main_intensity':30000,'main_rotation':[145,-25,-35],
            'opposing_intensity':2000,'opposing_rotation':[145,-25,145],'dome_intensity':7000}
        required={'condition_id','main_intensity','main_rotation','opposing_intensity','opposing_rotation','dome_intensity'}
        if set(config)!=required:raise ValueError('Lighting configuration must exactly declare fixed condition parameters')
        for key in ['main_intensity','opposing_intensity','dome_intensity']:
            if not np.isfinite(config[key]) or config[key]<0:raise ValueError('Invalid fixed light intensity')
        for key in ['main_rotation','opposing_rotation']:
            if np.asarray(config[key]).shape!=(3,) or not np.isfinite(config[key]).all():raise ValueError('Invalid fixed light rotation')
        settings.set_bool('/rtx/scenedb/skipMostLights',False)
        for name,intensity,angles in [('Key',config['main_intensity'],config['main_rotation']),('Opposing',config['opposing_intensity'],config['opposing_rotation'])]:
            light=UsdLux.DistantLight.Define(stage,'/World/CampaignFixed'+name)
            light.CreateIntensityAttr(intensity);light.CreateAngleAttr(1.)
            UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(*angles))
        fill=UsdLux.DomeLight.Define(stage,'/World/CampaignFixedFill');fill.CreateIntensityAttr(config['dome_intensity'])
        lighting.update(config,note='Fixed declared simulated illumination; no view-dependent lighting changes')
    elif mode!='source':raise ValueError('Unknown declared lighting')
    return lighting

class LiveCapture:
    def __init__(self,plant,output,width=2464,subframes=4,lighting='fixed_2k',gate_between_captures=False,
                 capture_source='native_live_rgb',aa_mode=None,acquisition_steps=1,depth_storage='npz'):
        import omni.replicator.core as rep
        import carb,native_scene
        self.plant=plant;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.rep=rep;self.subframes=subframes;self.count=0
        if capture_source not in ['native_live_rgb','cached_render_training']:raise ValueError('Unknown capture source')
        self.capture_source=capture_source;self.gate_between_captures=bool(gate_between_captures)
        if aa_mode is not None and aa_mode not in [0,1,2,3,4]:raise ValueError('Unknown declared AA mode')
        if isinstance(acquisition_steps,bool) or int(acquisition_steps)!=acquisition_steps or acquisition_steps<1:raise ValueError('Invalid fixed acquisition steps')
        self.acquisition_steps=int(acquisition_steps)
        if depth_storage not in ['npz','delta_byte_zlib_v1']:raise ValueError('Unknown depth storage mode')
        self.depth_storage=depth_storage
        settings=carb.settings.get_settings();settings.set('/omni/replicator/captureOnPlay',False)
        if aa_mode is not None:settings.set_int('/rtx/post/aa/op',aa_mode)
        # Prospective explicit RTPT arm, separate from historical RaytracedLighting. Same settings used/read back
        # by the preserved node paired-render implementation. No physics,
        # camera, lighting, cadence, quality or actor input changes here.
        self.renderer_expected = {
            '/rtx/rendermode': 'RealTimePathTracing',
            '/rtx/pathtracing/spp': 64,
            '/rtx/pathtracing/totalSpp': 64,
            '/rtx/pathtracing/maxBounces': 3,
            '/rtx/pathtracing/optixDenoiser/enabled': True,
            '/rtx/post/aa/op': 4,
            '/rtx/post/dlss/execMode': 0,
        }
        for key, value in self.renderer_expected.items():
            settings.set(key, value)
        if {key: settings.get(key) for key in self.renderer_expected} != self.renderer_expected:
            raise RuntimeError('Requested explicit RTPT renderer configuration did not read back exactly')
        self.lighting=configure_lighting(plant.stage,lighting)
        self.camera,self.mount=native_scene.mount_camera(plant.stage,plant.spec)
        native_width,native_height=plant.spec['camera']['resolution_pixels'];height=round(width*native_height/native_width)
        self.size=(width,height);k=np.asarray(plant.spec['camera']['intrinsics_pixels'],float)
        self.intrinsics={'fx':float(k[0,0]*width/native_width),'fy':float(k[1,1]*height/native_height),'cx':float(k[0,2]*width/native_width),'cy':float(k[1,2]*height/native_height),'width':width,'height':height}
        self.product=rep.create.render_product(str(self.camera.GetPath()),self.size)
        self.rgb=rep.AnnotatorRegistry.get_annotator('rgb');self.rgb.attach([self.product])
        self.params=rep.AnnotatorRegistry.get_annotator('CameraParams');self.params.attach([self.product])
        self.reference=rep.AnnotatorRegistry.get_annotator('ReferenceTime');self.reference.attach([self.product])
        self.depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');self.depth.attach([self.product])
        # NVIDIA's documented physics-only interval pattern: render only when
        # acquiring a frame, with identical explicit orchestrator subframes.
        if self.gate_between_captures:self.product.hydra_texture.set_updates_enabled(False)
        self.settings=settings

    def capture(self,**context):
        from PIL import Image
        from control import rotation
        import omni.timeline
        before=self.plant.state();timeline=omni.timeline.get_timeline_interface()
        timeline_before=timeline.get_current_time();playing_before=timeline.is_playing();start=time.monotonic()
        renderer_before = {key: self.settings.get(key) for key in self.renderer_expected}
        if renderer_before != self.renderer_expected:
            raise RuntimeError('explicit RTPT renderer settings changed before capture')
        render_start = time.monotonic()
        self.product.hydra_texture.set_updates_enabled(True)
        try:
            for _ in range(self.acquisition_steps):
                self.rep.orchestrator.step(rt_subframes=self.subframes,delta_time=0.,pause_timeline=False,wait_for_render=True)
        finally:
            if self.gate_between_captures:self.product.hydra_texture.set_updates_enabled(False)
        render_wall_s = time.monotonic()-render_start
        renderer_after = {key: self.settings.get(key) for key in self.renderer_expected}
        if renderer_after != self.renderer_expected:
            raise RuntimeError('explicit RTPT renderer settings changed during capture')
        after=self.plant.state()
        if before!=after or not timeline.is_playing():
            failure={'native_state_before':before,'native_state_after':after,
                'timeline_playing_before':playing_before,'timeline_playing_after':timeline.is_playing(),
                'timeline_before_s':timeline_before,'timeline_after_s':timeline.get_current_time(),
                'context':serial(context),'ledger_credit_allowed':False}
            (self.output/f'{self.count:06d}-acquisition-failure.json').write_text(json.dumps(failure,indent=2))
            raise RuntimeError('RGB acquisition changed native rigid state or paused mission')
        image=np.asarray(self.rgb.get_data()).copy()
        if image.shape[:2]!=(self.size[1],self.size[0]) or image.ndim!=3 or image.shape[2]<3 or image.dtype!=np.uint8:raise RuntimeError('Invalid native RGB image')
        image=np.ascontiguousarray(image[...,:3]);parameters=serial(self.params.get_data())
        position,_,_=self.plant.camera_pose();camera_rotation=rotation(before['actual_quaternion_wxyz'])@self.plant.camera_to_body
        validation=validate_camera_parameters(parameters,position,camera_rotation,self.intrinsics)
        name=f'{self.count:06d}';png=self.output/(name+'.png');Image.fromarray(image).save(png)
        depth=np.asarray(self.depth.get_data()).copy()
        if depth.shape!=(self.size[1],self.size[0]) or depth.dtype!=np.float32:raise RuntimeError('Invalid aligned native depth')
        storage_receipt=None
        if self.depth_storage=='delta_byte_zlib_v1':
            from campaign.depth_storage import save_depth,load_depth
            depth_path=self.output/(name+'-depth.depthz')
            storage_receipt=save_depth(depth_path,depth)
            decoded=load_depth(depth_path)
            # Exact bit identity includes NaN payloads and signed zero. This
            # check completes before any assessment can consume the file.
            if decoded.dtype!=depth.dtype or decoded.shape!=depth.shape or decoded.tobytes()!=depth.tobytes():
                raise RuntimeError('Lossless depth readback differs from current in-memory native float32')
            if storage_receipt['raw_sha256']!=hashlib.sha256(depth.tobytes()).hexdigest():
                raise RuntimeError('Depth receipt does not bind current in-memory native float32')
        else:
            depth_path=self.output/(name+'-depth.npz');np.savez_compressed(depth_path,depth_m=depth)
        metadata={'schema':'campaign-live-rgb-v1','capture_index':self.count,'t_s':before['t_s'],
            'source':self.capture_source,'native_mission_evidence':self.capture_source=='native_live_rgb','synthetic_fixture':False,
            'image':png.name,'image_sha256':hashlib.sha256(png.read_bytes()).hexdigest(),
            'depth':depth_path.name,'depth_sha256':hashlib.sha256(depth_path.read_bytes()).hexdigest(),
            'depth_units':'meters along camera forward axis; zero means no surface/infinity',
            'depth_scope':'Aligned simulator geometry diagnostic, not RGB; context records assessor version and its use',
            'native_state_before':before,'native_state_after':after,'physical_state_unchanged':True,
            'camera_position_m':position.tolist(),'camera_to_world_rotation':camera_rotation.tolist(),
            'intrinsics':self.intrinsics,'render_camera_parameters':parameters,'render_reference_time':serial(self.reference.get_data()),
            'camera_parameter_validation':validation,
            'camera_mount':self.mount,'camera_usd_attributes':{str(a.GetName()):str(a.Get()) for a in self.camera.GetPrim().GetAttributes()},
            'timeline_before_s':timeline_before,'timeline_after_s':timeline.get_current_time(),'timeline_playing_before':playing_before,
            'rt_subframes':self.subframes,'lighting':self.lighting,'wall_s':time.monotonic()-start,
            'acquisition_render_steps':self.acquisition_steps,
            'renderer_protocol': 'native-onboard-explicit-RTPT-renderer-only-v1',
            'renderer_requested': 'RealTimePathTracing',
            'renderer_settings_before': renderer_before,
            'renderer_settings_after': renderer_after,
            'render_acquisition_wall_s': render_wall_s,
            'sample_budget': {
                'configured_spp_per_frame': 64,
                'configured_accumulation_cap_spp': 64,
                'configured_max_bounces': 3,
                'denoiser_enabled': True,
                'completed_sample_count': None,
                'interpretation': 'Exact renderer setting readbacks, not an independent completed-sample counter. Four acquisition calls and four subframes do not establish a completed unique-sample count.',
                'accumulation_policy': 'Unchanged renderer camera/scene-change reset behavior; no manual pose, reset or temporal-history workaround.',
            },
            'anti_aliasing_mode':self.settings.get('/rtx/post/aa/op'),
            'dlss_execution_mode':self.settings.get('/rtx/post/dlss/execMode'),
            'render_product_updates':('Enabled only around synchronous zero-time acquisition; disabled during native physics intervals'
                                      if self.gate_between_captures else 'Enabled throughout native physics and capture, matching original live baseline'),
            'tonemapping':serial(self.settings.get('/rtx/post/tonemap')),'histogram':serial(self.settings.get('/rtx/post/histogram')),
            'context':serial(context)}
        if storage_receipt is not None:
            metadata.update(depth_storage=storage_receipt,depth_in_memory_roundtrip_verified=True)
        (self.output/(name+'.json')).write_text(json.dumps(metadata,indent=2))
        if not validation['passed']:raise RuntimeError('Actual rendered camera parameters differ from native pose or scoring projection')
        image.setflags(write=False);self.count+=1
        return image,metadata
