"""Private Sim6.1 composition of the published complete scene and vehicle."""
from pathlib import Path
import torch
from pxr import Gf,Usd,UsdGeom,UsdPhysics,PhysxSchema,Sdf
import omni.usd
import yaml
from cuda_geometry import EXCLUDED

SCENE=Path('/data/shared/assets/digital_twin/mission_scene/versions/v2/mission_scene_v2.usda')
SPEC=Path('/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_spec.yaml')


def compose(app,output,position,quaternion,physical=False):
    wrapper=output/('physical-session.usda' if physical else 'render-session.usda')
    stage=Usd.Stage.CreateNew(str(wrapper));stage.GetRootLayer().subLayerPaths.append(str(SCENE))
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));stage.GetRootLayer().Save()
    context=omni.usd.get_context();context.open_stage(str(wrapper));app.update();stage=context.get_stage()
    spec=yaml.safe_load(SPEC.read_text()); body=stage.GetPrimAtPath('/World/Inspector')
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render]).ComputeUntransformedBound(body).ComputeAlignedRange()
    size,center=bounds.GetSize(),bounds.GetMidpoint()
    xform=UsdGeom.Xformable(body);xform.ClearXformOpOrder()
    # Reuse inherited properties of these names after clearing their order.
    translate=xform.AddTranslateOp();orient=xform.AddOrientOp()
    set_pose(translate,orient,position,quaternion)
    changes={'target_colliders':0,'disabled_joints':[],'disabled_child_rigid_bodies':[]}
    if physical:
        for prim in Usd.PrimRange(body):
            if prim!=body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                changes['disabled_child_rigid_bodies'].append(str(prim.GetPath()))
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False);changes['disabled_joints'].append(str(prim.GetPath()))
        collider=UsdGeom.Cube.Define(stage,'/World/Inspector/InspectionCollision')
        collider.CreateSizeAttr(1.);collider.AddTranslateOp().Set(center);collider.AddScaleOp().Set(size)
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide);UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(body).CreateRigidBodyEnabledAttr(True)
        api=PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        api.CreateEnableGyroscopicForcesAttr(True);api.CreateSleepThresholdAttr(0.)
        api.CreateLinearDampingAttr(0.);api.CreateAngularDampingAttr(0.)
        mass=UsdPhysics.MassAPI.Apply(body)
        inertia=torch.tensor(spec['mass']['inertia_wet_com_body_kg_m2'],device='cuda',dtype=torch.float64)
        moments,axes=torch.linalg.eigh(inertia)
        if torch.linalg.det(axes)<0: axes[:,0]*=-1
        qq=Gf.Matrix3d(*axes.T.flatten().cpu().tolist()).ExtractRotation().GetQuat()
        mass.CreateMassAttr(spec['mass']['initial_wet_kg'])
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*spec['mass']['center_of_mass_wet_body_m']))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.float().cpu().tolist()))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(qq.GetReal(),Gf.Vec3f(qq.GetImaginary())))
        while True:
            instances=[p for p in Usd.PrimRange(stage.GetPrimAtPath('/World')) if p.IsInstance()]
            if not instances:break
            for prim in instances:prim.SetInstanceable(False)
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World')):
            if str(prim.GetPath()).removeprefix('/World/').split('/')[0] in EXCLUDED:continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility()!=UsdGeom.Tokens.invisible:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
                changes['target_colliders']+=1
        if changes['target_colliders']!=1600:raise RuntimeError('Current target collision membership changed')
    return stage,spec,translate,orient,{'size_m':list(size),'center_m':list(center),'changes':changes}


def set_pose(translate,orient,position,quaternion):
    translate.Set(Gf.Vec3d(*position))
    orient.Set(Gf.Quatf(quaternion[0],Gf.Vec3f(*quaternion[1:])))


def mount_camera(stage,spec):
    mount=next(m for m in spec['camera']['mounts'] if m['name']=='PortNavigation')
    physical=mount['source_prim'].replace('/World/VeritasH','/World/Inspector')
    if not stage.GetPrimAtPath(physical):raise ValueError('Camera hardware missing')
    camera=UsdGeom.Camera.Define(stage,'/World/Inspector/PortNavigationCamera')
    matrix=Gf.Matrix4d(1);rr=mount['camera_to_body_rotation']
    matrix.SetRotate(Gf.Matrix3d(*[float(rr[col][row]) for row in range(3) for col in range(3)]))
    matrix.SetTranslateOnly(Gf.Vec3d(*mount['position_body_m']))
    UsdGeom.Xformable(camera).AddTransformOp().Set(matrix)
    optics=spec['camera'];width,height=optics['resolution_pixels']
    camera.CreateFocalLengthAttr(optics['focal_length_m']*10)
    camera.CreateHorizontalApertureAttr(width*optics['pixel_pitch_m']*10)
    camera.CreateVerticalApertureAttr(height*optics['pixel_pitch_m']*10)
    camera.CreateClippingRangeAttr(Gf.Vec2f(optics['resolved']['near_clip_m'],optics['resolved']['far_clip_m']))
    camera.CreateFocusDistanceAttr(optics['resolved']['focus_distance_m'])
    for n,v in [('time',optics['resolved']['exposure_s']),('iso',optics['resolved']['iso']),('fStop',optics['resolved']['f_number'])]:
        camera.GetPrim().CreateAttribute('exposure:'+n,Sdf.ValueTypeNames.Float).Set(v)
    camera.GetPrim().SetCustomDataByKey('inspection_mount_source',physical)
    return camera,mount
