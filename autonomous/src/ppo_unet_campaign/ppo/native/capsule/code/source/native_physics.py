"""Explicit common native physics settings for flight and contact fixtures."""
from pxr import UsdPhysics,PhysxSchema


def configure(world,stage,solver_type):
    if solver_type not in ('PGS','TGS'):raise ValueError('Declare native solver type')
    physics=world.get_physics_context()
    physics.set_gravity(0.);physics.enable_gpu_dynamics(True);physics.set_broadphase_type('GPU')
    scenes=[PhysxSchema.PhysxSceneAPI(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes)!=1:raise RuntimeError('Exactly one native physics scene required')
    scene=scenes[0];scene.CreateSolverTypeAttr(solver_type);scene.CreateEnableStabilizationAttr(False)
    actual={'solver_type':scene.GetSolverTypeAttr().Get(),
            'gpu_dynamics':scene.GetEnableGPUDynamicsAttr().Get(),
            'broadphase_type':scene.GetBroadphaseTypeAttr().Get(),
            'energy_stabilization':scene.GetEnableStabilizationAttr().Get()}
    if actual!={'solver_type':solver_type,'gpu_dynamics':True,'broadphase_type':'GPU','energy_stabilization':False}:
        raise RuntimeError('Native authored physics contract differs: '+str(actual))
    return actual
