"""Retain every native physics-step pose and conservative swept collision bounds."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

from native_abort_observer import write


def inventory(environment):
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    inspector = str(environment._inspector.root_view.prim_paths[0])
    colliders = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        ancestors = []
        parent = prim
        while parent and not parent.IsPseudoRoot():
            if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                ancestors.append({'path':str(parent.GetPath()),'enabled':UsdPhysics.RigidBodyAPI(parent).GetRigidBodyEnabledAttr().Get()})
            parent = parent.GetParent()
        colliders.append({'path':str(prim.GetPath()),'inspector':str(prim.GetPath()).startswith(inspector+'/') or str(prim.GetPath())==inspector,
                          'enabled':UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
                          'lower':list(bound.GetMin()),'upper':list(bound.GetMax()),'rigid_ancestors':ancestors,
                          'approximation':prim.GetAttribute('physics:approximation').Get()})
    settings = []
    for prim in stage.Traverse():
        values = {a.GetName():a.Get() for a in prim.GetAttributes() if 'ccd' in a.GetName().lower()}
        if values:
            settings.append({'path':str(prim.GetPath()),'attributes':values})
    origin = UsdGeom.Xformable(stage.GetPrimAtPath(inspector)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    return {'colliders':colliders,'ccd_attributes':settings,'inspector_path':inspector,'inspector_bound_origin':list(origin)}


class CollisionTrace:
    def __init__(self, environment, output):
        self.environment, self.output = environment, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if environment._physics_handles_decimation:
            raise ValueError('Collision trace requires one exposed simulator call per physics step')
        self.scene = inventory(environment)
        write(self.output/'colliders.json',self.scene)
        self.original = environment.sim.step
        self.file = (self.output/'physics.csv.partial').open('x',newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['physics_step','x','y','z','qx','qy','qz','qw'])
        self.count = 0
        self.closed = False
        self.capture()
        environment.sim.step = self.step

    def capture(self):
        pose = self.environment._inspector.root_view.get_transforms().numpy().tolist()
        if len(pose)!=1:
            raise ValueError('Collision trace requires one native body')
        index = int(self.environment.sim.get_physics_step_count())
        self.writer.writerow([index,*pose[0]])
        self.file.flush()
        self.count += 1

    def step(self, *args, **kwargs):
        result = self.original(*args, **kwargs)
        self.capture()
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.environment.sim.step = self.original
        self.file.close()
        (self.output/'physics.csv.partial').replace(self.output/'physics.csv')
        write(self.output/'colliders-end.json',inventory(self.environment))
        write(self.output/'trace.json',{'samples':self.count,'physics_dt_s':self.environment.physics_dt,
              'decimation':self.environment.cfg.decimation,'physics_sha256':hashlib.sha256((self.output/'physics.csv').read_bytes()).hexdigest(),
              'initial_colliders_sha256':hashlib.sha256((self.output/'colliders.json').read_bytes()).hexdigest(),
              'final_colliders_sha256':hashlib.sha256((self.output/'colliders-end.json').read_bytes()).hexdigest(),
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def audit(output, device):
    import torch

    output = Path(output)
    scene = json.loads((output/'colliders.json').read_text())
    end = json.loads((output/'colliders-end.json').read_text())
    trace = json.loads((output/'trace.json').read_text())
    with (output/'physics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    poses = torch.tensor([[float(row[k]) for k in ('x','y','z')] for row in rows],device=device,dtype=torch.float64)
    enabled = [c for c in scene['colliders'] if c['enabled']]
    body = [c for c in enabled if c['inspector']]
    target = [c for c in enabled if not c['inspector']]
    if not body or not target or not torch.isfinite(poses).all():
        raise ValueError('Collision trace lacks finite body or target evidence')
    corners = torch.tensor([point for c in body for point in itertools.product(*zip(c['lower'],c['upper']))],device=device,dtype=torch.float64)
    radius = torch.linalg.vector_norm(corners-torch.tensor(scene['inspector_bound_origin'],device=device,dtype=torch.float64),dim=1).max()
    bounds = torch.tensor([[c['lower'],c['upper']] for c in target],device=device,dtype=torch.float64)
    if not torch.isfinite(bounds).all() or not torch.isfinite(radius):
        raise ValueError('Collision bounds are nonfinite')
    low = torch.minimum(poses[:-1],poses[1:])[:,None,:]
    high = torch.maximum(poses[:-1],poses[1:])[:,None,:]
    gap = torch.maximum(torch.maximum(bounds[None,:,0]-high,low-bounds[None,:,1]),torch.zeros((),device=device))
    clearance = torch.linalg.vector_norm(gap,dim=-1)-radius
    static = all(not c['rigid_ancestors'] for c in target)
    unchanged = target == [c for c in end['colliders'] if c['enabled'] and not c['inspector']]
    contiguous = all(int(b['physics_step'])==int(a['physics_step'])+1 for a,b in zip(rows,rows[1:]))
    result = {'schema':'g2_native_collision_trace_v1','trace':trace,'samples':len(rows),'segments':len(rows)-1,
              'target_colliders':len(target),'inspector_colliders':len(body),'inspector_bound_radius_m':float(radius),
              'minimum_swept_bound_clearance_m':float(clearance.min()),'unresolved_segment_shape_pairs':int((clearance<=0).sum()),
              'physics_indices_contiguous':contiguous,'target_static':static,'target_bounds_unchanged':unchanged,
              'linear_swept_bounds_clear':bool((clearance>0).all()) and contiguous and static and unchanged,
              'continuous_collision_safety_validated':False,
              'qualification':'Conservative bounding-sphere against collider AABBs for linear interpolants of every physics-step pose; between-step curvature and engine contact/CCD qualification remain separate'}
    write(output/'audit.json',result)
    print(f'Native collision audit result={result}',flush=True)
    return result
