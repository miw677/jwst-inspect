"""Record actual PhysX shapes, CCD settings and contacts with a real-scene positive control."""
import json
import os
from pathlib import Path

from native_abort_observer import write
from native_collision_trace import CollisionTrace


def configure(stage):
    import carb.settings
    from pxr import UsdPhysics, PhysxSchema

    carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
    speculative = os.environ.get('G2_CONTACT_SPECULATIVE_CCD','1')
    if speculative not in ('0','1'):
        raise ValueError('Speculative CCD must be zero or one')
    threshold = float(os.environ.get('G2_CONTACT_THRESHOLD','0'))
    if not 0 <= threshold < float('inf'):
        raise ValueError('Contact threshold must be finite and nonnegative')
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(threshold)
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateEnableSpeculativeCCDAttr().Set(speculative=='1')


def engine_snapshot(environment):
    import carb.settings
    import omni.usd
    from omni.physx import get_physxunittests_interface

    stage = omni.usd.get_context().get_stage()
    properties = []
    for prim in stage.Traverse():
        values = {a.GetName():a.Get() for a in prim.GetAttributes() if any(name in a.GetName().lower() for name in ('ccd','contactreport','enablegpudynamics'))}
        if values:
            properties.append({'path':str(prim.GetPath()),'attributes':values})
    return {'engine_shape_statistics':get_physxunittests_interface().get_physics_stats(),
            'properties':properties,'disable_contact_processing':carb.settings.get_settings().get('/physics/disableContactProcessing'),
            'requested_scene_ccd':bool(environment.cfg.sim.physics.enable_ccd)}


class ContactTrace(CollisionTrace):
    def __init__(self, environment, output):
        from omni.physx import get_physx_simulation_interface, get_physx_property_query_interface
        from pxr import PhysicsSchemaTools, UsdUtils
        import omni.usd

        output = Path(output)
        output.mkdir(parents=True,exist_ok=True)
        self.contact_file = (output/'contacts.jsonl').open('x')
        self.contact_interface = get_physx_simulation_interface()
        self.headers = self.inspector_headers = self.contact_steps = 0
        self.query = {'finished':False,'colliders':[]}
        self.tensor_contacts = 0
        self.tensor_view = None
        self.pending_events = []
        self.subscription = self.contact_interface.subscribe_contact_report_events(self.receive)
        super().__init__(environment,output)
        import omni.physics.tensors as tensors
        self.tensor_sim = tensors.create_simulation_view('torch')
        self.filters = [c['path'] for c in self.scene['colliders'] if c['enabled'] and not c['inspector']]
        self.capacity = int(os.environ.get('G2_CONTACT_BUFFER_CAPACITY','4096'))
        if self.capacity<=0:
            raise ValueError('Contact buffer capacity must be positive')
        self.tensor_view = self.tensor_sim.create_rigid_contact_view(self.scene['inspector_path'],filter_patterns=self.filters,max_contact_data_count=self.capacity)
        write(output/'engine-start.json',engine_snapshot(environment))
        stage = omni.usd.get_context().get_stage()
        def collider(response):
            self.query['colliders'].append({'result':str(response.result),'path':str(PhysicsSchemaTools.intToSdfPath(response.path_id)),
                'aabb_local_min':list(response.aabb_local_min),'aabb_local_max':list(response.aabb_local_max),
                'local_pos':list(response.local_pos),'local_rot':list(response.local_rot),'volume':response.volume})
        def finished():
            self.query['finished']=True
        get_physx_property_query_interface().query_prim(stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt(),
            prim_id=PhysicsSchemaTools.sdfPathToInt(stage.GetPrimAtPath(self.scene['inspector_path']).GetPath()),
            collider_fn=collider,finished_fn=finished)

    def capture(self):
        from pxr import PhysicsSchemaTools

        super().capture()
        if self.count==1:
            return
        import torch

        forces, points, normals, distances, counts, starts = self.tensor_view.get_contact_data(dt=self.environment.physics_dt)
        total = int(counts.sum())
        if total>=self.capacity:
            raise ValueError('Contact data capacity reached; evidence may be truncated')
        patches = []
        for sensor, target in torch.nonzero(counts,as_tuple=False).tolist():
            start, count = int(starts[sensor,target]), int(counts[sensor,target])
            patches.append({'target':self.filters[target],'count':count,'normal_force_n':forces[start:start+count].tolist(),
                            'position':points[start:start+count].tolist(),'normal':normals[start:start+count].tolist(),
                            'separation':distances[start:start+count].tolist()})
        net_force = self.tensor_view.get_net_contact_forces(dt=self.environment.physics_dt).tolist()
        self.tensor_contacts += total
        events, self.pending_events = self.pending_events, []
        self.headers += len(events)
        self.contact_steps += 1
        self.contact_file.write(json.dumps({'physics_step':int(self.environment.sim.get_physics_step_count()),'events':events,'tensor_patches':patches,'net_force_n':net_force},allow_nan=False)+'\n')
        self.contact_file.flush()

    def receive(self, headers, data):
        from pxr import PhysicsSchemaTools

        events = []
        for header in headers:
            row = {'type':str(header.type),'actor0':str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                   'actor1':str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                   'collider0':str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                   'collider1':str(PhysicsSchemaTools.intToSdfPath(header.collider1)),'contacts':[]}
            for index in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data):
                point = data[index]
                row['contacts'].append({'position':list(point.position),'normal':list(point.normal),
                                        'impulse':list(point.impulse),'separation':point.separation})
            self.inspector_headers += int(self.scene['inspector_path'] in (row['actor0'],row['actor1']))
            events.append(row)
        self.pending_events.extend(events)

    def close(self):
        if self.closed:
            return
        try:
            super().close()
        finally:
            self.subscription = None
            self.contact_file.close()
            write(self.output/'engine-end.json',engine_snapshot(self.environment))
            write(self.output/'engine-collider-query.json',self.query)
            write(self.output/'contacts-summary.json',{'physics_intervals':self.contact_steps,'headers':self.headers,
                  'inspector_headers':self.inspector_headers,'tensor_contact_points':self.tensor_contacts,'contact_buffer_capacity':self.capacity,'continuous_collision_safety_validated':False})


def positive_control(environment, output):
    import torch
    from native_collision_trace import inventory

    output = Path(output)
    shapes = [c for c in inventory(environment)['colliders'] if c['enabled'] and not c['inspector'] and c['approximation']=='boundingCube']
    shapes.sort(key=lambda c:-(c['upper'][0]-c['lower'][0])*(c['upper'][1]-c['lower'][1])*(c['upper'][2]-c['lower'][2]))
    rank = int(os.environ.get('G2_CONTACT_CONTROL_RANK','0'))
    steps = int(os.environ.get('G2_CONTACT_CONTROL_STEPS','5'))
    if not 0<=rank<len(shapes) or steps<=0:
        raise ValueError('Invalid real-scene positive-control selection')
    shape = shapes[rank]
    center = [(a+b)/2 for a,b in zip(shape['lower'],shape['upper'])]
    write(output/'selection.json',{'shape':shape,'world_center':center,'steps':steps,'qualification':'Deliberate overlap of the real inspector and a real scene collider; detector calibration only, not a flight'})
    body = environment._inspector
    pose = torch.tensor(body.root_view.get_transforms().numpy(),device=environment.device)
    pose[:,:3] = pose.new_tensor(center)
    ids = torch.arange(environment.num_envs,device=environment.device)
    body.write_root_pose_to_sim_index(root_pose=pose,env_ids=ids)
    body.write_root_velocity_to_sim_index(root_velocity=torch.zeros((environment.num_envs,6),device=environment.device),env_ids=ids)
    environment._forces_world_n.zero_();environment._torques_world_nm.zero_()
    environment._apply_action()
    environment.scene.write_data_to_sim()
    trace = ContactTrace(environment,output)
    try:
        for step in range(steps):
            environment.sim.step(render=False)
            environment.scene.update(dt=environment.physics_dt)
            print(f'Contact positive control step={step+1} target={steps} inspector_headers={trace.inspector_headers} tensor_contacts={trace.tensor_contacts}',flush=True)
    finally:
        trace.close()
    if not trace.tensor_contacts:
        raise ValueError('Real-scene contact positive control did not detect inspector contact')
