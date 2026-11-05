#!/usr/bin/env python3
"""W13: make the minimal Kit application and the physics step run in the pinned container.

Three findings from launching the W11 application inside isaac-sim-6.0.1, in the order they surface:

  * The extension search folders were carried over verbatim from the stock experience, which lives in
    /isaac-sim/apps and can therefore write them as ${app}/../exts. A generated application lives in the run's
    interface directory, so the same text resolved to <run>/exts: Kit created four empty folders in the run tree,
    found no extensions in them, and refused to start with "No versions of isaacsim.core.api". The folders are now
    absolute container paths from a knob, and kit_app.py verifies each one exists before it starts anything.

  * Kit opens a file-system watch per extension folder, and this cluster's fs.inotify.max_user_watches is low
    enough that the watch fails and Kit logs it at error severity on every single launch. Nothing in a batch
    measurement hot-reloads an extension, so the watcher is off, which is what takes that record to zero.

  * isaacsim.core.api and isaacsim.core.prims are deprecated in 6.0 and their shim imports torch, which the
    container does not ship. Enabling either logs an error record and ends the process with exit 0 and no report,
    which is why the physics step had never produced one. The step is moved onto the supported surfaces
    (isaacsim.core.simulation_manager and isaacsim.core.experimental.prims), and the authored physics scene moves
    to the path the manager would otherwise create its own earth-gravity scene at.
"""


def _knobs(nb):
    """The container paths, the settle counts and the scene path this workstream needs as knobs."""
    nb.sub(
        'KIT_APP_VERSION = knob("KIT_APP_VERSION", "1.0.0"',
        'KIT_EXTENSION_FOLDERS = knob("KIT_EXTENSION_FOLDERS", "/isaac-sim/apps,/isaac-sim/exts,/isaac-sim/extscache,/isaac-sim/extsDeprecated,/isaac-sim/extsInternal", '
        'source_note="the folders Kit searches for the declared extensions, as absolute paths inside CAPTURE_CONTAINER. '
        'The stock experience writes these relative to itself as ${app}/../exts, which works only because it sits in '
        '/isaac-sim/apps; the generated application sits in the run\'s interface directory, where the same text resolves '
        'to <run>/exts and Kit starts by creating four empty folders it then finds nothing in. isaacsim.core.api lives '
        'in extsDeprecated and the physics and render extensions live in extscache, so all four are searched, and '
        'src/kit_app.py fails naming any of them that a container swap has moved")\n'
        'KIT_APP_VERSION = knob("KIT_APP_VERSION", "1.0.0"')
    nb.sub(
        'PHYSICS_SCENE_PATH = knob("PHYSICS_SCENE_PATH", "/physics_scene", source_note="prim path of the authored UsdPhysics.Scene, outside the default-prim subtree so composition over the asset never collides with it")',
        'PHYSICS_SCENE_PATH = knob("PHYSICS_SCENE_PATH", "/PhysicsScene", source_note="prim path of the authored '
        'UsdPhysics.Scene, outside the default-prim subtree so composition over the asset never collides with it. The '
        'name is not free: isaacsim.core.simulation_manager creates a scene of its own at /PhysicsScene when it does not '
        'already track one, and a created scene authors no gravity magnitude, which PhysX reads as the default rather '
        'than as the zero this run authored. Authoring the scene at that path makes the manager adopt this one instead, '
        'and section 8.1 fails on any second scene in the opened stage")\n'
        'PHYSICS_SETTLE_UPDATES = knob("PHYSICS_SETTLE_UPDATES", 4, int, units="app updates", source_note="application '
        'updates the physics step pumps after a stage close and after a stage open, so PhysX processes the detach and '
        'the attach before the timeline is played. Playing into a half-attached stage is how a simulation view comes up '
        'against the previous stage, which reads as an invalid tensor entity several calls later")\n'
        'PHYSICS_VIEW_UPDATES = knob("PHYSICS_VIEW_UPDATES", 400, int, units="app updates", source_note="ceiling on the '
        'updates the physics step waits for the physics simulation view to exist after play. The view is created from '
        'the timeline play event, so it appears an update or two after play rather than during it; the ceiling is what '
        'turns a container where it never appears into a named failure instead of a hang")')


def _app(nb):
    """The extension list, the watcher setting and the generated folder block."""
    nb.sub(
        '    ("isaacsim.core.api", "the SimulationContext the contained physics step steps the scene with"),\n'
        '    ("isaacsim.core.utils", "the stage and prim utilities isaacsim.core.api resolves through"),\n'
        '    ("isaacsim.storage.native", "asset-path resolution for the Isaac extensions"),\n'
        '    ("omni.isaac.core_archive", "the pinned Python packages the Isaac extensions import"),\n',
        '    ("isaacsim.core.simulation_manager", "the manager the contained physics step initialises physics and steps the scene with"),\n'
        '    ("isaacsim.core.experimental.prims", "the rigid-body view the physics step reads mass, inertia, pose and velocity through"),\n'
        '    ("isaacsim.core.experimental.utils", "the stage and prim helpers the Isaac core extensions resolve through"),\n'
        '    ("isaacsim.storage.native", "asset-path resolution for the Isaac extensions"),\n')
    nb.sub(
        '# The stock experience (isaacsim.exp.base.python.kit) loads the whole Isaac Sim stack: manipulators, wheeled',
        '# Three of the extensions this list first named are deprecated in Isaac Sim 6.0, and their deprecation shim\n'
        '# imports torch, which this container does not ship. Enabling one of them logs an error record and then ends the\n'
        '# process with status zero and no report, which is why the physics step below had never written one. The supported\n'
        '# replacements are named instead, and nothing in this run enables a deprecated Isaac extension.\n'
        '#\n'
        '# The stock experience (isaacsim.exp.base.python.kit) loads the whole Isaac Sim stack: manipulators, wheeled')
    nb.sub(
        '    {"key": "app.settings.persistent", "value": False, "asserted": False,',
        '    {"key": "app.extensions.fsWatcherEnabled", "value": False, "asserted": True, "why": "off. Kit opens a '
        'file-system watch per extension folder so an edited extension reloads live, and this cluster\'s '
        'fs.inotify.max_user_watches is low enough that the watch fails: every launch of the previous run logged '
        '\\"No space left on device for creating change watches\\" at error severity before it did anything else. Nothing '
        'in a batch measurement edits an extension mid-run, so the watches buy nothing and cost the clean-start bar its '
        'meaning"},\n'
        '    {"key": "app.settings.persistent", "value": False, "asserted": False,')
    nb.sub(
        '''# The extension search folders, verbatim from the stock experience. This block is the one part of the file that is
# not generated from the table above: '++' is Carbonite's append-to-array key rather than a setting name, and an
# application that cannot find /isaac-sim/exts does not start at all, so it is carried literally.
KIT_APP_EXT_FOLDERS = """[settings.app.exts.folders]
'++' = [
    "${app}",
    "${app}/../exts",
    "${app}/../extscache",
    "${app}/../extsUser",
    "${app}/../extsDeprecated",
]"""''',
        '''# The extension search folders. This block is generated from KIT_EXTENSION_FOLDERS rather than from the settings
# table above because '++' is Carbonite's append-to-array key rather than a setting name.
#
# The stock experience writes these paths as ${app}/../exts, and ${app} is the directory the .kit file itself is in.
# That is /isaac-sim/apps for the stock experience and this run's interface directory for a generated one, so carrying
# the stock text over made Kit search <run>/exts: it created four empty folders in the run tree, found no extensions
# in them, and refused to start with "No versions of isaacsim.core.api that satisfies". The paths are absolute here,
# and src/kit_app.py checks each one exists inside the container before it starts anything.
KIT_EXTENSION_FOLDER_LIST = [f.strip() for f in KIT_EXTENSION_FOLDERS.split(",") if f.strip()]
assert all(f.startswith("/") for f in KIT_EXTENSION_FOLDER_LIST), \\
    f"every extension folder must be an absolute container path, so it resolves the same wherever the .kit file is written: {KIT_EXTENSION_FOLDER_LIST}"
KIT_APP_EXT_FOLDERS = "\\n".join(["[settings.app.exts.folders]", "'++' = ["]
                                + [f'    "{folder}",' for folder in KIT_EXTENSION_FOLDER_LIST] + ["]"])''')
    nb.sub(
        '    "required_extensions": KIT_REQUIRED_LIST, "optional_extensions": KIT_OPTIONAL_LIST,',
        '    "required_extensions": KIT_REQUIRED_LIST, "optional_extensions": KIT_OPTIONAL_LIST,\n'
        '    "extension_folders": KIT_EXTENSION_FOLDER_LIST,')
    nb.sub(
        'The material library is here because isaacsim.core.api itself declares it optional and only the OmniGlass authoring path reads it, which nothing in Phase 1 does',
        'The material library is here because the Isaac core extensions declare it optional and only the OmniGlass authoring path reads it, which nothing in Phase 1 does')
    nb.sub(
        'print(f"5.9 Kit application: {len(KIT_APP_EXTENSIONS)} extension dependencies against the stock experience\'s 122, "',
        'print(f"5.9 Kit application: {len(KIT_APP_EXTENSIONS)} extension dependencies against the stock experience\'s 122 "\n'
        '      f"searched over {len(KIT_EXTENSION_FOLDER_LIST)} absolute container folder(s), "')


KIT_APP_FOLDER_CHECK = '''
def _folders():
    """The declared extension folders that exist in this container, and the ones that do not.

    A folder that is not here is the difference between "this extension is missing" and "this container is not the
    container the application was written against", and only one of those two is worth reading a dependency-resolution
    failure about. Kit reports the second as the first, so it is checked before Kit starts.
    """
    declared = list(CONTRACT.get("extension_folders", []))
    return declared, [folder for folder in declared if not os.path.isdir(folder)]

'''


def _kit_app(nb):
    """kit_app.py verifies the extension folders exist and reports them with every launch."""
    nb.sub(
        '''def _differs(held, declared):''',
        KIT_APP_FOLDER_CHECK.lstrip("\\n") + '''
def _differs(held, declared):''')
    nb.sub(
        '''    from isaacsim import SimulationApp

    launch = {"headless": True}''',
        '''    from isaacsim import SimulationApp

    folders, folders_missing = _folders()
    assert not folders_missing, (
        f"extension folder(s) the application searches do not exist in this container: {', '.join(folders_missing)}. "
        "Kit would report this as a missing extension and a failed dependency resolution, which is a much longer way "
        "round to the same finding")
    launch = {"headless": True}''')
    nb.sub(
        '''              "optional": optional, "optional_missing": optional_missing, "settings_readback": readback,''',
        '''              "optional": optional, "optional_missing": optional_missing, "settings_readback": readback,
              "extension_folders": folders,''')


PHYSICS_RUNTIME = '''
# Isaac Sim 6.0 deprecates isaacsim.core.api and isaacsim.core.prims, and their deprecation shim imports torch, which
# this container does not ship: enabling either logs one error record and ends the process with status zero and no
# report. The supported surfaces are the two below. They return warp arrays on the physics device rather than host
# numpy, so the conversion happens once, here, at the boundary where the closed forms are written; and they offer one
# velocity call for the pair rather than one per component, which is why the setters below always write both.
import omni.timeline
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager

TIMELINE = omni.timeline.get_timeline_interface()


def host(array):
    """One warp array as host float64 numpy, which is what every closed form in this script is written in."""
    return np.asarray(array.numpy(), dtype=np.float64)


def physics_step(steps=1):
    """Advance PhysX by whole steps of the job's dt, with no render work between them."""
    SimulationManager.step(steps=steps)


def physics_stop():
    """Stop the timeline and let PhysX release the stage, which is what invalidates the simulation view.

    The updates are not padding. The stage detaches on an application update rather than inside stop(), and a stage
    opened before the detach is processed comes up against a simulation view built for the previous one; the failure
    then surfaces as an invalid tensor entity in whichever call reads a pose next.
    """
    if TIMELINE.is_playing():
        TIMELINE.stop()
        for _ in range(int(JOB["settle_updates"])):
            app.update()


class Body:
    """The one rigid body this step measures, read and driven through the physics tensor API."""

    def __init__(self, path):
        self.view = RigidPrim(path)

    @property
    def shapes(self):
        return int(self.view.num_shapes)

    def pose(self):
        positions, orientations = self.view.get_world_poses()
        return host(positions)[0], host(orientations)[0]

    def velocities(self):
        linear, angular = self.view.get_velocities()
        return host(linear)[0], host(angular)[0]

    def freeze(self):
        """Zero both velocities, which is the state every experiment below starts from."""
        self.view.set_velocities(np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32))

    def place(self, position, orientation):
        self.view.set_world_poses(np.array([position], dtype=np.float32), np.array([orientation], dtype=np.float32))

    def push(self, forces=None, torques=None):
        """Apply a world-frame force, a world-frame torque, or both, for the step that follows."""
        self.view.apply_forces_and_torques_at_pos(
            forces=None if forces is None else np.array([forces], dtype=np.float32),
            torques=None if torques is None else np.array([torques], dtype=np.float32), local_frame=False)

    def mass(self):
        return float(host(self.view.get_masses()).reshape(-1)[0])

    def inertia(self):
        return host(self.view.get_inertias()).reshape(3, 3)

    def centre_of_mass(self):
        positions, _ = self.view.get_coms()
        return host(positions).reshape(-1)[:3]


def open_and_start(stage_path, label):
    """Open one stage, cook its colliders, start physics on the gravity the stage authors, and hand back the body.

    Nothing here sets gravity, and that is the point. The deprecated simulation context installed a physics context
    with earth gravity over whatever the stage authored, which is why this step used to zero it twice and once more
    after initialisation. The supported manager adopts the scene the stage already carries instead, provided the scene
    sits at the path the manager would otherwise create one at; a created scene authors no gravity magnitude, which
    PhysX reads as its default rather than as the zero this run authored. The assertions below are what make that a
    measurement: one scene, at the authored path, holding the authored gravity, on a stage in the authored units.
    """
    physics_stop()
    t_open = time.time()
    assert omni.usd.get_context().open_stage(stage_path), f"cannot open {stage_path}"
    stage = omni.usd.get_context().get_stage()
    for _ in range(int(JOB["settle_updates"])):
        app.update()
    open_s = time.time() - t_open

    t_cook = time.time()
    SimulationManager.set_backend("numpy")
    SimulationManager.set_physics_dt(float(JOB["dt"]))
    TIMELINE.play()
    pumped = 0
    while SimulationManager.get_physics_simulation_view() is None and pumped < int(JOB["view_updates"]):
        app.update()
        pumped += 1
    assert SimulationManager.get_physics_simulation_view() is not None, (
        f"physics did not come up within {JOB['view_updates']} application update(s) of play on {stage_path}")
    physics_step()
    cook_s = time.time() - t_cook

    scenes = sorted(str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene))
    assert scenes == [JOB["scene"]], (
        f"{label}: the opened stage carries physics scene(s) {scenes} against the authored {JOB['scene']}; a scene this "
        "run did not author brings its own gravity, and every closed form here assumes the authored one")
    gravity = float(UsdPhysics.Scene(stage.GetPrimAtPath(JOB["scene"])).GetGravityMagnitudeAttr().Get())
    assert abs(gravity - float(JOB["gravity"])) < 1e-9, (
        f"{label}: the physics scene simulates gravity magnitude {gravity} against the authored {JOB['gravity']}")
    units = float(stage.GetMetadata("metersPerUnit"))
    assert abs(units - float(JOB["meters_per_unit"])) < 1e-9, (
        f"{label}: the opened stage measures {units} metres per unit against the {JOB['meters_per_unit']} every force, "
        "torque and displacement below is expressed in")

    body = Body(JOB["root"])
    shape_count = body.shapes
    log(f"{label}: stage open {open_s:.2f}s, cook and first step {cook_s:.2f}s after {pumped} update(s), "
        f"{shape_count} cooked shape(s), gravity {gravity} m/s^2 on {JOB['scene']}, "
        f"dt {SimulationManager.get_physics_dt()}s on device {SimulationManager.get_device()}")
    return {"stage": stage, "body": body, "open_s": round(open_s, 3), "cook_s": round(cook_s, 3),
            "shapes": shape_count, "gravity": gravity, "view_updates": pumped,
            "device": str(SimulationManager.get_device()), "dt_held": float(SimulationManager.get_physics_dt())}
'''


def _physics_script(nb):
    """The physics step onto the supported stepping and rigid-body API."""
    marker = "PHYSICS_TIER2_SCRIPT = "
    nb.edit(marker,
            'app, kit_report = kit_app.start({}, "physics_dynamics", require_extra=["isaacsim.core.api", "omni.physx.tensors"])',
            'app, kit_report = kit_app.start({}, "physics_dynamics",\n'
            '                                require_extra=["isaacsim.core.simulation_manager",\n'
            '                                               "isaacsim.core.experimental.prims", "omni.physx.tensors"])')
    nb.edit(marker,
            '# The simulation context this step steps the scene with lives in isaacsim.core.api, so the step requires it by\n'
            '# name on top of the run-wide required list rather than trusting that something else pulled it in.',
            '# The stepping manager and the rigid-body view this step measures through are required by name on top of the\n'
            '# run-wide list rather than trusted to have been pulled in by something else.')
    # the adapters replace the old open_and_start and pose() helper wholesale
    old_open = '''def open_and_start(stage_path, label):
    """Open one stage, cook its colliders, start physics with gravity zeroed, and hand back the body and the timings."""
    t_open = time.time()
    assert omni.usd.get_context().open_stage(stage_path), f"cannot open {stage_path}"
    stage = omni.usd.get_context().get_stage()
    open_s = time.time() - t_open
    from isaacsim.core.api import SimulationContext

    if hasattr(SimulationContext, "clear_instance"):
        SimulationContext.clear_instance()
    t_cook = time.time()
    sim = SimulationContext(physics_dt=JOB["dt"], rendering_dt=JOB["dt"], stage_units_in_meters=JOB["meters_per_unit"])
    # SimulationContext installs its own physics context with earth gravity regardless of the authored scene; it is
    # zeroed before physics initializes so the body never accelerates, and again afterwards because initialization
    # rebuilds the scene from the stage.
    context = sim.get_physics_context() if hasattr(sim, "get_physics_context") else sim._physics_context
    context.set_gravity(JOB["gravity"])
    sim.initialize_physics()
    context.set_gravity(JOB["gravity"])
    sim.play()
    sim.step(render=False)
    cook_s = time.time() - t_cook

    from isaacsim.core.prims import RigidPrim

    body = RigidPrim(prim_paths_expr=JOB["root"], name=f"body_{label}")
    body.initialize()
    shapes = getattr(body, "num_shapes", -1)
    shape_count = int(shapes if isinstance(shapes, (int, float)) else np.asarray(shapes).reshape(-1)[0])
    log(f"{label}: stage open {open_s:.2f}s, cook and first step {cook_s:.2f}s, {shape_count} cooked shape(s)")
    return {"stage": stage, "sim": sim, "body": body, "open_s": round(open_s, 3), "cook_s": round(cook_s, 3),
            "shapes": shape_count}


def pose(body):
    position, orientation = body.get_world_poses()
    return np.asarray(position[0], dtype=np.float64), np.asarray(orientation[0], dtype=np.float64)
'''
    nb.edit(marker, old_open, PHYSICS_RUNTIME.strip("\\n") + "\n")

    # every call the deprecated view answered, in the vocabulary the supported one uses
    edits = [
        ('def restore(body, sim, reference):', 'def restore(body, reference):', 1),
        ('def rest(body, sim):', 'def rest(body):', 1),
        ('def dynamics(body, sim, mass, inertia_body):', 'def dynamics(body, mass, inertia_body):', 1),
        ('def conserve(body, sim, mass, inertia_body):', 'def conserve(body, mass, inertia_body):', 1),
        ('def step_cost(sim, steps, body=None):', 'def step_cost(steps, body=None):', 1),
        ('    body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    body.set_world_poses(positions=np.array([reference[0]], dtype=np.float32),\n'
         '                         orientations=np.array([reference[1]], dtype=np.float32))\n'
         '    for _ in range(2):\n'
         '        sim.step(render=False)\n'
         '    position, orientation = pose(body)',
         '    body.freeze()\n'
         '    body.place(reference[0], reference[1])\n'
         '    for _ in range(2):\n'
         '        physics_step()\n'
         '    position, orientation = body.pose()', 1),
        ('    body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    p0, _ = pose(body)',
         '    body.freeze()\n'
         '    p0, _ = body.pose()', 1),
        ('    def settle():\n'
         '        body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '        body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '        for _ in range(2):\n'
         '            sim.step(render=False)',
         '    def settle():\n'
         '        body.freeze()\n'
         '        for _ in range(2):\n'
         '            physics_step()', 1),
        ('    body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    for _ in range(2):\n'
         '        sim.step(render=False)\n'
         '    omega0 = ',
         '    body.freeze()\n'
         '    for _ in range(2):\n'
         '        physics_step()\n'
         '    omega0 = ', 1),
        ('    settle()\n'
         '    p0, _ = pose(body)',
         '    settle()\n'
         '    p0, _ = body.pose()', 1),
        ('    body.set_linear_velocities(np.array([[float(JOB["test_accel"]) * int(JOB["push_steps"]) * float(JOB["dt"]), 0.0, 0.0]], dtype=np.float32))\n'
         '    body.set_angular_velocities(np.array([omega0], dtype=np.float32))',
         '    body.view.set_velocities(np.array([[float(JOB["test_accel"]) * int(JOB["push_steps"]) * float(JOB["dt"]), 0.0, 0.0]], dtype=np.float32),\n'
         '                             np.array([omega0], dtype=np.float32))', 1),
        ('    if body is not None:\n'
         '        body.set_linear_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '        body.set_angular_velocities(np.zeros((1, 3), dtype=np.float32))\n'
         '    sim.step(render=False)\n'
         '    t_cost = time.time()\n'
         '    for _ in range(steps):\n'
         '        sim.step(render=False)',
         '    if body is not None:\n'
         '        body.freeze()\n'
         '    physics_step()\n'
         '    t_cost = time.time()\n'
         '    physics_step(steps)', 1),
        ('        body.apply_forces_and_torques_at_pos(forces=np.array([[force, 0.0, 0.0]], dtype=np.float32), is_global=True)\n'
         '        sim.step(render=False)',
         '        body.push(forces=[force, 0.0, 0.0])\n'
         '        physics_step()', 1),
        ('            body.apply_forces_and_torques_at_pos(torques=np.array([torque], dtype=np.float32), is_global=True)\n'
         '            sim.step(render=False)',
         '            body.push(torques=torque.tolist())\n'
         '            physics_step()', 1),
        ('    velocity = np.asarray(body.get_linear_velocities()[0], dtype=np.float64)\n'
         '    p_push, _ = pose(body)\n'
         '    for _ in range(drift):\n'
         '        sim.step(render=False)\n'
         '    velocity_drift = np.asarray(body.get_linear_velocities()[0], dtype=np.float64)\n'
         '    p_drift, _ = pose(body)',
         '    velocity, _ = body.velocities()\n'
         '    p_push, _ = body.pose()\n'
         '    physics_step(drift)\n'
         '    velocity_drift, _ = body.velocities()\n'
         '    p_drift, _ = body.pose()', 1),
        ('        omega = np.asarray(body.get_angular_velocities()[0], dtype=np.float64)\n'
         '        _, q1 = pose(body)',
         '        _, omega = body.velocities()\n'
         '        _, q1 = body.pose()', 1),
        ('        _, q0 = pose(body)\n'
         '        rotation = quaternion_matrix(q0)',
         '        _, q0 = body.pose()\n'
         '        rotation = quaternion_matrix(q0)', 1),
        ('        if step:\n'
         '            sim.step(render=False)',
         '        if step:\n'
         '            physics_step()', 1),
        ('        velocity = np.asarray(body.get_linear_velocities()[0], dtype=np.float64)\n'
         '        omega = np.asarray(body.get_angular_velocities()[0], dtype=np.float64)\n'
         '        _, quaternion = pose(body)',
         '        velocity, omega = body.velocities()\n'
         '        _, quaternion = body.pose()', 1),
        ('    for step in range(1, JOB["steps"] + 1):\n'
         '        sim.step(render=False)',
         '    for step in range(1, JOB["steps"] + 1):\n'
         '        physics_step()', 1),
        ('        position, _ = pose(body)\n'
         '        if not np.isfinite(position).all():',
         '        position, _ = body.pose()\n'
         '        if not np.isfinite(position).all():', 1),
        ('baseline = open_and_start(JOB["stage"], "authored")\n'
         'stage, sim, body = baseline["stage"], baseline["sim"], baseline["body"]',
         'baseline = open_and_start(JOB["stage"], "authored")\n'
         'stage, body = baseline["stage"], baseline["body"]\n'
         'REPORT["runtime"] = {"scene": JOB["scene"], "gravity": baseline["gravity"], "device": baseline["device"],\n'
         '                     "dt_held": baseline["dt_held"], "view_updates": baseline["view_updates"],\n'
         '                     "backend": "numpy", "stepping": "isaacsim.core.simulation_manager",\n'
         '                     "bodies": "isaacsim.core.experimental.prims"}', 1),
        ('mass_measured = float(body.get_masses()[0])\n'
         'inertia_body = np.asarray(body.get_inertias()).reshape(3, 3).astype(np.float64)',
         'mass_measured = body.mass()\n'
         'inertia_body = body.inertia()', 1),
        ('                        "centre_of_mass": [float(v) for v in np.asarray(body.get_coms()[0]).reshape(-1)[:3]]}',
         '                        "centre_of_mass": [float(v) for v in body.centre_of_mass()]}', 1),
        ('authored_pose = pose(body)', 'authored_pose = body.pose()', 1),
        ('REPORT["rest"] = rest(body, sim)', 'REPORT["rest"] = rest(body)', 1),
        ('baseline_pose = restore(body, sim, authored_pose)', 'baseline_pose = restore(body, authored_pose)', 1),
        ('                 "step_cost_ms": step_cost(sim, int(JOB["cost_steps"]), body), "ray_query_s": baseline_ray_s,',
         '                 "step_cost_ms": step_cost(int(JOB["cost_steps"]), body), "ray_query_s": baseline_ray_s,', 1),
        ('REPORT["dynamics"] = dynamics(body, sim, mass_measured, inertia_body)\n'
         'REPORT["conservation"] = conserve(body, sim, mass_measured, inertia_body)\n'
         'restore(body, sim, authored_pose)\n'
         'sim.stop()',
         'REPORT["dynamics"] = dynamics(body, mass_measured, inertia_body)\n'
         'REPORT["conservation"] = conserve(body, mass_measured, inertia_body)\n'
         'restore(body, authored_pose)\n'
         'physics_stop()', 1),
        ('        level = open_and_start(entry["path"], entry["lod"].replace(":", "_"))\n'
         '        level_pose = restore(level["body"], level["sim"], authored_pose)',
         '        level = open_and_start(entry["path"], entry["lod"].replace(":", "_"))\n'
         '        level_pose = restore(level["body"], authored_pose)', 1),
        ('                         "step_cost_ms": step_cost(level["sim"], int(JOB["cost_steps"]), level["body"]), "ray_query_s": ray_s,',
         '                         "step_cost_ms": step_cost(int(JOB["cost_steps"]), level["body"]), "ray_query_s": ray_s,', 1),
        ('        level["sim"].stop()', '        physics_stop()', 1),
    ]
    for old, new, count in edits:
        nb.edit(marker, old, new, count)
    retired = ["pose(body)", "sim.step(", "sim.stop(", "get_linear_velocities", "get_angular_velocities",
               "set_linear_velocities", "set_angular_velocities", "is_global=", "from isaacsim.core.api",
               "from isaacsim.core.prims", "SimulationContext("]
    source = nb.nb.cells[nb.find(marker)].source
    left = [name for name in retired if name in source]
    assert not left, f"the physics step still reaches for the deprecated API through: {', '.join(left)}"


def _driver(nb):
    """The job file carries the scene path and the two settle counts the script reads."""
    nb.sub(
        '    "meters_per_unit": float(audit_stage.GetMetadata("metersPerUnit")), "gravity": float(PHYSICS_GRAVITY),',
        '    "meters_per_unit": float(audit_stage.GetMetadata("metersPerUnit")), "gravity": float(PHYSICS_GRAVITY),\n'
        '    "scene": str(PHYSICS_SCENE_PATH), "settle_updates": int(PHYSICS_SETTLE_UPDATES),\n'
        '    "view_updates": int(PHYSICS_VIEW_UPDATES),')


def apply(nb):
    _knobs(nb)
    _app(nb)
    _kit_app(nb)
    _physics_script(nb)
    _driver(nb)
