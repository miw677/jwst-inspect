"""The physics step's runtime layer: the supported Isaac core surfaces, against a stubbed container.

Isaac Sim 6.0 deprecates `isaacsim.core.api` and `isaacsim.core.prims`, and their shim imports torch, which the
pinned container does not ship: enabling either logs an error record and then ends the process with status zero and
no report, which is why section 8.1 had never written one. The step now steps the scene through
`isaacsim.core.simulation_manager` and reads the body through `isaacsim.core.experimental.prims`, and those two
differ from the deprecated pair in three ways that a test can hold still without a GPU:

  * every getter returns warp arrays on the physics device, so the step converts once at one boundary and every
    closed form downstream is host float64;
  * velocities arrive and are written as a pair rather than one component at a time;
  * physics is initialised from the timeline's play event rather than by a constructor, and it adopts the stage's
    own physics scene only when that scene sits where the manager would otherwise create one of its own. A created
    scene authors no gravity magnitude, which PhysX reads as its default: earth gravity, in a run whose every
    closed form assumes zero.

The last one is what the assertions in `open_and_start` are for, and what most of this file exercises.
"""
from __future__ import annotations

import json
import math
import sys
import types

from pathlib import Path

import numpy as np
import pytest

import nbsource


class FakeWarpArray:
    """What the supported getters return: a device array whose host copy is taken with .numpy().

    The float32 is not incidental. The device arrays are single precision, and a step that compared a single-
    precision readback against a double-precision closed form without converting would carry that difference into
    every residual it reports.
    """

    def __init__(self, values):
        self._values = np.asarray(values, dtype=np.float32)

    def numpy(self):
        return self._values


class FakeRigidPrim:
    """One rigid body with the surface `isaacsim.core.experimental.prims.RigidPrim` presents."""

    MASS = 6200.0
    INERTIA = [1425.2311, 778.64844, -2804.4468, 778.64856, 8261.162, 330.7173, -2804.4468, 330.7173, 1245.0]

    def __init__(self, paths, **kwargs):
        self.paths = [paths] if isinstance(paths, str) else list(paths)
        self.position = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        self.orientation = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        self.linear = np.array([[0.5, 0.0, 0.0]], dtype=np.float32)
        self.angular = np.array([[0.0, 0.25, 0.0]], dtype=np.float32)
        self.pushes = []
        self.velocity_writes = []
        self.pose_writes = []

    @property
    def num_shapes(self):
        return 1600

    def get_world_poses(self, **kwargs):
        return FakeWarpArray(self.position), FakeWarpArray(self.orientation)

    def set_world_poses(self, positions=None, orientations=None, **kwargs):
        self.pose_writes.append((np.asarray(positions), np.asarray(orientations)))
        self.position = np.asarray(positions, dtype=np.float32)
        self.orientation = np.asarray(orientations, dtype=np.float32)

    def get_velocities(self, **kwargs):
        return FakeWarpArray(self.linear), FakeWarpArray(self.angular)

    def set_velocities(self, linear_velocities=None, angular_velocities=None, **kwargs):
        self.velocity_writes.append((np.asarray(linear_velocities), np.asarray(angular_velocities)))
        self.linear = np.asarray(linear_velocities, dtype=np.float32)
        self.angular = np.asarray(angular_velocities, dtype=np.float32)

    def get_masses(self, **kwargs):
        return FakeWarpArray([[self.MASS]])

    def get_inertias(self, **kwargs):
        return FakeWarpArray([self.INERTIA])

    def get_coms(self, **kwargs):
        return FakeWarpArray([[-0.176, -0.228, 3.744]]), FakeWarpArray([[1.0, 0.0, 0.0, 0.0]])

    def apply_forces_and_torques_at_pos(self, forces=None, torques=None, local_frame=False, **kwargs):
        self.pushes.append({"forces": None if forces is None else np.asarray(forces),
                            "torques": None if torques is None else np.asarray(torques),
                            "local_frame": local_frame})


class FakeSimulationManager:
    """The stepping manager, recording what the step asked of it and when the simulation view appeared."""

    def __init__(self):
        self.steps = 0
        self.step_calls = []
        self.backend = None
        self.dt = None
        self.view = None
        self.view_after_updates = 1
        self._updates_since_play = None

    def set_backend(self, value):
        self.backend = value

    def set_physics_dt(self, dt):
        self.dt = dt

    def get_physics_dt(self):
        return self.dt

    def get_device(self):
        return "cpu"

    def get_physics_simulation_view(self):
        return self.view

    def step(self, *, steps=1, callback=None, update_fabric=False):
        assert self.view is not None, "a step before the simulation view exists is a step against the previous stage"
        self.steps += steps
        self.step_calls.append(steps)

    # -- what the application's update loop does to this stub -----------------------------------------------------
    def played(self):
        self._updates_since_play = 0

    def updated(self):
        if self._updates_since_play is None:
            return
        self._updates_since_play += 1
        if self._updates_since_play >= self.view_after_updates:
            self.view = object()

    def stopped(self):
        self.view = None
        self._updates_since_play = None


class FakeStage:
    """Just enough stage for the scene, gravity and units assertions."""

    def __init__(self, scenes, units=1.0, scene_flags=None):
        self._scenes = dict(scenes)
        self._units = units
        # What section 8.1 authors onto the scene, which the runtime reads back to prove the scene composed.
        self._flags = {"physxScene:enableGPUDynamics": False,
                       "physxScene:broadphaseType": "MBP"} if scene_flags is None else dict(scene_flags)

    def Traverse(self):
        return [types.SimpleNamespace(GetPath=lambda path=path: path, IsA=lambda schema: True)
                for path in self._scenes]

    def GetPrimAtPath(self, path):
        flags = self._flags
        return types.SimpleNamespace(
            path=path, gravity=self._scenes[path],
            GetAttribute=lambda name: types.SimpleNamespace(Get=lambda: flags.get(name)))

    def GetMetadata(self, key):
        assert key == "metersPerUnit"
        return self._units


@pytest.fixture
def runtime(monkeypatch):
    """The physics script's runtime block, executed against stubs, plus handles on what it drove.

    The block is taken from the notebook's own embedded script rather than copied, so the surfaces under test are
    the bytes a run would write into the container.
    """
    script = nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1]
    start = script.index("# Isaac Sim 6.0 deprecates")
    block = script[start:script.index("\ndef restore(", start)]

    manager = FakeSimulationManager()
    timeline = types.SimpleNamespace(playing=False)

    def play():
        timeline.playing = True
        manager.played()

    def stop():
        timeline.playing = False
        manager.stopped()

    timeline_interface = types.SimpleNamespace(
        is_playing=lambda: timeline.playing, play=play, stop=stop)
    opened = {"stage": FakeStage({"/PhysicsScene": 0.0}), "path": None, "updates": 0}
    usd_context = types.SimpleNamespace(
        open_stage=lambda path: opened.__setitem__("path", path) or True,
        get_stage=lambda: opened["stage"])

    omni_timeline = types.ModuleType("omni.timeline")
    omni_timeline.get_timeline_interface = lambda: timeline_interface
    omni_usd = types.ModuleType("omni.usd")
    omni_usd.get_context = lambda: usd_context
    omni_stub = types.ModuleType("omni")
    omni_stub.timeline, omni_stub.usd = omni_timeline, omni_usd
    prims = types.ModuleType("isaacsim.core.experimental.prims")
    prims.RigidPrim = FakeRigidPrim
    simulation_manager = types.ModuleType("isaacsim.core.simulation_manager")
    simulation_manager.SimulationManager = manager
    for name, module in [("omni", omni_stub), ("omni.timeline", omni_timeline), ("omni.usd", omni_usd),
                         ("isaacsim.core.experimental.prims", prims),
                         ("isaacsim.core.simulation_manager", simulation_manager)]:
        monkeypatch.setitem(sys.modules, name, module)
    app = types.SimpleNamespace(update=lambda: (opened.__setitem__("updates", opened["updates"] + 1), manager.updated()))
    logged = []
    namespace = {
        "np": np, "time": __import__("time"), "app": app, "log": logged.append,
        "UsdPhysics": types.SimpleNamespace(Scene=lambda prim: types.SimpleNamespace(
            GetGravityMagnitudeAttr=lambda: types.SimpleNamespace(Get=lambda: prim.gravity))),
        "JOB": {"root": "/root", "dt": 1.0 / 60.0, "gravity": 0.0, "meters_per_unit": 1.0,
                "scene": "/PhysicsScene", "settle_updates": 4, "view_updates": 400,
                "device": "cpu", "cook_cache_warm": True},
    }
    exec(compile(block, "<notebook physics runtime>", "exec"), namespace)
    return types.SimpleNamespace(ns=namespace, manager=manager, timeline=timeline_interface, opened=opened,
                                 logged=logged, app=app)


def test_the_device_arrays_are_converted_once_to_host_double_precision(runtime):
    """Every closed form in the step is host float64, so the boundary is one function and it is this one."""
    host = runtime.ns["host"]
    converted = host(FakeWarpArray([[1.5, 2.5, 3.5]]))
    assert converted.dtype == np.float64 and converted.shape == (1, 3)
    assert isinstance(converted, np.ndarray) and not hasattr(converted, "numpy")


def test_the_body_reads_pose_velocity_mass_and_inertia_as_the_step_expects_them(runtime):
    """Shapes and types, because a (1, 3) mistaken for a (3,) is a residual nobody can explain."""
    body = runtime.ns["Body"]("/root")
    position, orientation = body.pose()
    assert position.shape == (3,) and orientation.shape == (4,)
    linear, angular = body.velocities()
    assert linear.shape == (3,) and angular.shape == (3,)
    assert linear.dtype == np.float64
    assert body.mass() == pytest.approx(FakeRigidPrim.MASS)
    assert body.inertia().shape == (3, 3)
    assert body.inertia()[0][2] == pytest.approx(FakeRigidPrim.INERTIA[2], rel=1e-6), \
        "the tensor is read row-major, so an off-diagonal term lands where the eigenvalues expect it"
    assert body.centre_of_mass().shape == (3,)
    assert body.shapes == 1600


def test_freezing_the_body_writes_both_velocities_because_the_api_takes_them_together(runtime):
    """The deprecated view had a call per component; a step that wrote one of them here would leave the other."""
    body = runtime.ns["Body"]("/root")
    body.freeze()
    linear, angular = body.view.velocity_writes[-1]
    assert np.allclose(linear, np.zeros((1, 3))) and np.allclose(angular, np.zeros((1, 3)))


def test_a_push_is_applied_in_the_world_frame_where_the_closed_forms_are_written(runtime):
    """`is_global=True` became `local_frame=False`; the same mistake either way is a torque about the wrong axes."""
    body = runtime.ns["Body"]("/root")
    body.push(forces=[310.0, 0.0, 0.0])
    body.push(torques=[0.0, 0.0, 12.5])
    assert [p["local_frame"] for p in body.view.pushes] == [False, False]
    assert np.allclose(body.view.pushes[0]["forces"], [[310.0, 0.0, 0.0]]) and body.view.pushes[0]["torques"] is None
    assert np.allclose(body.view.pushes[1]["torques"], [[0.0, 0.0, 12.5]]) and body.view.pushes[1]["forces"] is None


def test_placing_the_body_writes_one_pose_pair(runtime):
    body = runtime.ns["Body"]("/root")
    body.place([4.0, 5.0, 6.0], [0.0, 1.0, 0.0, 0.0])
    positions, orientations = body.view.pose_writes[-1]
    assert positions.shape == (1, 3) and orientations.shape == (1, 4)


def test_a_stage_comes_up_on_the_gravity_it_authors_with_no_second_scene(runtime):
    """The whole point of the ordering: one scene, the authored one, holding the authored gravity."""
    result = runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")
    assert result["gravity"] == 0.0 and result["shapes"] == 1600
    assert result["dt_held"] == pytest.approx(1.0 / 60.0) and result["device"] == "cpu"
    assert runtime.manager.backend == "numpy", "the host backend is what makes a readback host numpy"
    assert runtime.manager.steps >= 1, "physics is stepped once so the first readback is of a simulated state"
    assert runtime.opened["path"] == "/tmp/stage.usda"
    assert "cooked shape(s)" in runtime.logged[-1] and "gravity 0.0" in runtime.logged[-1]


def test_the_device_the_simulation_runs_on_is_the_device_the_scene_asked_for(runtime):
    """The previous full run published `device: cpu` for a GPU lane, and nothing in it could have noticed."""
    result = runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")
    assert result["device"] == result["device_requested"] == "cpu"
    assert result["scene_flags"] == {"enable_gpu_dynamics": False, "broadphase": "MBP"}, \
        "the flags in the report are not the ones read back off the opened scene"

    runtime.ns["JOB"]["device"] = "cuda:0"
    with pytest.raises(AssertionError, match="authored PhysxSceneAPI for cuda:0"):
        runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")


def test_a_scene_that_lost_the_physx_api_on_the_way_in_is_not_reported_as_agreeing(runtime):
    """Agreement between a CPU request and a CPU fallback is not evidence that the authored scene arrived."""
    runtime.opened["stage"] = FakeStage({"/PhysicsScene": 0.0}, scene_flags={})
    with pytest.raises(AssertionError, match="carries no PhysxSceneAPI broadphase attribute"):
        runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")


def test_the_step_waits_for_the_simulation_view_rather_than_stepping_into_the_previous_stage(runtime):
    """The view is created from the play event, so it appears an update or two after play rather than during it."""
    runtime.manager.view_after_updates = 7
    result = runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")
    assert result["view_updates"] == 7, "the count is reported, so a container that got slower is visible"
    assert f"after {result['view_updates']} update(s)" in runtime.logged[-1]


def test_a_container_where_physics_never_comes_up_fails_named_instead_of_hanging(runtime):
    """The ceiling is what turns a wedged startup into a finding rather than a step that runs out its wall clock."""
    runtime.manager.view_after_updates = 10 ** 6
    runtime.ns["JOB"]["view_updates"] = 12
    with pytest.raises(AssertionError, match="physics did not come up within 12"):
        runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")


def test_a_second_physics_scene_fails_the_step_because_it_brings_its_own_gravity(runtime):
    """This is the failure that the scene path is pinned to prevent, so it is checked rather than assumed.

    A scene the manager creates authors no gravity magnitude, which PhysX reads as its default. Every force,
    torque and drift number in this step assumes the zero the run authored.
    """
    runtime.opened["stage"] = FakeStage({"/PhysicsScene": 0.0, "/physics_scene": 0.0})
    with pytest.raises(AssertionError, match="physics scene"):
        runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")


def test_a_scene_simulating_a_gravity_the_run_did_not_author_fails_the_step(runtime):
    runtime.opened["stage"] = FakeStage({"/PhysicsScene": 9.81})
    with pytest.raises(AssertionError, match="gravity magnitude"):
        runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")


def test_a_stage_in_other_units_fails_the_step_rather_than_rescaling_its_answers(runtime):
    """Forces are newtons and displacements are metres; a centimetre stage would move the answer, not the question."""
    runtime.opened["stage"] = FakeStage({"/PhysicsScene": 0.0}, units=0.01)
    with pytest.raises(AssertionError, match="metres per unit"):
        runtime.ns["open_and_start"]("/tmp/stage.usda", "authored")


def test_reopening_a_stage_stops_the_timeline_first_so_physx_releases_the_previous_one(runtime):
    """A stage opened before the detach is processed comes up against a view built for the stage that just closed."""
    runtime.ns["open_and_start"]("/tmp/one.usda", "authored")
    updates_before = runtime.opened["updates"]
    runtime.ns["open_and_start"]("/tmp/two.usda", "level")
    assert runtime.opened["path"] == "/tmp/two.usda"
    assert runtime.opened["updates"] - updates_before >= 2 * runtime.ns["JOB"]["settle_updates"], \
        "the close and the open are each followed by the settle updates the job declares"
    assert runtime.manager.view is not None


def test_stopping_when_nothing_is_playing_costs_no_updates(runtime):
    """The first open has nothing to stop, and pumping the application for it would be startup time for nothing."""
    runtime.ns["physics_stop"]()
    assert runtime.opened["updates"] == 0


def test_the_job_file_carries_the_scene_path_and_both_settle_counts(runtime):
    """The script holds no numeric of its own, so anything the runtime waits on is in the job the notebook writes."""
    driver = nbsource.cell_containing('"ray_bundle": str(ray_bundle_path)')[1]
    for key in ('"scene": str(PHYSICS_SCENE_PATH)', '"settle_updates": int(PHYSICS_SETTLE_UPDATES)',
                '"view_updates": int(PHYSICS_VIEW_UPDATES)'):
        assert key in driver, f"the job file has to carry {key}"
    assert nbsource.knob_default("PHYSICS_SCENE_PATH") == "/PhysicsScene", \
        "the manager creates its own earth-gravity scene at this path when it does not already track one there"


# --- the reference the closed-form comparison is made against -------------------------------------------------
# The step asserted that PhysX integrates orientation to the continuum value while integrating position to the
# fixed-step one, and held the rotation rows to the continuum. The first run to reach the step measured all three
# axes and disagreed: orientation is on the same fixed-step form as position. These tests carry that measurement
# so the reference cannot quietly go back to the one the data rules out.

MEASURED = json.loads((Path(__file__).resolve().parent / "fixtures" /
                       "physics_report_20260808T204328Z.json").read_text())


def fixed_step(alpha, t_push, steps):
    """Half alpha t squared on the (1 + 1/n) form: what a fixed step with post-update velocity produces."""
    return 0.5 * alpha * t_push ** 2 * (1.0 + 1.0 / steps)


def test_the_fixed_step_form_is_the_sum_the_integrator_actually_accumulates():
    """The (1 + 1/n) factor is not a fudge: it is the closed form of the sum, and this is the proof of that."""
    steps, alpha, dt = 24, 0.5, 1.0 / 60.0
    accumulated = sum((k * alpha * dt) * dt for k in range(1, steps + 1))
    assert fixed_step(alpha, steps * dt, steps) == pytest.approx(accumulated, rel=1e-12)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_the_measured_rotation_follows_the_fixed_step_form_not_the_continuum(axis):
    """Measured on the real body, all three axes: the continuum reference is the wrong one by a wide margin."""
    rows = {(e["experiment"], e["quantity"]): e for e in MEASURED["dynamics"]}
    row = rows[(f"torque_{axis}", "rotation_rad")]
    continuum = float(row.get("continuum", row["closed_form"]))
    discrete = float(row.get("discrete", row["closed_form"]))
    if "discrete" not in row:                       # the corrected report carries the fixed-step form as the bar
        continuum, discrete = float(row["continuum"]), float(row["closed_form"])
    measured = float(row["measured"])
    to_fixed_step = abs(measured - discrete) / discrete
    to_continuum = abs(measured - continuum) / continuum
    tolerance = float(nbsource.knob_default("PHYSICS_ROTATION_TOL"))

    assert to_fixed_step < to_continuum, \
        f"torque about {axis}: {to_fixed_step:.4%} from the fixed-step form against {to_continuum:.4%} from the continuum"
    assert to_fixed_step <= tolerance, \
        (f"torque about {axis} sits {to_fixed_step:.4%} from the fixed-step form against a {tolerance:.0%} bar; "
         "the residual is the angular velocity turning inside the push, and if it has grown past the bar that "
         "is a mass property or a frame error rather than a tolerance to widen")


def test_the_script_compares_the_rotation_against_the_fixed_step_form_and_reports_the_turn():
    """The container writes both references; this pins which one it puts in the column the assertion reads."""
    script = nbsource.cell_containing('"quantity": "rotation_rad"')[1]
    rotation = script.split('"quantity": "angular_velocity_rad_s"', 1)[1]
    assert '"closed_form": 0.5 * alpha * t_push ** 2 * discrete' in rotation, \
        "the rotation row is compared against something other than the fixed-step form the measurement follows"
    assert '"continuum": 0.5 * alpha * t_push ** 2' in rotation, \
        "the continuum value has to stay in the record, or the discretization term becomes invisible"
    for measurement in ('"path_length_rad"', '"axis_drift_deg"'):
        assert measurement in rotation, \
            (f"{measurement} is what makes the rotation bar answerable: without it the residual between a geodesic "
             "angle and an integrated rate is an unexplained number")


# --- how the angle is read out --------------------------------------------------------------------------------
# The reference above is only worth having if the measurement can resolve it. Taken as 2 acos(|q0 . q1|) it could
# not: the orientations are float32, and at the 5e-3 rad angles this step measures one float32 step in the dot
# product is 4.6e-5 rad of angle. The run that settled the reference also showed the symptom, reporting an angle
# longer than the path its own angular velocity travelled, which no rotation can be.


def read_turn():
    """The angle function as the container would define it, taken from the notebook's own script."""
    script = nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1]
    start = script.index("def turn(")
    namespace = {"np": np, "math": math}
    exec(script[start:script.index("\ndef quaternion_matrix(", start)], namespace)
    return namespace["turn"]


def test_the_angle_between_two_orientations_survives_float32_storage():
    """Both forms read the same float32 quaternions; only one of them resolves the angle they hold.

    The orientations come off the physics device in single precision, so the question is not which form is exact
    but which one is stable against the quantization already in the input. The arc cosine divides that error by
    sin(angle/2); this form measures sin(angle/2) directly.
    """
    turn = read_turn()
    angle = 0.0051666666                                  # what a torque push produces over the measured window
    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    worst_turn, worst_acos = 0.0, 0.0
    for seed in range(200):
        axis = np.random.default_rng(seed).normal(size=3)
        axis /= np.linalg.norm(axis)
        stored = np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * axis)], dtype=np.float32)
        # The angle the stored pair actually holds, read off the part of it that is not near a stationary point.
        held = 2.0 * math.asin(min(1.0, float(np.linalg.norm(np.asarray(stored[1:], dtype=np.float64)))))
        through_acos = 2.0 * math.acos(min(1.0, abs(float(np.dot(identity, stored)))))
        worst_turn = max(worst_turn, abs(turn(identity, stored) - held) / held)
        worst_acos = max(worst_acos, abs(through_acos - held) / held)

    assert worst_turn < 1e-6, \
        f"the conditioned form loses {worst_turn:.2%} of the angle to float32 storage, which it should not"
    assert worst_acos > 100 * max(worst_turn, 1e-12), \
        (f"the arc-cosine form is only {worst_acos:.2%} out here against {worst_turn:.2%}; if the two now agree "
         "this test no longer demonstrates why the measurement was moved and needs rewriting, not relaxing")


def test_the_angle_is_read_off_the_relative_quaternion_everywhere_it_is_read():
    """Two places measure an angle between orientations, and both go through the one conditioned function."""
    script = nbsource.embedded_script("PHYSICS_TIER2_SCRIPT")[1]
    assert "turn(q0, q1)" in script and "turn(orientation, reference[1])" in script, \
        "the push angle and the settled-pose rotation both have to be read through turn()"
    assert "math.acos(min(1.0, abs(float(np.dot(" not in script, \
        ("an angle between two orientations is being taken through an arc cosine of their dot product again; at "
         "the angles this step measures that form cannot resolve what it is asked to measure")
