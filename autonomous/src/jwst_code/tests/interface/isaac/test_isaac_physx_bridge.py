"""Tests corresponding to interface/isaac/test_isaac_physx_bridge.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import ast
import numpy as np
import pytest


def test_retired_bodies_are_held_across_substeps_without_changing_neighbor_or_terminal_state():
    """Exercise bridge native writes; real PhysX clone collision isolation is checked on the workstation."""
    import torch

    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ('retire_flight_rows', 'hold_retired_flight_rows')]
    native_cls = ast.ClassDef(name='NativeRetirement', bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[native_cls], type_ignores=[])), str(source), 'exec'),
         namespace)
    env = namespace['NativeRetirement']()
    env.num_envs, env.device = 4, 'cpu'
    env.scene = SimpleNamespace(env_origins=torch.tensor([[0., 0, 0], [100., 0, 0], [200., 0, 0], [300., 0, 0]]))
    env._mission_origin_offset = torch.tensor([[3., 0, 0]])
    terminal = SimpleNamespace(position_m=torch.tensor([[1., 2, 3]]).repeat(4, 1),
                               quaternion_xyzw=torch.tensor([[0., 0, 0, 1]]).repeat(4, 1),
                               linear_velocity_mps=torch.ones(4, 3))
    pose = torch.cat((terminal.position_m + env.scene.env_origins + env._mission_origin_offset,
                      terminal.quaternion_xyzw), dim=1)
    velocity = torch.ones(4, 6)
    wrench = torch.ones(4, 6)
    baseline = pose.clone()

    def set_pose(root_pose, env_ids):
        pose[env_ids] = root_pose

    def set_velocity(root_velocity, env_ids):
        velocity[env_ids] = root_velocity

    def reset_wrench(env_ids):
        wrench[env_ids] = 0

    env._inspector = SimpleNamespace(write_root_pose_to_sim_index=set_pose,
        write_root_link_velocity_to_sim_index=set_velocity,
        permanent_wrench_composer=SimpleNamespace(reset=reset_wrench))
    env.retire_flight_rows(torch.tensor([0, 2]), terminal)
    for step in range(1, 6):
        # Inject physical movement/forces between native boundaries; holding must persist beyond one call.
        pose[:, :3] += 1
        velocity[:] = 3
        wrench[:] = 4
        env.hold_retired_flight_rows()
        torch.testing.assert_close(pose[[0, 2]], baseline[[0, 2]], rtol=0, atol=0)
        torch.testing.assert_close(pose[[1, 3], :3], baseline[[1, 3], :3] + step, rtol=0, atol=0)
        assert not velocity[[0, 2]].any() and not wrench[[0, 2]].any()
        assert (velocity[[1, 3]] == 3).all() and (wrench[[1, 3]] == 4).all()
    assert torch.equal(terminal.linear_velocity_mps, torch.ones(4, 3))


def test_physics_substeps_rotate_real_valve_wrench_without_advancing_valves_twice():
    """Exercise the bridge callbacks with actual core actuation and a recording native-force sink."""
    import math
    import torch
    from autonomous.environment.inspection_environment import InspectionEnvironment
    from interface.group1.group1_inspector import inspector_mission

    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_pre_physics_step', '_apply_action')]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    task = InspectionEnvironment(inspector_mission(FreeFlyerConfig(), use_published_thrusters=True))
    state = SimpleNamespace(quaternion_xyzw=torch.tensor([[0., 0., 0., 1.]]))
    records = []
    def receive(**kwargs):
        records.append({key: value.clone() if hasattr(value, 'clone') else value for key, value in kwargs.items()})
    native = SimpleNamespace(task=task, _read_inspector_state=lambda: state, external_dynamics=None,
                             _forces_world_n=torch.zeros(1, 1, 3), _torques_world_nm=torch.zeros(1, 1, 3),
                             _body_ids=[0], _inspector=SimpleNamespace(permanent_wrench_composer=
                                                                     SimpleNamespace(set_forces_and_torques_index=receive)))
    for _ in range(10):
        namespace['_pre_physics_step'](native, torch.tensor([[.5, 0., 0., 0., 0., 0.]]))
    fuel = task.thrusters.fuel_kg.clone()
    namespace['_apply_action'](native)
    state.quaternion_xyzw = torch.tensor([[0., 0., math.sqrt(.5), math.sqrt(.5)]])
    namespace['_apply_action'](native)
    torch.testing.assert_close(task.thrusters.fuel_kg, fuel)
    torch.testing.assert_close(records[1]['forces'][:, :, 1], records[0]['forces'][:, :, 0], atol=1e-7, rtol=0)
    assert records[1]['is_global'] and task._wrench_samples == 2


def test_capture_snapshot_reads_uncached_view_and_current_lab_clock_api():
    path = Path(__file__).resolve().parents[3] / "interface/isaac/isaac_physx_bridge.py"
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "IsaacInspectionEnv")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "get_capture_snapshot")
    namespace = {}
    exec("from __future__ import annotations\n" + ast.unparse(method), namespace)
    pose = np.array([[35., 0, 0, 0, 0, 0, 1]])
    view = SimpleNamespace(
        get_transforms=lambda: SimpleNamespace(numpy=lambda: pose),
        get_velocities=lambda: SimpleNamespace(numpy=lambda: np.zeros((1, 6))))
    env = SimpleNamespace(_inspector=SimpleNamespace(root_view=view), common_step_counter=7,
                          sim=SimpleNamespace(get_physics_step_count=lambda: 35))
    before = namespace["get_capture_snapshot"](env)
    pose[0, 0] = 34.
    after = namespace["get_capture_snapshot"](env)
    assert before["pose"][0, 0] == 35. and after["pose"][0, 0] == 34.
    assert before["physics_step"] == 35 and before["control_step"] == 7


def test_external_wrench_updates_from_real_pose_without_accumulating_into_thrusters():
    """Two physics substeps add a changed external force exactly once, retaining commanded buffers."""
    import torch
    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_apply_action')
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    state = SimpleNamespace(position_m=torch.tensor([[30., 0., 0.]]),
                            quaternion_xyzw=torch.tensor([[0., 0., 0., 1.]]))
    values, inputs = [], []
    def wrench(position, rotation, seconds):
        inputs.append((position.copy(), rotation.copy(), seconds))
        return position * .01, np.array([.1, .2, .3])
    env = SimpleNamespace(_read_inspector_state=lambda: state, device="cpu", step_dt=.1, _external_step=10,
        _visual_target_center_offset_m=[0,0,0], _mission_origin_offset_m=[0,0,0], _body_ids=[0],
        external_dynamics=SimpleNamespace(wrench=wrench), task=SimpleNamespace(thrusters=None, mission_cfg=FreeFlyerConfig()),
        _inspector=SimpleNamespace(permanent_wrench_composer=SimpleNamespace(
            set_forces_and_torques_index=lambda **kw: values.append(kw))),
        _forces_world_n=torch.tensor([[[1.,0.,0.]]]), _torques_world_nm=torch.zeros(1,1,3))
    namespace['_apply_action'](env)
    state.position_m[0,0] = 31
    namespace['_apply_action'](env)
    assert inputs[0][2] == inputs[1][2] == 1.
    assert values[0]['forces'][0,0,0].item() == pytest.approx(1.30)
    assert values[1]['forces'][0,0,0].item() == pytest.approx(1.31)
    assert env._forces_world_n[0,0,0].item() == 1.


def test_environment_initialization_preserves_integer_steps_without_seconds_round_trip():
    source=Path(__file__).resolve().parents[3]/'interface/isaac/isaac_physx_bridge.py'
    cls=next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
             if isinstance(n,ast.ClassDef) and n.name=='IsaacInspectionEnv')
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    assignment=next(n for n in init.body if isinstance(n,ast.Assign) and
                    any(isinstance(t,ast.Attribute) and t.attr=='mission_cfg' for t in n.targets))
    # 43 * .1 / .1 evaluates below 43. The old int(seconds / dt) lost a step.
    for steps in (1,43,81,6001,12001):
        cfg=SimpleNamespace(mission=FreeFlyerConfig(episode_length_steps=steps),episode_length_s=steps*.1)
        env=SimpleNamespace(step_dt=.1)
        exec(compile(ast.Module(body=[assignment],type_ignores=[]),str(source),'exec'),
             {'self':env,'cfg':cfg,'replace':replace})
        assert env.mission_cfg.episode_length_steps==steps


def test_contact_snapshot_published_once_before_native_done_and_reward_evaluation():
    """The two native callbacks see the same contact, including a short contact already consumed from the monitor."""
    import torch

    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_evaluate_task_step')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    events, samples = [], [(True, True), (False, True)]
    task = SimpleNamespace(update_collision_observation=lambda *args: events.append(('contact', args)),
                           step=lambda *args, **kw: events.append(('step', kw['step_id'])))
    state = SimpleNamespace(position_m=torch.zeros(1, 3), quaternion_xyzw=torch.tensor([[0., 0., 0., 1.]]),
                            linear_velocity_mps=torch.zeros(1, 3), angular_velocity_radps=torch.zeros(1, 3))
    env = SimpleNamespace(task=task, _contact_step_id=None, common_step_counter=1, episode_length_buf=[1],
                          _read_inspector_state=lambda: state,
                          _contact_monitor=SimpleNamespace(snapshot=lambda: samples.pop(0)))
    namespace['_evaluate_task_step'](env)
    namespace['_evaluate_task_step'](env)
    env.common_step_counter = 2
    namespace['_evaluate_task_step'](env)
    assert events == [('contact', (True, True)), ('step', 1), ('step', 1),
                      ('contact', (False, True)), ('step', 2)]


@pytest.mark.parametrize('enabled,manual,radius,contact,terminated', [
    (False, False, 19., None, True), (True, False, 19., None, True), (True, True, 19., None, False),
    (False, False, 30., True, True), (True, False, 30., True, True), (True, True, 30., True, False),
])
def test_native_done_callback_uses_core_manual_safety_boundary(enabled, manual, radius, contact, terminated):
    """Manual tolerance is decided before Isaac's done callback; enabling the panel alone preserves strict safety."""
    import torch
    from autonomous.environment.definitions import TargetRelativeState
    from autonomous.environment.inspection_environment import InspectionEnvironment

    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ('_evaluate_task_step', '_get_dones', '_get_rewards')]
    native_cls = ast.ClassDef(name='NativeCallbacks', bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[native_cls], type_ignores=[])), str(source), 'exec'),
         namespace)
    task = InspectionEnvironment(FreeFlyerConfig())
    task.reset()
    task.enable_interactive_recovery(enabled)
    task.set_manual_control(manual)
    state = TargetRelativeState(torch.tensor([[radius, 0., 0.]]), torch.tensor([[0., 0., 0., 1.]]),
                                torch.zeros(1, 3), torch.zeros(1, 3))
    env = namespace['NativeCallbacks']()
    env.task, env._contact_step_id, env.common_step_counter = task, None, 1
    env.episode_length_buf, env._read_inspector_state = torch.tensor([1]), lambda: state
    env._contact_monitor = SimpleNamespace(snapshot=lambda: (contact, contact is not None))
    done, timeout = env._get_dones()
    row = task.get_last_telemetry()
    assert bool(done[0]) is terminated and not bool(timeout[0])
    assert bool(row['safety_failed'][0])
    assert row['collision_detected'] is contact and bool(row['keepout_violation'][0]) is (radius < 20.)
    assert torch.equal(env._get_rewards(), row['reward'])
    assert task.step_count.item() == 1


@pytest.mark.parametrize('bad_field,value', [('position_m', float('nan')), ('linear_velocity_mps', float('inf')),
                                             ('angular_velocity_radps', float('nan')), ('quaternion_xyzw', 0.)])
def test_native_invalid_state_stops_before_core_recovery_can_continue(bad_field, value):
    import torch

    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_evaluate_task_step')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    state = SimpleNamespace(position_m=torch.zeros(1, 3), quaternion_xyzw=torch.tensor([[0., 0., 0., 1.]]),
                            linear_velocity_mps=torch.zeros(1, 3), angular_velocity_radps=torch.zeros(1, 3))
    calls, failures = [], []
    env = SimpleNamespace(_read_inspector_state=lambda: state, _contact_step_id=None, common_step_counter=1,
                          _contact_monitor=None, task=SimpleNamespace(step=lambda *args, **kw: calls.append(True),
                                                                     note_runtime_failure=failures.append))
    getattr(state, bad_field)[:] = value
    with pytest.raises(RuntimeError, match='invalid Inspector state'):
        namespace['_evaluate_task_step'](env)
    assert not calls and failures == ['PhysX returned invalid Inspector state; flight stopped']


def test_contact_lifecycle_resets_after_native_reset_and_closes_before_scene():
    """A reset may flush native callbacks; clear their old pair state after reset, not before it."""
    source = Path(__file__).resolve().parents[3] / 'interface/isaac/isaac_physx_bridge.py'
    cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
               if isinstance(n, ast.ClassDef) and n.name == 'IsaacInspectionEnv')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('reset', 'close')]
    events = []
    class Parent:
        def reset(self, **kwargs):
            events.append('native reset')
            assert self._explicit_reset
            return 'new observation'
        def close(self): events.append('native close')
    test_class = ast.ClassDef(name='Bridge', bases=[ast.Name(id='Parent', ctx=ast.Load())],
                             keywords=[], body=methods, decorator_list=[])
    namespace = {'Parent': Parent}
    module = ast.fix_missing_locations(ast.Module(body=[test_class], type_ignores=[]))
    exec(compile(module, str(source), 'exec'), namespace)
    bridge = namespace['Bridge']()
    bridge._contact_monitor = SimpleNamespace(reset=lambda: events.append('contact reset'),
                                              close=lambda: events.append('contact close'))
    bridge.inspection_lighting = SimpleNamespace(close=lambda: events.append('lighting close'))
    bridge._contact_step_id = 100
    assert bridge.reset(seed=9) == 'new observation'
    assert not bridge._explicit_reset and bridge._contact_step_id is None and bridge._pending_episode_seed == 9
    bridge.close()
    assert events == ['native reset', 'contact reset', 'contact close', 'lighting close', 'native close']


@pytest.mark.parametrize("controller,scene,mode,history,segment,checked,geometry,commands", [
    ("scripted", "group1", "jwst", False, False, False, True, True),
    ("scripted", "group1", "roman", False, False, False, False, False),
    ("scripted", "simple", "jwst", False, False, False, False, False),
    ("ppo", "group1", "jwst", True, False, False, False, False),
    # In the component scenes every BC model receives the geometry and the component commands, checked or not.
    ("bc", "group1", "jwst", False, False, False, True, True),
    ("bc", "group1", "solar", False, True, False, True, True),
    ("bc", "group1", "jwst", False, False, True, True, True),
    # Outside the component scenes a checked model with region history still gets no geometry and no commands.
    ("bc", "group1", "roman", True, False, True, False, False),
    ("bc", "simple", "jwst", True, False, True, False, False),
])
def test_region_geometry_and_commands_follow_the_controller_and_scene(monkeypatch, tmp_path, controller, scene, mode,
                                                                      history, segment, checked, geometry, commands):
    from autonomous.evaluation.artifact_io import atomic_json
    from interface import policy_registry
    from tests.helpers import native_environment_config_builder

    model = tmp_path / "model"
    atomic_json(model / "training_report.json", {"capabilities": {
        "nominal": True, "hover": False, "abort_return": False, "viewpoint": checked}})
    if checked:
        atomic_json(model / "model_info.json", {"validations": {"region_static": {"process": {"status": "qualified"}}}})
    monkeypatch.setattr(policy_registry, "load_policy_module", lambda name, kind: SimpleNamespace())
    build = native_environment_config_builder(lambda: SimpleNamespace(
        scene=SimpleNamespace(), sim=SimpleNamespace(), decimation=5,
        mission=FreeFlyerConfig(region_history_enabled=history,
                                inspection_mode="segment_total_nbv" if segment else "total_nbv")))
    args = SimpleNamespace(controller=controller, scene_source=scene, group1_scene_mode=mode, device="cpu",
                           display_speed=1, seed=1, max_steps=100, scene_usd="scene.usda", group1_scene_usd="",
                           target_usd="", experiment_plan=None, checkpoint=str(model / "policy.pt"))
    cfg = build(args, None)
    assert (cfg.enable_region_inspection, cfg.enable_region_commands) == (geometry, commands)
