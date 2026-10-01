"""Tests corresponding to interface/isaac/test_isaac_physx_bridge.py."""

from autonomous.environment.definitions import FreeFlyerConfig
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import ast
import numpy as np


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
    native = SimpleNamespace(task=task, _read_inspector_state=lambda: state,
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
