"""Shared local test doubles and small fixture factories; no real jobs."""

from autonomous.controllers import ppo_controller as ppo
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.task_rules import evaluate_safety_and_outcome
from autonomous.evaluation.recorder import FlightRunRecorder
from autonomous.evaluation.recorder import TELEMETRY_CSV_GROUPS
from autonomous.evaluation.recorder import INTERACTIVE_TELEMETRY_DEFAULTS
from interface.run_config import defaults
from interface.run_config import validate_config
from interface.group2.group2_adapter import serialize_inspector_state
from pathlib import Path
from types import SimpleNamespace
import asyncio
import json
import numpy as np
import pytest
import sys


def start(manager,**options):
    cfg=validate_config({'scene':options.get('scene','group1')})
    cfg['capture']['enabled']=False;cfg['stream']=False;cfg.update(options)
    return manager.start(cfg)

def add_pair(storage,step):
    p=storage.prepare_frame();(p/'a.png').write_bytes(b'RT'+bytes([step%255]));(p/'b.png').write_bytes(b'PT'+bytes([step%255]))
    return storage.commit_pair({
        'episode_id':storage.episode['episode_id'],'seed':1,'control_step':step,
        'dt_s':.1,'sim_time_s':step*.1,'state_source':'truth','coordinate_frame':'target',
        'units':'m-rad-s','quaternion_order':'xyzw','freeze_check':'passed',
        'camera_pose_source':'physx_world_pose_with_fixed_camera_extrinsics',
        'true_state':{'position_m':[35,0,0],'quaternion_xyzw':[0,0,0,1],
                      'linear_velocity_mps':[0,0,0],'angular_velocity_radps':[0,0,0]}},
        realtime_rgb=p/'a.png',pathtraced_rgb=p/'b.png')


def state(position=(35, 0, 0)):
    return TargetRelativeState(np.array([position]), np.array([[0, 0, 0, 1]]),
                               np.zeros((1, 3)), np.zeros((1, 3)))

class Timeline:
    def __init__(self, playing=True, automatic=True):
        self.playing, self.automatic, self.time = playing, automatic, 12.3
    def is_playing(self): return self.playing
    def is_auto_updating(self): return self.automatic
    def get_current_time(self): return self.time
    def pause(self): self.playing = False
    def play(self): self.playing = True
    def set_auto_update(self, value): self.automatic = value
    def commit_silently(self): pass
    def stop(self): pytest.fail("capture must never stop PhysX")

class Viewport:
    updates_enabled = True
    freeze_frame = False
    camera_path = "/Overview"
    render_product_path = "/OverviewRender"
    _resolution = (800, 600)
    def get_texture_resolution(self): return self._resolution
    def set_texture_resolution(self, value): self._resolution = tuple(value)
    async def wait_for_rendered_frames(self, frames):
        for _ in range(frames):
            await asyncio.sleep(0)

class Settings(dict):
    def set(self, key, value): self[key] = value
    def destroy_item(self, key): self.pop(key, None)

def store_pair(storage, step, *, frame_id=None, true_state=None):
    """Small real PNGs exercise publication/deletion without Isaac rendering."""
    from PIL import Image
    incoming = storage.prepare_frame()
    for renderer, color in (("rt", (step % 256, 40, 50)), ("pt", (60, step % 256, 80))):
        Image.new("RGB", (4, 3), color).save(incoming / f"{renderer}.png")
    return storage.commit_pair(
        {"episode_id": storage.episode["episode_id"], "seed": storage.episode["seed"],
         "control_step": step, "frame_id": step if frame_id is None else frame_id,
         "dt_s": .1, "sim_time_s": step * .1,
         "true_state": serialize_inspector_state(state()) if true_state is None else true_state,
         "state_source": "truth", "coordinate_frame": "target", "units": "m-rad-s",
         "quaternion_order": "xyzw", "freeze_check": "passed",
         "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics"},
        realtime_rgb=incoming / "rt.png", pathtraced_rgb=incoming / "pt.png")


def row(step, **changes):
    # Leave optional cycle fields absent so the recorder can supply its legacy/configuration defaults.
    optional_cycle_fields = {"cycle_id", "cycle_completed", "unique_coverage_fraction", "coverage_target", "inspection_target"}
    optional_cycle_fields.update(INTERACTIVE_TELEMETRY_DEFAULTS)
    value = {field: 0 for _, fields in TELEMETRY_CSV_GROUPS for field in fields if field not in optional_cycle_fields}
    value.update(episode_id=1,seed=22,step=step,dt_s=.1,phase='inspect',backend='cpu-test',observation_version='test',
                 range_m=15+step*.001,position_x_m=15+step*.001,standoff_error_m=step*.001,
                 camera_pointing_error_deg=step%37,camera_aligned=step%2==0,coverage_fraction=min(1,step/100),
                 reward=(10 if step%5==0 else -1),speed_mps=.3,angular_speed_radps=.04,
                 translation_effort_ns=.01,attitude_effort_nms=.005,termination_reason='',episode_status='running')
    value.update(changes)
    if 'abort_id' not in changes:
        value['abort_id'] = int(bool(value['abort_requested']))
    if 'abort_completed_event' not in changes:
        value['abort_completed_event'] = bool(value['abort_success'])
    return value

def recorder(root, cfg=None):
    args=SimpleNamespace(out_dir=str(root),run_id='cpu-test',backend='test',gate_min_episodes=1,abort_every=0)
    return FlightRunRecorder(args,cfg or FreeFlyerConfig(standoff_m=15,keepout_m=10))

def evaluation(cfg, *, abort=False, distance=None):
    return evaluate_safety_and_outcome(phase=np.array([int(MissionPhase.INSPECT)]),abort_requested=np.array([abort]),
        range_m=np.array([cfg.standoff_m if distance is None else distance]),speed_mps=np.array([0.]),
        corridor_angle_deg=np.array([0.]),radial_velocity_mps=np.array([0.]),cfg=cfg)


def checkpoint_bundle(tmp_path):
    run = tmp_path / "saved run"
    (run / "params").mkdir(parents=True)
    path = run / "model_18.pt"
    path.write_bytes(b"test fixture; not trained weights")
    config = {"class_name": "OnPolicyRunner", "actor": {"obs_normalization": True}}
    (run / "params/agent.yaml").write_text(json.dumps(config), encoding="utf-8")
    return path

def install_loader_doubles(monkeypatch, *, load_error=None):
    calls = {}
    class Wrapper:
        def __init__(self, environment, **kwargs):
            calls["wrapped"] = environment
            calls["wrapper_options"] = kwargs
            self.device, self.num_envs = environment.device, environment.num_envs
    class OnPolicyRunner:
        def __init__(self, wrapper, config, **kwargs):
            calls["config"] = config
            calls["runner_options"] = kwargs
        def load(self, path, **kwargs):
            calls["load"] = (path, kwargs)
            if load_error:
                raise load_error
        def get_inference_policy(self, **kwargs):
            calls["inference"] = kwargs
            return "loaded policy including normalization"
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=json.loads))
    monkeypatch.setitem(sys.modules, "isaaclab_rl.rsl_rl", SimpleNamespace(RslRlVecEnvWrapper=Wrapper))
    monkeypatch.setitem(sys.modules, "rsl_rl.runners", SimpleNamespace(OnPolicyRunner=OnPolicyRunner))
    monkeypatch.setattr(ppo.PPOFlightController, "reset", lambda self: calls.update(reset=True))
    return calls


ROOT = Path(__file__).resolve().parents[1]


def native_environment_config_builder(config_factory):
    """Use the real native config builder with a lightweight config type, without starting/importing Kit.

    Only this production function is compiled. Its task, policy and physical-configuration imports remain
    real, so moving the function cannot turn configuration integration tests into copied implementations.
    """
    import argparse
    import ast
    from dataclasses import replace

    source = Path(__file__).resolve().parents[1] / "interface/isaac/isaac_physx_bridge.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "build_environment_config")
    namespace = {"argparse": argparse, "Path": Path, "replace": replace,
                 "IsaacInspectionEnvCfg": config_factory}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["build_environment_config"]


def perception_gate_spec(root, **changes):
    """Write a gate spec that passes every pre-Kit check (shape, Group 2 taxonomy, checkpoint sha256) without a model.

    The checkpoint is a small file of plain bytes: the settings checks hash it but only the real gate loads it.
    """
    import hashlib

    from interface.group2 import perception_gate as gate_module

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(b"not a network, only hashed by the settings checks")
    names = ["background", "mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli",
             "inspector"]
    classes = {name: index for index, name in enumerate(names)}
    spec = {
        "schema": gate_module.SPEC_SCHEMA,
        "model": {"kind": "deeplabv3_r50", "model": "deeplabv3_r50", "variant": "deeplabv3_r50_s1",
                  "model_id": "deeplabv3_r50_s1_g2_squash", "input_mode": "g2_squash", "checkpoint": str(checkpoint),
                  "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "classes": classes},
        "class_names": names, "target_families": names[1:-1], "excluded_families": [names[0], names[-1]],
        "theta": 0.5, "max_dwell_captures": 1, "enforce": True, "counterfactual": True, "device": "cpu",
        "batch_size": 1, "cudnn_deterministic": True, "mask_png_compress": 1,
    }
    spec.update(changes)
    path = root / "gate_spec.json"
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
