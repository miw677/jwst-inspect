"""Isaac Lab / PhysX bridge for the Group 3 inspection environment.

Import after AppLauncher starts Isaac. Native callbacks read/write rigid-body buffers and delegate task,
navigation and actuator calculations to autonomous.environment.inspection_environment.InspectionEnvironment.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from autonomous.environment.definitions import (
    ACTION_SIZE, OBSERVATION_SIZE, DEFAULT_MISSION_CONFIG, FreeFlyerConfig, TargetRelativeState,
)
from autonomous.environment.inspection_environment import InspectionEnvironment
from interface.isaac.isaac_scene_loader import (
    DEFAULT_SIMPLE_SCENE_USD, INSPECTOR_PRIM_PATTERN, load_scene,
)
from interface.isaac.isaac_camera_display import IsaacFlightVisualization
from interface.group1.group1_adapter import DEFAULT_GROUP1_SCENE_MODE


# =============================================================================
# ISAAC TIMING, SCENE AND RIGID-BODY CONFIGURATION
# =============================================================================
@configclass
class IsaacInspectionEnvCfg(DirectRLEnvCfg):
    """Isaac-specific settings plus the simulator-independent mission config."""

    # Engine timing and policy dimensions come from the shared task contract.
    episode_length_s = DEFAULT_MISSION_CONFIG.episode_length_steps * DEFAULT_MISSION_CONFIG.dt_s
    decimation = 5
    action_space = ACTION_SIZE
    observation_space = OBSERVATION_SIZE
    state_space = 0
    debug_vis = False

    # Physics and replicated environment layout.
    sim: SimulationCfg = SimulationCfg(
        dt=DEFAULT_MISSION_CONFIG.dt_s / decimation,
        render_interval=decimation,
        gravity=(0.0, 0.0, 0.0),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=100.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    # Task configuration and the scene assets selected by the launcher.
    mission: FreeFlyerConfig = DEFAULT_MISSION_CONFIG
    scene_source: str = os.environ.get("AUTONOMOUS_SCENE_SOURCE", "simple")
    scene_usd_path: str = os.environ.get("AUTONOMOUS_SCENE_USD", str(DEFAULT_SIMPLE_SCENE_USD))
    group1_scene_usd_path: str = os.environ.get("GROUP1_SCENE_USD", "")
    group1_scene_mode: str = os.environ.get("GROUP1_SCENE_MODE", DEFAULT_GROUP1_SCENE_MODE)
    target_usd_path: str = os.environ.get("JWST_TARGET_USD", "")
    # Bind the Inspector authored in the loaded scene rather than spawning another body.
    inspector: RigidObjectCfg = RigidObjectCfg(
        prim_path=INSPECTOR_PRIM_PATTERN,
        spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(37.5, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )


class IsaacInspectionEnv(DirectRLEnv):
    """Adapt the native engine lifecycle to a simulator-independent task instance."""

    cfg: IsaacInspectionEnvCfg

    # ====================================================================================================
    # INITIALIZATION AND SCENE BINDING
    # ====================================================================================================
    def __init__(self, cfg, render_mode=None, **kwargs):
        """Initialize the native engine, then bind the core task, world-frame wrench buffers and flight display."""

        # The parent calls _setup_scene(), so its scene-related attributes must exist before super().__init__.
        self._pending_episode_seed = int(cfg.seed or 0)
        self._loaded_scene = None
        self._mission_origin_offset_m = (0., 0., 0.)
        self._visual_target_center_offset_m = (0., 0., 0.)
        super().__init__(cfg, render_mode, **kwargs)

        # Keep the task's integer episode limit; only adopt the actual engine control interval.
        self.mission_cfg = replace(cfg.mission, dt_s=float(self.step_dt))
        self._mission_origin_offset = torch.tensor(
            self._mission_origin_offset_m, dtype=torch.float32, device=self.device,
        ).reshape(1, 3)
        visual_target_relative_m = [
            visual_center - mission_origin
            for visual_center, mission_origin in zip(self._visual_target_center_offset_m, self._mission_origin_offset_m)
        ]
        self.task = InspectionEnvironment(
            self.mission_cfg, self.num_envs, self.device,
            visual_target_relative_m=visual_target_relative_m,
        )

        # Buffers are (environment, rigid body, XYZ), expressed in world axes and physical N / N*m units.
        self._body_ids = self._inspector.find_bodies(".*")[0]
        self._forces_world_n = torch.zeros(self.num_envs, len(self._body_ids), 3, device=self.device)
        self._torques_world_nm = torch.zeros_like(self._forces_world_n)
        self._explicit_reset = False

        # Display reads the composed stage after the engine and task are ready.
        import omni.usd

        self._visualization = IsaacFlightVisualization(omni.usd.get_context().get_stage())

    def _setup_scene(self) -> None:
        """Load the selected USD and register its Inspector rigid body."""

        import omni.usd

        self._loaded_scene = load_scene(
            omni.usd.get_context().get_stage(),
            scene_source=self.cfg.scene_source,
            simple_scene_usd_path=self.cfg.scene_usd_path,
            group1_scene_usd_path=self.cfg.group1_scene_usd_path,
            group1_scene_mode=self.cfg.group1_scene_mode,
            target_usd_path=self.cfg.target_usd_path,
            mission=self.cfg.mission,
        )
        self.cfg.mission = self._loaded_scene.mission
        self._mission_origin_offset_m = self._loaded_scene.mission_origin_m
        self._visual_target_center_offset_m = self._loaded_scene.visual_target_center_m
        print(
            f"Loaded {self._loaded_scene.scene_source} scene contract: "
            f"keepout={self.cfg.mission.keepout_m:.3f}m "
            f"standoff={self.cfg.mission.standoff_m:.3f}m "
            f"outer_range={self.cfg.mission.max_range_m:.3f}m",
            flush=True,
        )

        self._inspector = RigidObject(self.cfg.inspector)
        self.scene.rigid_objects["inspector"] = self._inspector
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

    # ====================================================================================================
    # EXPLICIT AND AUTOMATIC EPISODE RESET
    # ====================================================================================================
    def reset(self, seed=None, options=None):
        """Mark an explicit episode reset so the core can distinguish it from the engine's automatic reset."""

        if seed is not None:
            self._pending_episode_seed = int(seed)
        self._explicit_reset = True
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._explicit_reset = False

    def _reset_idx(self, env_ids):
        """Reset selected task histories and write their initial world poses/velocities into PhysX."""

        # Preserve the native body/engine reset order before asking the core for initial conditions.
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self._inspector.reset(env_ids)
        super()._reset_idx(env_ids)
        initial = self.task.reset(
            env_ids, seed=self._pending_episode_seed, preserve_terminal=not self._explicit_reset,
        )

        # Translate only position into world coordinates; preserve the core's XYZW and world-axis velocities.
        position_world_m = initial.position_m + self.scene.env_origins[env_ids] + self._mission_origin_offset
        pose = torch.cat((position_world_m, initial.quaternion_xyzw), dim=1)
        velocity = torch.cat((initial.linear_velocity_mps, initial.angular_velocity_radps), dim=1)
        self._inspector.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self._inspector.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)

        # Only environment 0 is displayed; env_ids can contain a subset in any order.
        ids = env_ids.detach().cpu().tolist()
        if 0 in ids:
            self._visualization.reset(pose[ids.index(0), :3].detach().cpu().tolist())

    # ====================================================================================================
    # NATIVE ACTION, OUTCOME AND OBSERVATION CALLBACKS
    # ====================================================================================================
    def _pre_physics_step(self, actions):
        """Let the core apply actuator limits/delay, then broadcast its commands to the Inspector body buffers."""

        quaternion = self._read_inspector_state().quaternion_xyzw if self.task.thrusters is not None else None
        forces, torques = self.task.prepare_action(actions, quaternion)
        self._forces_world_n[:] = forces[:, None, :]
        self._torques_world_nm[:] = torques[:, None, :]

    def _apply_action(self) -> None:
        """Apply the prepared world-frame wrench to the Inspector rigid body."""

        if self.task.thrusters is not None:
            forces, torques = self.task.physical_wrench(self._read_inspector_state().quaternion_xyzw)
            self._forces_world_n[:] = forces[:, None, :]
            self._torques_world_nm[:] = torques[:, None, :]
        forces = self._forces_world_n
        if self.task.mission_cfg.relative_motion_model != "none":
            # E.1: the environmental CW force is added per substep and never stored with thrust, so control
            # effort, recorded actions and the propellant ledger exclude it.
            environment = self.task.relative_motion_force(self._read_inspector_state())
            forces = forces + environment[:, None, :].to(dtype=forces.dtype, device=forces.device)
        self._inspector.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces,
            torques=self._torques_world_nm,
            body_ids=self._body_ids,
            is_global=True,
        )

    def _get_dones(self):
        """Return (N,) termination and time-out flags from the core's shared per-step evaluation."""

        _, terminated, truncated = self._evaluate_task_step()
        return terminated, truncated

    def _get_rewards(self):
        """Return (N,) rewards from the same cached core evaluation used by the termination callback."""

        reward, _, _ = self._evaluate_task_step()
        return reward

    def _get_observations(self):
        """Use the same current state for display and the core's policy observation builder."""

        state = self._read_inspector_state()
        self._update_visualization(state)
        return {"policy": self.task.build_policy_observation(state)}

    # ====================================================================================================
    # PUBLIC TASK INPUTS, RECORDS AND CAPTURE DATA
    # ====================================================================================================
    def get_controller_inputs(self, observation):
        """Forward the policy observation and current state to the core's controller-input adapter."""

        return self.task.get_controller_inputs(observation["policy"], self._read_inspector_state())

    def get_last_telemetry(self):
        """Return the core's recorded step, including a terminal step retained across automatic reset."""

        return self.task.get_last_telemetry()

    def request_flight_command(self, command, **context):
        """Forward a user maneuver and fresh physical state to the core's authoritative state check."""
        return self.task.request_flight_command(command, self._read_inspector_state(), **context)

    def flight_state(self):
        """Expose the current core phase for user controls and pre-action image metadata."""
        return self.task.flight_state()

    def get_true_state(self) -> TargetRelativeState:
        """Return GT kinematics in the same target-relative contract as Group 2."""

        state = self._read_inspector_state()
        return TargetRelativeState(
            position_m=state.position_m.detach().cpu().numpy().copy(),
            quaternion_xyzw=state.quaternion_xyzw.detach().cpu().numpy().copy(),
            linear_velocity_mps=state.linear_velocity_mps.detach().cpu().numpy().copy(),
            angular_velocity_radps=state.angular_velocity_radps.detach().cpu().numpy().copy(),
        )

    def get_capture_snapshot(self) -> dict[str, Any]:
        """Read uncached PhysX buffers so capture cannot hide an extra step.

        Isaac Lab 3.0's root_view returns Warp arrays. Public data properties cache by control-step timestamp;
        bypass those properties here to verify that capture did not advance physics between control steps.
        """
        return {
            "pose": self._inspector.root_view.get_transforms().numpy().copy(),
            "velocity": self._inspector.root_view.get_velocities().numpy().copy(),
            "physics_step": int(self.sim.get_physics_step_count()),
            "control_step": int(self.common_step_counter),
        }

    def get_scene_metadata(self) -> dict[str, Any]:
        """Return the selected scene contract for benchmark provenance."""

        if self._loaded_scene is None:
            raise RuntimeError("scene has not been loaded")
        return self._loaded_scene.as_metadata()

    def set_abort_trigger_step(self, step):
        """Forward the configured abort schedule to the core task."""

        self.task.set_abort_trigger_step(step)

    def set_episode_step_limit(self, steps):
        """Forward an experiment's bounded deadline; core termination still owns native auto-reset."""
        self.task.set_episode_step_limit(steps)

    # ====================================================================================================
    # INTERNAL STATE READING, TASK EVALUATION AND DISPLAY
    # ====================================================================================================
    def _read_inspector_state(self) -> TargetRelativeState:
        """Read batched Torch kinematics relative to the mission origin.

        Position and linear velocity refer to the same actor origin, including with an offset COM.
        Orientation and velocities remain in world axes, with XYZW quaternions.
        """

        mission_origins = self.scene.env_origins + self._mission_origin_offset
        position = self._inspector.data.root_pos_w.torch - mission_origins
        # Preserve Isaac Lab 3.0's XYZW data-buffer order throughout the task and controller layers.
        quaternion_xyzw = self._inspector.data.root_quat_w.torch
        return TargetRelativeState(
            position_m=position,
            quaternion_xyzw=quaternion_xyzw,
            linear_velocity_mps=self._inspector.data.root_link_lin_vel_w.torch,
            angular_velocity_radps=self._inspector.data.root_ang_vel_w.torch,
        )

    def _evaluate_task_step(self):
        """Delegate to the core's step cache; reward/done callbacks must not advance task history twice."""

        return self.task.step(self._read_inspector_state(), self.episode_length_buf, step_id=self.common_step_counter)

    def _update_visualization(self, state: TargetRelativeState) -> None:
        """Forward environment 0's world pose and core-computed camera pointing to the display adapter."""

        boresight, _, aligned = self.task.compute_camera_pointing(state)
        position_world_m = self._inspector.data.root_pos_w.torch[0].detach().cpu().tolist()
        camera_boresight_world = boresight[0].detach().cpu().tolist()
        visual_target_world_m = (
            self.scene.env_origins[0] + self._mission_origin_offset[0] + self.task.visual_target[0]
        ).detach().cpu().tolist()
        camera_aligned = bool(aligned[0].item())
        self._visualization.update(
            position_world_m=position_world_m,
            camera_boresight_world=camera_boresight_world,
            visual_target_world_m=visual_target_world_m,
            camera_aligned=camera_aligned,
        )
