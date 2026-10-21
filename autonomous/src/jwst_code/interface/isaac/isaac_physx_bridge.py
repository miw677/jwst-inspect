"""Isaac Lab / PhysX bridge for the Group 3 inspection environment.

Import after AppLauncher starts Isaac. Native callbacks read/write rigid-body buffers and delegate task,
navigation and actuator calculations to autonomous.environment.inspection_environment.InspectionEnvironment.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path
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
    enable_region_inspection: bool = False
    # Component tasks and history toggles; False keeps a BC flight's eight-region history passive.
    enable_region_commands: bool = True
    # Bind the Inspector authored in the loaded scene rather than spawning another body.
    inspector: RigidObjectCfg = RigidObjectCfg(
        prim_path=INSPECTOR_PRIM_PATTERN,
        spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(37.5, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )


def build_environment_config(args: argparse.Namespace, run_config):
    """Resolve one native environment configuration after the caller starts Isaac.

    Flight and PPO training share this builder. Core configuration owns task rules and timing;
    display_speed changes only the render interval, and this function creates no environment.
    """
    from interface.run_config import mission_config, relative_motion_settings
    from interface.policy_registry import load_policy_module

    cfg = IsaacInspectionEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.sim.render_interval = cfg.decimation * args.display_speed
    cfg.seed = args.seed
    cfg.scene_source = args.scene_source
    cfg.group1_scene_mode = args.group1_scene_mode
    cfg.mission = replace(cfg.mission, episode_length_steps=args.max_steps)
    # Comms delays (D.3) and relative motion (E.1) live in the mission config, so the manifest records them.
    cfg.mission = replace(
        cfg.mission, observation_delay_steps=getattr(args, "observation_delay_steps", 0),
        command_delay_steps=getattr(args, "command_delay_steps", 0),
    )
    cfg.mission = replace(cfg.mission, **relative_motion_settings(args))
    if args.scene_source == "group1":
        from interface.group1.group1_inspector import inspector_mission

        # None keeps the existing mode; the flag explicitly opts into the published valve model (D.1-D.4).
        cfg.mission = inspector_mission(
            cfg.mission, use_published_thrusters=True if getattr(args, "published_thrusters", False) else None,
        )
    elif getattr(args, "published_thrusters", False):
        raise ValueError("--published-thrusters requires --scene-source=group1")
    if run_config:
        cfg.mission = mission_config(cfg.mission, run_config)
    from autonomous.environment.parameter_settings import experiment_mission

    cfg.mission = experiment_mission(cfg.mission, getattr(args, "experiment_plan", None))
    policy = load_policy_module(args.controller, "isaac")
    if hasattr(policy, "configure_mission"):
        cfg.mission = policy.configure_mission(cfg.mission, args)
    # Component tasks: always for Scripted, for BC only once its model passed the component launch checks
    # (p5_validate_flight owns that rule; learning_results caches it). A BC flight also loads the eight-region geometry for its passive history
    # or a configured Segment NBV flight, whose planner exists whatever the command setting.
    regional_scene = args.scene_source == "group1" and args.group1_scene_mode in {"jwst", "solar"}
    if args.controller == "bc":
        from interface.learning_results import bc_region_commands_enabled

        cfg.enable_region_commands = regional_scene and bc_region_commands_enabled(getattr(args, "checkpoint", ""))
    else:
        cfg.enable_region_commands = regional_scene and args.controller == "scripted"
    cfg.enable_region_inspection = cfg.enable_region_commands or (regional_scene and args.controller == "bc" and (
        cfg.mission.region_history_enabled or cfg.mission.inspection_mode == "segment_total_nbv"))
    cfg.episode_length_s = args.max_steps * cfg.mission.dt_s
    cfg.scene_usd_path = str(Path(args.scene_usd).expanduser().resolve())
    cfg.group1_scene_usd_path = str(Path(args.group1_scene_usd).expanduser().resolve()) if args.group1_scene_usd else ""
    cfg.target_usd_path = str(Path(args.target_usd).expanduser().resolve()) if args.target_usd else ""
    if cfg.scene_source == "group1" and cfg.target_usd_path:
        raise ValueError("--target-usd is only valid with --scene-source=simple")
    return cfg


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
        self.inspection_lighting = None
        self._contact_monitor = None
        self._contact_step_id = None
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
        self.task = self._create_task(visual_target_relative_m)

        # Buffers are (environment, rigid body, XYZ), expressed in world axes and physical N / N*m units.
        self._body_ids = self._inspector.find_bodies(".*")[0]
        self._forces_world_n = torch.zeros(self.num_envs, len(self._body_ids), 3, device=self.device)
        self._torques_world_nm = torch.zeros_like(self._forces_world_n)
        self._explicit_reset = False
        self.external_dynamics = None
        self.external_wrench = None
        self._external_step = 0

        # Display reads the composed stage after the engine and task are ready.
        import omni.usd

        self._visualization = IsaacFlightVisualization(omni.usd.get_context().get_stage())
        from interface.isaac.isaac_lighting import InspectionLighting

        self.inspection_lighting = InspectionLighting(
            omni.usd.get_context().get_stage(), self._loaded_scene.inspector_prim,
        )
        if self.sim.is_rendering:
            self.inspection_lighting.bind_pose()
        if self._contact_monitor is not None:
            self._contact_monitor.start()

    def _create_task(self, visual_target_relative_m):
        """Construct the ordinary core; explicit Stage 1 adapters may supply batched runtime parameters."""
        return InspectionEnvironment(
            self.mission_cfg, self.num_envs, self.device, visual_target_relative_m=visual_target_relative_m,
            survey_geometry=self._loaded_scene.survey_geometry,
            regional_geometry_factory=self._loaded_scene.regional_geometry_factory,
            regional_commands=self.cfg.enable_region_commands,
        )

    def close(self):
        """Release contact callbacks and restore lamps before the native environment releases its scene."""
        try:
            if self._contact_monitor is not None:
                self._contact_monitor.close()
        finally:
            try:
                if self.inspection_lighting is not None:
                    self.inspection_lighting.close()
            finally:
                super().close()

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
            enable_region_inspection=self.cfg.enable_region_inspection,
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

        # Report API must exist when PhysX parses the body; native subscription starts after initialization.
        if self.num_envs == 1:
            from interface.isaac.isaac_contact_monitor import InspectorContactMonitor

            context = omni.usd.get_context()
            self._contact_monitor = InspectorContactMonitor(
                context.get_stage(), self._loaded_scene.inspector_prim, stage_id=context.get_stage_id(),
            )

        self._inspector = RigidObject(self.cfg.inspector)
        self.scene.rigid_objects["inspector"] = self._inspector
        self.scene.clone_environments(copy_from_source=False)
        # This scene registers loaded assets manually, so InteractiveScene's cfg-asset auto-filter does not run.
        # Use its authoritative collision-group API on both devices; env-ID replication alone is not the contract.
        self.scene.filter_collisions(global_prim_paths=[])

    # ====================================================================================================
    # EXPLICIT AND AUTOMATIC EPISODE RESET
    # ====================================================================================================
    def reset(self, seed=None, options=None):
        """Mark an explicit episode reset so the core can distinguish it from the engine's automatic reset."""

        if seed is not None:
            self._pending_episode_seed = int(seed)
        self._explicit_reset = True
        self._external_step = 0
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._explicit_reset = False
            self._contact_step_id = None
            if self._contact_monitor is not None:
                self._contact_monitor.reset()

    def _reset_idx(self, env_ids):
        """Reset selected task histories and write their initial world poses/velocities into PhysX."""

        # Preserve the native body/engine reset order before asking the core for initial conditions.
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        if hasattr(self, "_retired_flight_rows"):
            self._retired_flight_rows[env_ids] = False
            self._retired_flight_ids = self._retired_flight_rows.nonzero().flatten()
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
        self._external_step = int(self.task.step_count[0])

    def _apply_action(self) -> None:
        """Apply the prepared world-frame wrench to the Inspector rigid body."""

        if self.task.thrusters is not None:
            forces, torques = self.task.physical_wrench(self._read_inspector_state().quaternion_xyzw)
            self._forces_world_n[:] = forces[:, None, :]
            self._torques_world_nm[:] = torques[:, None, :]
        forces, torques = self._forces_world_n, self._torques_world_nm
        if self.external_dynamics is not None:
            import numpy as np
            from scipy.spatial.transform import Rotation

            state = self._read_inspector_state()
            position = state.position_m[0].detach().cpu().numpy()
            quaternion = state.quaternion_xyzw[0].detach().cpu().numpy()
            # The provider uses the target's visual origin; physics continues in the existing local frame.
            offset = np.asarray(self._visual_target_center_offset_m) - np.asarray(self._mission_origin_offset_m)
            force, torque = self.external_dynamics.wrench(position - offset, Rotation.from_quat(quaternion).as_matrix(),
                                                          self._external_step * self.step_dt)
            self.external_wrench = {"force_n": force.tolist(), "torque_nm": torque.tolist(),
                                    "simulation_seconds": self._external_step * self.step_dt}
            forces = forces + torch.as_tensor(force, dtype=forces.dtype, device=self.device).reshape(1, 1, 3)
            torques = torques + torch.as_tensor(torque, dtype=torques.dtype, device=self.device).reshape(1, 1, 3)
        if self.task.mission_cfg.relative_motion_model != "none":
            # E.1: the environmental CW force is added per substep and never stored with thrust, so control
            # effort, recorded actions and the propellant ledger exclude it.
            environment = self.task.relative_motion_force(self._read_inspector_state())
            forces = forces + environment[:, None, :].to(dtype=forces.dtype, device=forces.device)
        self._inspector.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces,
            torques=torques,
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
        metadata = self._loaded_scene.as_metadata()
        metadata["collision_monitor"] = (self._contact_monitor.metadata() if self._contact_monitor is not None
                                         else {"available": False, "reason": "Native contact monitor requires one environment"})
        return metadata

    def set_abort_trigger_step(self, step):
        """Forward the configured abort schedule to the core task."""

        self.task.set_abort_trigger_step(step)

    def set_episode_step_limit(self, steps):
        """Forward an experiment's bounded deadline; core termination still owns native auto-reset."""
        self.task.set_episode_step_limit(steps)

    def retire_flight_rows(self, env_ids, terminal_state):
        """Pin completed physical bodies at their recorded terminal pose until their next explicit reset.

        This is a native lifecycle operation, not a task or collision rule. Callers must retain terminal
        kinematics before invoking it; the physical holding velocity is intentionally zero afterward.
        """
        if not hasattr(self, "_retired_flight_rows"):
            self._retired_flight_rows = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._retired_flight_pose = torch.zeros(self.num_envs, 7, device=self.device)
        if (env_ids.dtype != torch.long or env_ids.ndim != 1
                or env_ids.device != self._retired_flight_rows.device):
            raise ValueError("Retired flight rows must be device-local integer environment indices")
        position_world = (terminal_state.position_m[env_ids] + self.scene.env_origins[env_ids]
                          + self._mission_origin_offset)
        self._retired_flight_pose[env_ids] = torch.cat((position_world, terminal_state.quaternion_xyzw[env_ids]), 1)
        self._retired_flight_rows[env_ids] = True
        self._retired_flight_ids = self._retired_flight_rows.nonzero().flatten()
        self.hold_retired_flight_rows()

    def hold_retired_flight_rows(self):
        """Reapply the terminal pose and zero wrench/velocity at every native physics substep boundary.

        The installed RigidObject interface has no per-row kinematic switch. Repeated native writes prevent
        completed bodies from accumulating drift while independently active environments keep advancing.
        """
        env_ids = getattr(self, "_retired_flight_ids", None)
        if env_ids is None or env_ids.numel() == 0:
            return
        self._inspector.permanent_wrench_composer.reset(env_ids=env_ids)
        self._inspector.write_root_pose_to_sim_index(root_pose=self._retired_flight_pose[env_ids], env_ids=env_ids)
        self._inspector.write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros(env_ids.numel(), 6, device=self.device), env_ids=env_ids)

    def compensate_manual_step(self):
        """Keep native physical time advancing while manual control preserves the automatic budget."""
        self.task.compensate_manual_step()

    def enable_interactive_recovery(self, enabled=True):
        """Enable only the runtime's explicitly interactive Scripted recovery mode."""
        self.task.enable_interactive_recovery(enabled)

    def set_manual_control(self, active):
        """Tell the core whether commands are manually assisted before its native done callback runs."""
        self.task.set_manual_control(active)

    def request_manual_recovery(self):
        """Ask the core to start a bounded recovery from current native kinematics, without moving the body."""
        return self.task.request_manual_recovery(self._read_inspector_state())

    def note_runtime_failure(self, reason):
        """Finalize task safety/recovery state without accepting an invalid physical sample."""
        return self.task.note_runtime_failure(reason)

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

        state = self._read_inspector_state()
        if self._contact_step_id != self.common_step_counter:
            # Validate once at the control-step boundary, not once per sensor read or physics substep.
            components = (state.position_m, state.quaternion_xyzw,
                          state.linear_velocity_mps, state.angular_velocity_radps)
            invalid = (~torch.isfinite(torch.cat(components, dim=-1)).all(dim=-1)
                       | (torch.linalg.vector_norm(state.quaternion_xyzw, dim=-1) < 1e-6))
            if bool(invalid.any()):
                reason = "PhysX returned invalid Inspector state; flight stopped"
                self.task.note_runtime_failure(reason)
                raise RuntimeError(reason)
            detected, available = self._contact_monitor.snapshot() if self._contact_monitor is not None else (None, False)
            self.task.update_collision_observation(detected, available)
            self._contact_step_id = self.common_step_counter
        return self.task.step(state, self.episode_length_buf, step_id=self.common_step_counter)

    def _update_visualization(self, state: TargetRelativeState) -> None:
        """Forward environment 0's world pose and core-computed camera pointing to the display adapter."""

        boresight, _, aligned = self.task.compute_camera_pointing(state)
        position_world_m = self._inspector.data.root_pos_w.torch[0].detach().cpu().tolist()
        if self.inspection_lighting is not None and self.sim.is_rendering:
            quaternion = state.quaternion_xyzw[0].detach().cpu().tolist()
            self.inspection_lighting.sync_pose([*position_world_m, *quaternion])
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
