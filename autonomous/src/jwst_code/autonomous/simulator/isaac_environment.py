"""Run the scene-independent mission contract on Isaac Lab and PhysX.

Import this module only after :class:`isaaclab.app.AppLauncher` has started
Isaac Sim. The environment loads either the local static USD or Group 1's
published scene, binds Group 3's ``Inspector`` as a PhysX rigid body, and
applies the controller's six normalized force/torque commands.

Scene composition belongs to ``isaac_scene_loader`` and runtime USD drawing
belongs to ``isaac_visualization``.  This module owns only the DirectRLEnv
lifecycle: state reads, actions, mission evaluation, reset, and telemetry.
"""

from __future__ import annotations

from dataclasses import replace
import math
import os
from typing import Any

import torch

from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from autonomous.mission.definitions import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    OBS_LINEAR_VELOCITY,
    OBS_POSITION,
    DEFAULT_MISSION_CONFIG,
    FreeFlyerConfig,
    MissionEvaluation,
    MissionPhase,
    MissionProgress,
    TargetRelativeState,
    build_observation,
    make_telemetry,
    rotate_vectors_xyzw,
)
from autonomous.mission.rules import (
    compute_reward,
    cycle_completion_mask,
    evaluate_mission,
    fibonacci_sphere,
    select_next_view,
    termination_codes,
    update_mission_progress,
    visible_patch_mask,
)
from autonomous.simulator.isaac_scene_loader import (
    DEFAULT_GROUP1_SCENE_USD,
    DEFAULT_SIMPLE_SCENE_USD,
    INSPECTOR_PRIM_PATTERN,
    LoadedScene,
    load_scene,
)
from autonomous.simulator.isaac_visualization import IsaacFlightVisualization


# =============================================================================
# ISAAC LAB ENVIRONMENT CONFIGURATION
# =============================================================================
@configclass
class IsaacInspectionEnvCfg(DirectRLEnvCfg):
    """Isaac-specific settings plus the simulator-independent mission config."""

    episode_length_s = (
        DEFAULT_MISSION_CONFIG.episode_length_steps
        * DEFAULT_MISSION_CONFIG.dt_s
    )
    decimation = 5
    action_space = ACTION_SIZE
    observation_space = OBSERVATION_SIZE
    state_space = 0
    debug_vis = False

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
    mission: FreeFlyerConfig = DEFAULT_MISSION_CONFIG
    scene_source: str = os.environ.get("AUTONOMOUS_SCENE_SOURCE", "simple")
    scene_usd_path: str = os.environ.get(
        "AUTONOMOUS_SCENE_USD", str(DEFAULT_SIMPLE_SCENE_USD)
    )
    group1_scene_usd_path: str = os.environ.get(
        "GROUP1_SCENE_USD", str(DEFAULT_GROUP1_SCENE_USD)
    )
    target_usd_path: str = os.environ.get("JWST_TARGET_USD", "")
    inspector: RigidObjectCfg = RigidObjectCfg(
        prim_path=INSPECTOR_PRIM_PATTERN,
        spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(37.5, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )


class IsaacInspectionEnv(DirectRLEnv):
    """Zero-gravity PhysX free-flyer controlled through the shared contract."""

    cfg: IsaacInspectionEnvCfg

    # -------------------------------------------------------------------------
    # ENVIRONMENT INITIALIZATION AND RUNTIME STATE
    # -------------------------------------------------------------------------
    def __init__(
        self,
        cfg: IsaacInspectionEnvCfg,
        render_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        # ``super`` invokes _setup_scene, so these loader outputs must exist
        # before Isaac Lab begins constructing the environment.
        self._pending_episode_seed = int(cfg.seed or 0)
        self._loaded_scene: LoadedScene | None = None
        self._mission_origin_offset_m = (0.0, 0.0, 0.0)
        self._visual_target_center_offset_m = (0.0, 0.0, 0.0)
        super().__init__(cfg, render_mode, **kwargs)
        self.mission_cfg = replace(
            cfg.mission,
            dt_s=float(self.step_dt),
        )
        self._mission_origin_offset = torch.tensor(
            self._mission_origin_offset_m,
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, 3)
        self._visual_target_center_offset = torch.tensor(
            self._visual_target_center_offset_m,
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, 3)

        # Controller command, latency, and PhysX wrench buffers.
        self._body_ids = self._inspector.find_bodies(".*")[0]
        self._commanded_actions = torch.zeros(
            self.num_envs, ACTION_SIZE, device=self.device
        )
        self._applied_actions = torch.zeros_like(self._commanded_actions)
        self._action_buffer = torch.zeros(
            self.mission_cfg.latency_steps + 1,
            self.num_envs,
            ACTION_SIZE,
            device=self.device,
        )
        self._forces = torch.zeros(
            self.num_envs, len(self._body_ids), 3, device=self.device
        )
        self._torques = torch.zeros_like(self._forces)

        # Mission coverage, navigation, phase, and abort state.
        self._surface_normals = torch.tensor(
            fibonacci_sphere(self.mission_cfg.coverage_patches),
            dtype=torch.float32,
            device=self.device,
        )
        self._view_candidates = torch.tensor(
            fibonacci_sphere(self.mission_cfg.view_candidates),
            dtype=torch.float32,
            device=self.device,
        )
        self._covered = torch.zeros(
            self.num_envs,
            self.mission_cfg.coverage_patches,
            dtype=torch.bool,
            device=self.device,
        )
        self._navigation_goal = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )
        self._unique_covered = torch.zeros_like(self._covered)
        self._cycle_id = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self._navigation_goal_index = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._nbv_goal_reached_event = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._hold_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._phase = torch.full(
            (self.num_envs,),
            int(MissionPhase.APPROACH),
            dtype=torch.long,
            device=self.device,
        )
        self._abort_requested = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._abort_trigger_step = torch.full(
            (self.num_envs,),
            self.mission_cfg.abort_trigger_step,
            dtype=torch.long,
            device=self.device,
        )
        self._episode_seed = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._episode_id = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        # One evaluated telemetry result per Isaac control step.
        self._last_refresh_step = -1
        self._last_telemetry: dict[str, Any] = {}
        self._terminal_telemetry: dict[str, Any] | None = None
        import omni.usd

        self._visualization = IsaacFlightVisualization(
            omni.usd.get_context().get_stage()
        )

    # -------------------------------------------------------------------------
    # CAMERA MEASUREMENT FOR TELEMETRY AND VISUALIZATION
    # -------------------------------------------------------------------------
    def _camera_geometry(
        self, quaternion_xyzw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return actual boresight, target error, and alignment state."""

        quaternion = quaternion_xyzw / torch.linalg.norm(
            quaternion_xyzw, dim=1, keepdim=True
        ).clamp_min(1e-12)
        local_boresight = torch.zeros_like(quaternion[:, :3])
        local_boresight[:, 0] = -1.0
        actual_boresight = rotate_vectors_xyzw(quaternion, local_boresight)
        desired_boresight = self.get_camera_pointing_direction()
        cosine_error = torch.sum(
            actual_boresight * desired_boresight, dim=1
        ).clamp(-1.0, 1.0)
        pointing_error_deg = torch.rad2deg(torch.acos(cosine_error))
        camera_aligned = (
            pointing_error_deg
            <= self.mission_cfg.camera_alignment_tolerance_deg
        )
        return actual_boresight, pointing_error_deg, camera_aligned

    def _update_visualization(self, quaternion_xyzw: torch.Tensor) -> None:
        """Send evaluated flight geometry to the Isaac-only display layer."""

        actual_boresight, _, camera_aligned = self._camera_geometry(
            quaternion_xyzw
        )
        start = self._inspector.data.root_pos_w.torch[0]
        target = self.scene.env_origins[0] + self._visual_target_center_offset[0]
        self._visualization.update(
            position_world_m=start.detach().cpu().tolist(),
            camera_boresight_world=actual_boresight[0].detach().cpu().tolist(),
            visual_target_world_m=target.detach().cpu().tolist(),
            camera_aligned=bool(camera_aligned[0].item()),
        )

    # -------------------------------------------------------------------------
    # SCENE COMPOSITION AND TARGET-RELATIVE STATE
    # -------------------------------------------------------------------------
    def _setup_scene(self) -> None:
        """Load the selected USD and register its Inspector rigid body."""

        import omni.usd

        self._loaded_scene = load_scene(
            omni.usd.get_context().get_stage(),
            scene_source=self.cfg.scene_source,
            simple_scene_usd_path=self.cfg.scene_usd_path,
            group1_scene_usd_path=self.cfg.group1_scene_usd_path,
            target_usd_path=self.cfg.target_usd_path,
            mission=self.cfg.mission,
        )
        self.cfg.mission = self._loaded_scene.mission
        self._mission_origin_offset_m = self._loaded_scene.mission_origin_m
        self._visual_target_center_offset_m = (
            self._loaded_scene.visual_target_center_m
        )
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

    def _relative_state(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Inspector pose and velocity relative to the mission origin."""

        mission_origins = self.scene.env_origins + self._mission_origin_offset
        position = self._inspector.data.root_pos_w.torch - mission_origins
        # Isaac Lab 3.0 exposes root_quat_w in XYZW order.  Keep that public
        # convention unchanged throughout the mission and controller layers.
        quaternion_xyzw = self._inspector.data.root_quat_w.torch
        return (
            position,
            quaternion_xyzw,
            self._inspector.data.root_lin_vel_w.torch,
            self._inspector.data.root_ang_vel_w.torch,
        )

    # -------------------------------------------------------------------------
    # NEXT-BEST-VIEW GOAL SELECTION
    # -------------------------------------------------------------------------
    def _plan_navigation_goals(
        self, env_ids: torch.Tensor, radial: torch.Tensor
    ) -> None:
        """Lock one 3D NBV target for each selected environment."""

        indices, goals = select_next_view(
            current_direction=radial,
            covered=self._covered[env_ids],
            candidate_directions=self._view_candidates,
            surface_normals=self._surface_normals,
            half_angle_deg=self.mission_cfg.coverage_half_angle_deg,
            travel_weight=self.mission_cfg.nbv_travel_weight,
        )
        self._navigation_goal_index[env_ids] = indices
        self._navigation_goal[env_ids] = goals

    def _update_navigation_goals(self, radial: torch.Tensor) -> None:
        """Replan only after reaching a goal or exhausting its new coverage."""

        goal_visibility = visible_patch_mask(
            self._navigation_goal,
            self._surface_normals,
            self.mission_cfg.coverage_half_angle_deg,
        )
        goal_has_uncovered = torch.any(
            goal_visibility & ~self._covered, dim=1
        )
        alignment = torch.sum(radial * self._navigation_goal, dim=1).clamp(
            -1.0, 1.0
        )
        goal_angle_deg = torch.rad2deg(torch.acos(alignment))
        inspection = self._phase == int(MissionPhase.INSPECT)
        self._nbv_goal_reached_event = inspection & (
            goal_angle_deg <= self.mission_cfg.nbv_goal_tolerance_deg
        )
        needs_goal = inspection & (
            self._nbv_goal_reached_event
            | ~goal_has_uncovered
        )
        env_ids = torch.nonzero(needs_goal, as_tuple=False).flatten()
        if env_ids.numel() > 0:
            self._plan_navigation_goals(env_ids, radial[env_ids])

    # -------------------------------------------------------------------------
    # NORMALIZED CONTROLLER ACTIONS AND PHYSX WRENCHES
    # -------------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Clamp, delay, and scale controller actions into force and torque."""

        self._commanded_actions = actions.clone().clamp(-1.0, 1.0)
        self._action_buffer[:-1] = self._action_buffer[1:].clone()
        self._action_buffer[-1] = self._commanded_actions
        self._applied_actions = self._action_buffer[0].clone()
        self._forces[:] = (
            self._applied_actions[:, None, :3]
            * self.mission_cfg.max_thrust_n
        )
        self._torques[:] = (
            self._applied_actions[:, None, 3:]
            * self.mission_cfg.max_torque_nm
        )

    def _apply_action(self) -> None:
        """Apply the prepared world-frame wrench to the Inspector rigid body."""

        self._inspector.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._forces,
            torques=self._torques,
            body_ids=self._body_ids,
            is_global=True,
        )

    # -------------------------------------------------------------------------
    # OBSERVATION, MISSION EVALUATION, REWARD, AND TERMINATION
    # -------------------------------------------------------------------------
    def _get_observations(self) -> dict[str, torch.Tensor]:
        """Build the shared policy observation from the live PhysX state."""

        cfg = self.mission_cfg
        position, quaternion, linear_velocity, angular_velocity = (
            self._relative_state()
        )
        self._update_visualization(quaternion)
        observation = build_observation(
            position_m=position,
            quaternion_xyzw=quaternion,
            linear_velocity_mps=linear_velocity,
            angular_velocity_radps=angular_velocity,
            coverage_fraction=self._covered.float().mean(dim=1),
            abort_requested=self._abort_requested,
            cfg=cfg,
        )
        if cfg.sensor_noise_std > 0:
            for field_slice in (OBS_POSITION, OBS_LINEAR_VELOCITY):
                observation[:, field_slice] += torch.randn_like(
                    observation[:, field_slice]
                ) * cfg.sensor_noise_std
        return {"policy": observation}

    def _evaluate_mission_step(
        self,
        position: torch.Tensor,
        linear_velocity: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        MissionProgress,
        MissionEvaluation,
    ]:
        """Advance phase/coverage and apply the shared mission safety rules."""

        cfg = self.mission_cfg
        range_m = torch.linalg.norm(position, dim=1)
        speed_mps = torch.linalg.norm(linear_velocity, dim=1)
        radial = position / range_m.clamp_min(1e-9).unsqueeze(1)

        progress = update_mission_progress(
            phase=self._phase,
            abort_requested=self._abort_requested,
            abort_trigger_step=self._abort_trigger_step,
            step_count=self.episode_length_buf,
            hold_steps=self._hold_steps,
            covered=self._covered,
            radial_direction=radial,
            surface_normals=self._surface_normals,
            range_m=range_m,
            speed_mps=speed_mps,
            cfg=cfg,
        )
        self._phase = progress.phase
        self._abort_requested = progress.abort_requested
        self._hold_steps = progress.hold_steps
        self._covered = progress.covered
        self._update_navigation_goals(radial)

        axis = torch.tensor(
            cfg.approach_axis_xyz, dtype=torch.float32, device=self.device
        )
        axis /= torch.linalg.norm(axis)
        corridor_angle = torch.rad2deg(
            torch.acos((radial @ axis).clamp(-1.0, 1.0))
        )
        evaluation = evaluate_mission(
            phase=self._phase,
            abort_requested=self._abort_requested,
            range_m=range_m,
            speed_mps=speed_mps,
            corridor_angle_deg=corridor_angle,
            radial_velocity_mps=torch.sum(linear_velocity * radial, dim=1),
            coverage_fraction=progress.coverage_fraction,
            hold_steps=self._hold_steps,
            cfg=cfg,
        )
        self._phase = evaluation.phase

        return range_m, speed_mps, corridor_angle, progress, evaluation

    def _build_step_telemetry(
        self,
        *,
        position: torch.Tensor,
        quaternion: torch.Tensor,
        linear_velocity: torch.Tensor,
        angular_velocity: torch.Tensor,
        range_m: torch.Tensor,
        speed_mps: torch.Tensor,
        corridor_angle: torch.Tensor,
        progress: MissionProgress,
        evaluation: MissionEvaluation,
        time_out: torch.Tensor,
    ) -> dict[str, Any]:
        """Package one evaluated step for recording and episode metrics."""

        cfg = self.mission_cfg
        translation_effort = torch.abs(
            self._applied_actions[:, :3] * cfg.max_thrust_n
        ).sum(dim=1) * self.step_dt
        attitude_effort = torch.abs(
            self._applied_actions[:, 3:] * cfg.max_torque_nm
        ).sum(dim=1) * self.step_dt
        angular_speed = torch.linalg.norm(angular_velocity, dim=1)
        angular_velocity_violation = (
            angular_speed > cfg.angular_velocity_limit_radps
        )
        _, camera_pointing_error, camera_aligned = self._camera_geometry(
            quaternion
        )
        reward = compute_reward(
            gained_patches=progress.gained_patches,
            standoff_error_m=torch.abs(range_m - cfg.standoff_m),
            translation_effort_ns=translation_effort,
            evaluation=evaluation,
            weights=cfg.reward_weights,
            attitude_effort_nms=attitude_effort,
        )
        return make_telemetry(
            episode_id=self._episode_id.clone(),
            seed=self._episode_seed.clone(),
            step=self.episode_length_buf.clone(),
            dt_s=torch.full_like(
                self.episode_length_buf, self.step_dt, dtype=torch.float32
            ),
            phase_id=self._phase.clone(),
            position_m=position.clone(),
            quaternion_xyzw=quaternion.clone(),
            linear_velocity_mps=linear_velocity.clone(),
            angular_velocity_radps=angular_velocity.clone(),
            commanded_action=self._commanded_actions.clone(),
            applied_action=self._applied_actions.clone(),
            range_m=range_m.clone(),
            standoff_error_m=torch.abs(range_m - cfg.standoff_m),
            speed_mps=speed_mps.clone(),
            angular_speed_radps=angular_speed,
            navigation_goal_index=self._navigation_goal_index.clone(),
            nbv_goal_reached_event=self._nbv_goal_reached_event.clone(),
            camera_pointing_error_deg=camera_pointing_error,
            camera_aligned=camera_aligned,
            corridor_angle_deg=corridor_angle.clone(),
            corridor_violation=evaluation.corridor_violation.clone(),
            keepout_violation=evaluation.keepout_violation.clone(),
            velocity_violation=evaluation.velocity_violation.clone(),
            angular_velocity_violation=angular_velocity_violation,
            abort_requested=self._abort_requested.clone(),
            abort_trigger_event=progress.trigger_event.clone(),
            abort_success=evaluation.abort_success.clone(),
            coverage_fraction=progress.coverage_fraction.clone(),
            new_coverage=progress.gained_patches.float()
            / float(cfg.coverage_patches),
            translation_effort_ns=translation_effort,
            attitude_effort_nms=attitude_effort,
            reward=reward,
            task_success=evaluation.task_success.clone(),
            outside_range=evaluation.outside_range.clone(),
            time_out=time_out.clone(),
            termination_code=termination_codes(
                self.episode_length_buf, evaluation, time_out
            ),
        )

    def _refresh_step_state(self) -> None:
        """Evaluate each simulator step once and cache all derived outputs."""

        current_step = int(self.common_step_counter)
        if current_step == self._last_refresh_step:
            return
        self._last_refresh_step = current_step
        position, quaternion, linear_velocity, angular_velocity = (
            self._relative_state()
        )
        range_m, speed_mps, corridor_angle, progress, evaluation = (
            self._evaluate_mission_step(position, linear_velocity)
        )
        time_out = self.episode_length_buf >= self.mission_cfg.episode_length_steps
        self._cached_terminated = evaluation.terminated
        self._cached_time_out = time_out
        self._last_telemetry = self._build_step_telemetry(
            position=position,
            quaternion=quaternion,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            range_m=range_m,
            speed_mps=speed_mps,
            corridor_angle=corridor_angle,
            progress=progress,
            evaluation=evaluation,
            time_out=time_out,
        )
        self._unique_covered |= progress.covered
        completed = cycle_completion_mask(progress, evaluation, self.mission_cfg)
        self._last_telemetry.update(
            cycle_id=self._cycle_id.clone(),
            completed_cycles=(self._cycle_id - 1 + completed.long()),
            cycle_completed=completed.clone(),
            unique_coverage_fraction=self._unique_covered.float().mean(dim=1),
        )
        # Record the completed cycle (including its final reward) before clearing
        # survey memory. No PhysX pose, velocity, latency or episode clock changes.
        if torch.any(completed):
            ids = torch.nonzero(completed, as_tuple=False).flatten()
            self._covered[ids] = False
            self._cycle_id[ids] += 1
            radial = position[ids] / torch.linalg.norm(position[ids], dim=1, keepdim=True).clamp_min(1e-9)
            self._plan_navigation_goals(ids, radial)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return termination and timeout flags required by DirectRLEnv."""

        self._refresh_step_state()
        done = self._cached_terminated | self._cached_time_out
        if torch.any(done):
            self._terminal_telemetry = {
                key: value.clone() if hasattr(value, "clone") else value
                for key, value in self._last_telemetry.items()
            }
        return self._cached_terminated, self._cached_time_out

    def _get_rewards(self) -> torch.Tensor:
        """Return the reward cached by the shared mission evaluation."""

        self._refresh_step_state()
        return self._last_telemetry["reward"]

    # -------------------------------------------------------------------------
    # EPISODE RESET AND INITIAL CONDITION SAMPLING
    # -------------------------------------------------------------------------
    def _sample_reset_directions(self, count: int) -> torch.Tensor:
        """Sample 3D start directions inside the configured approach cone."""

        cfg = self.mission_cfg
        axis = torch.tensor(
            cfg.approach_axis_xyz, dtype=torch.float32, device=self.device
        )
        axis /= torch.linalg.norm(axis)
        helper = torch.tensor((0.0, 0.0, 1.0), device=self.device)
        if bool(torch.abs(torch.dot(axis, helper)) > 0.9):
            helper = torch.tensor((0.0, 1.0, 0.0), device=self.device)
        basis_u = torch.linalg.cross(axis, helper)
        basis_u /= torch.linalg.norm(basis_u)
        basis_v = torch.linalg.cross(axis, basis_u)

        half_angle = math.radians(cfg.corridor_half_angle_deg * 0.6)
        cos_theta = 1.0 - torch.rand(count, device=self.device) * (
            1.0 - math.cos(half_angle)
        )
        sin_theta = torch.sqrt((1.0 - cos_theta**2).clamp_min(0.0))
        azimuth = 2.0 * math.pi * torch.rand(count, device=self.device)
        return (
            cos_theta[:, None] * axis
            + sin_theta[:, None] * torch.cos(azimuth)[:, None] * basis_u
            + sin_theta[:, None] * torch.sin(azimuth)[:, None] * basis_v
        )

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        """Clear episode state and write randomized initial state to PhysX."""

        if env_ids is None:
            env_ids = torch.arange(
                self.num_envs, dtype=torch.long, device=self.device
            )
        self._inspector.reset(env_ids)
        super()._reset_idx(env_ids)
        self._action_buffer[:, env_ids, :] = 0.0
        self._commanded_actions[env_ids] = 0.0
        self._applied_actions[env_ids] = 0.0
        self._covered[env_ids] = False
        self._unique_covered[env_ids] = False
        self._cycle_id[env_ids] = 1
        self._nbv_goal_reached_event[env_ids] = False
        self._hold_steps[env_ids] = 0
        self._phase[env_ids] = int(MissionPhase.APPROACH)
        self._abort_requested[env_ids] = False
        self._abort_trigger_step[env_ids] = self.mission_cfg.abort_trigger_step
        self._episode_id[env_ids] += 1
        self._episode_seed[env_ids] = self._pending_episode_seed
        self._last_refresh_step = -1
        self._terminal_telemetry = None

        count = len(env_ids)
        direction = self._sample_reset_directions(count)
        self._plan_navigation_goals(env_ids, direction)
        range_m = torch.empty(count, device=self.device).uniform_(
            self.mission_cfg.approach_start_min_m,
            self.mission_cfg.approach_start_max_m,
        )
        root_pose = self._inspector.data.default_root_pose.torch[env_ids].clone()
        mission_origins = (
            self.scene.env_origins[env_ids] + self._mission_origin_offset
        )
        root_pose[:, :3] = (
            mission_origins + direction * range_m.unsqueeze(1)
        )
        # Isaac Lab 3.0 root-pose tensors use XYZW quaternion order.
        root_pose[:, 3:7] = torch.tensor(
            (0.0, 0.0, 0.0, 1.0), device=self.device
        )
        root_velocity = self._inspector.data.default_root_vel.torch[
            env_ids
        ].clone()
        initial_speed = torch.empty(count, device=self.device).uniform_(0.0, 0.02)
        root_velocity[:, :3] = -direction * initial_speed.unsqueeze(1)
        root_velocity[:, 3:] = 0.0
        self._inspector.write_root_pose_to_sim_index(
            root_pose=root_pose, env_ids=env_ids
        )
        self._inspector.write_root_velocity_to_sim_index(
            root_velocity=root_velocity, env_ids=env_ids
        )
        env_id_list = env_ids.detach().cpu().tolist()
        if 0 in env_id_list:
            first_env_index = env_id_list.index(0)
            self._visualization.reset(
                root_pose[first_env_index, :3].detach().cpu().tolist()
            )

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict]:
        """Reset the environment while retaining the requested episode seed."""

        if seed is not None:
            self._pending_episode_seed = int(seed)
        return super().reset(seed=seed, options=options)

    # -------------------------------------------------------------------------
    # RUNNER, RECORDER, AND CROSS-GROUP PUBLIC INTERFACES
    # -------------------------------------------------------------------------
    def set_abort_trigger_step(self, step: int) -> None:
        """Inject a deterministic abort request at the selected step."""

        self._abort_trigger_step.fill_(int(step))

    def get_scene_metadata(self) -> dict[str, Any]:
        """Return the selected scene contract for benchmark provenance."""

        if self._loaded_scene is None:
            raise RuntimeError("scene has not been loaded")
        return self._loaded_scene.as_metadata()

    def get_true_state(self) -> TargetRelativeState:
        """Return GT kinematics in the same target-relative contract as Group 2."""

        position, quaternion, linear_velocity, angular_velocity = (
            self._relative_state()
        )
        return TargetRelativeState(
            position_m=position.detach().cpu().numpy().copy(),
            quaternion_xyzw=quaternion.detach().cpu().numpy().copy(),
            linear_velocity_mps=linear_velocity.detach().cpu().numpy().copy(),
            angular_velocity_radps=angular_velocity.detach().cpu().numpy().copy(),
        )

    def get_navigation_goal(self) -> torch.Tensor:
        """Return the locked 3D mission goal without changing the 18-D state."""

        return self._navigation_goal.detach().clone()

    def get_capture_snapshot(self) -> dict[str, Any]:
        """Read uncached PhysX buffers so capture cannot hide an extra step.

        Isaac Lab 3.0's root_view returns Warp arrays. Public data properties
        cache by control-step timestamp and are insufficient for this check.
        """
        return {
            "pose": self._inspector.root_view.get_transforms().numpy().copy(),
            "velocity": self._inspector.root_view.get_velocities().numpy().copy(),
            "physics_step": int(self.sim.get_physics_step_count()),
            "control_step": int(self.common_step_counter),
        }

    def get_controller_inputs(self, observation, *, decision_inputs=None) -> dict:
        """Select controller inputs without changing true state or telemetry.

        DecisionStateTracker supplies optional estimated-state guidance. The
        original PhysX getters continue to own metrics and visualization.
        """
        if decision_inputs is None:
            return {
                "observation": observation["policy"],
                "navigation_goal": self.get_navigation_goal(),
                "pointing_direction": self.get_camera_pointing_direction(),
                "inspection_enabled": self.get_inspection_enabled(),
            }
        return {
            key: torch.as_tensor(value, device=self.device,
                                 dtype=torch.bool if key == "inspection_enabled" else torch.float32).clone()
            for key, value in decision_inputs.items()
        }

    def get_inspection_enabled(self) -> torch.Tensor:
        """Return the authoritative mission-phase flag for scripted guidance."""

        return (self._phase == MissionPhase.INSPECT).detach().clone()

    # -------------------------------------------------------------------------
    # CAMERA POINTING GUIDANCE
    # -------------------------------------------------------------------------
    def get_camera_pointing_direction(self) -> torch.Tensor:
        """Return world-frame directions from Inspector to visual target.

        The visual center may differ from the mission/safety origin in a Group
        1 scene.  This scene-derived guidance stays outside the stable 18-D
        observation and is consumed only by controllers that need pointing.
        """

        if self._loaded_scene is None:
            raise RuntimeError("scene has not been loaded")
        target_centers = (
            self.scene.env_origins + self._visual_target_center_offset
        )
        direction = target_centers - self._inspector.data.root_pos_w.torch
        direction_norm = torch.linalg.norm(
            direction, dim=1, keepdim=True
        ).clamp_min(1e-8)
        return (direction / direction_norm).detach().clone()

    def get_last_telemetry(self) -> dict[str, Any]:
        """Return terminal telemetry once, otherwise the latest control step."""

        source = (
            self._terminal_telemetry
            if self._terminal_telemetry is not None
            else self._last_telemetry
        )
        result = {
            key: value.clone() if hasattr(value, "clone") else value
            for key, value in source.items()
        }
        self._terminal_telemetry = None
        return result
