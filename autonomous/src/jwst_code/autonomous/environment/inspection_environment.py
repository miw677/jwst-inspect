"""Group 3 inspection state, actuator processing and reset/step evaluation.

PhysX owns the real body. InspectionEnvironment consumes complete kinematic snapshots, maintains task history
once per control step, and returns task results. It does not advance physics or create images.
The shared autonomous.environment.flight_loop drives the engine and policy. Its environment.step(action) advances
physics, while this core step(state, step_count, step_id=...) evaluates the resulting state.
"""
from __future__ import annotations

from typing import Any
import math

import torch

from autonomous.environment.definitions import (
    ACTION_SIZE, HOVER_SUPERSEDING_COMMANDS, MANEUVER_EVENT_PREFIXES, MANEUVER_NAMES, MAX_EPISODE_STEPS,
    OBS_ABORT_REQUESTED, OBS_LINEAR_VELOCITY, OBS_POSITION, OBS_QUATERNION, PHASE_NAMES, SAFETY_FILTER_STEP_FIELDS,
    FreeFlyerConfig, Maneuver, MissionEvaluation, MissionPhase, MissionProgress, TargetRelativeState, TerminationCode,
    build_telemetry,
)
from autonomous.environment.flight_math import (
    applied_action_effort, compute_camera_pointing, direction_to_target, fibonacci_sphere,
    orbit_plane_normal, relative_motion_geometry, rotate_vectors_xyzw, rotation_matrix_to_quaternion_xyzw,
    sample_directions_in_cone,
)
from autonomous.environment.nbv_planner import NBVPlanner
from autonomous.environment.segment_nbv_planner import (
    GOAL_REACHED_DISTANCE_M, SEGMENT_REGIONS, SegmentTask, normalize_inspection_command,
)
from autonomous.environment.regional_inspection import RegionalInspection, normalize_history_command
from autonomous.environment.surface_survey import REGION_COLUMNS, SurfaceSurvey, TensorSurfaceSurvey
from autonomous.environment.viewpoint_goals import ViewpointGoals, idle_viewpoint_telemetry
from autonomous.environment.parameter_settings import parameter_rows
from autonomous.environment.task_rules import (
    FLIGHT_COMMAND_PHASES, HOVER_POSITION_TOLERANCE_M,
    allowed_flight_commands, compute_maneuver_reward, compute_reward,
    compute_termination_codes, cycle_completion_mask, episode_success, evaluate_safety_and_outcome,
    orbit_cruise_complete, update_mission_progress,
)
from autonomous.evaluation.propellant_ledger import STANDARD_GRAVITY_MPS2
from autonomous.evaluation.recorder import build_telemetry_row


class InspectionEnvironment:
    """Maintain batched task state independently of the engine, policy implementation and image capture.

    State arrays use Torch on the configured device. Positions are relative to the task origin in world axes;
    attitudes use XYZW quaternions, velocities use m/s and rad/s. Each environment owns its episode history.
    """

    # ====================================================================================================
    # CONFIGURATION AND TASK STATE
    # ====================================================================================================
    def __init__(
        self, cfg: FreeFlyerConfig, num_envs: int = 1, device: str | torch.device = "cpu",
        *, visual_target_relative_m: tuple[float, float, float] = (0, 0, 0),
        survey_geometry=None, runtime_config=None, tensor_survey=False, regional_geometry_factory=None,
        regional_commands=True, viewpoint_camera=None,
    ) -> None:
        """Allocate task arrays; reset() selects the initial state and navigation goal.

        ``regional_commands=False`` keeps optional eight-region history passive: no component task or toggle.
        ``viewpoint_camera`` ({"camera_rotation": (3, 3) optical-to-body, "camera_offset_m": (3,)}) enables the
        batched exported viewpoint goals of learning flights; live single flights use inspection_task instead.
        """
        self.mission_cfg = cfg
        self._tensor_survey = tensor_survey
        self.step_dt = cfg.dt_s
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.visual_target = torch.as_tensor(
            visual_target_relative_m, dtype=torch.float32, device=self.device
        ).reshape(1, 3)

        # Episode identity and per-environment clocks.
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._episode_step_limit = torch.full_like(self.step_count, cfg.episode_length_steps)
        self._episode_seed = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Current-cycle coverage and cumulative coverage over the whole episode.
        self._surface_normals = torch.tensor(
            fibonacci_sphere(self.mission_cfg.coverage_patches), dtype=torch.float32, device=self.device
        )
        self._covered = torch.zeros(
            self.num_envs, self.mission_cfg.coverage_patches, dtype=torch.bool, device=self.device
        )
        self._unique_covered = torch.zeros_like(self._covered)
        self._cycle_id = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

        # Phase, stable-hold duration, abort state and locked NBV goals.
        self._hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._phase = torch.full(
            (self.num_envs,), int(MissionPhase.APPROACH), dtype=torch.long, device=self.device
        )
        self._inspection_started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._abort_requested = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._abort_trigger_step = torch.full(
            (self.num_envs,), self.mission_cfg.abort_trigger_step, dtype=torch.long, device=self.device
        )
        self.planner = NBVPlanner(cfg, self._surface_normals, num_envs, self.device)
        if cfg.survey_mode != "directional" or cfg.inspection_target != "whole":
            raise ValueError("The two-region planner is retired; migrate legacy selectors through run_config "
                             "or supply an explicit Segment Total NBV task")
        # A direct eight-family fixture is also a deferred provider; the native adapter supplies the legacy
        # two-family survey separately. Default Total never constructs or measures the optional survey.
        if survey_geometry is not None and tuple(survey_geometry.region_names) == SEGMENT_REGIONS:
            geometry = survey_geometry
            regional_geometry_factory = lambda: geometry
            survey_geometry = None
        self.surface_survey = None
        if survey_geometry is not None:
            self.surface_survey = (TensorSurfaceSurvey(survey_geometry, cfg, num_envs, self.device) if tensor_survey
                                   else SurfaceSurvey(survey_geometry, cfg, num_envs))
        if cfg.inspection_mode == "segment_total_nbv" and tensor_survey:
            raise ValueError("Segment NBV is not yet qualified for batched BC search")
        self.regional = RegionalInspection(cfg, num_envs, None if tensor_survey else regional_geometry_factory,
                                           commands=regional_commands)

        # Each accepted retreat gets an identity. The latest completion stays true until another retreat starts;
        # completed_count preserves all prior retreats. Event flags describe only one evaluated control step.
        self._abort_id = torch.zeros_like(self.step_count)
        self._abort_completed_count = torch.zeros_like(self.step_count)
        self._abort_succeeded = torch.zeros_like(self._abort_requested)
        self._abort_event = torch.zeros_like(self._abort_requested)
        self._return_event = torch.zeros_like(self._abort_requested)
        self._pending_maneuver = torch.full_like(self.step_count, int(Maneuver.NONE))
        self._maneuver_completed_events = torch.zeros(
            num_envs, len(MANEUVER_NAMES), dtype=torch.bool, device=self.device,
        )
        self._maneuver_failed_events = torch.zeros_like(self._maneuver_completed_events)
        self._had_violation = torch.zeros_like(self._abort_requested)
        self._departure_tangent = torch.zeros(num_envs, 3, device=self.device)
        self._orbit_normal = torch.zeros_like(self._departure_tangent)
        # Fixed target-relative position in metres, captured only when a hover request is accepted.
        self._hover_position_m = torch.zeros_like(self._departure_tangent)
        # Close-up inspection (C.4): active flag, settled hold counter, scheduled trigger and one-step events.
        cfg.validate_close_up_radius()   # against the zones this environment actually flies
        self._close_up_active = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._close_up_hold_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._close_up_trigger_step = torch.full(
            (num_envs,), cfg.close_up_trigger_step, dtype=torch.long, device=self.device,
        )
        self._close_up_started_event = torch.zeros_like(self._close_up_active)
        self._close_up_completed_event = torch.zeros_like(self._close_up_active)
        self._close_up_aborted_event = torch.zeros_like(self._close_up_active)
        self._close_up_refused_event = torch.zeros_like(self._close_up_active)
        self._close_up_fuel_refused_event = torch.zeros_like(self._close_up_active)
        self._close_up_fuel_needed_kg = torch.zeros(num_envs, dtype=torch.float64, device=self.device)
        # A Continue/Abort that replaced a pending Hover on this step (user interrupt), and which command did.
        self._hover_superseded_event = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._hover_superseded_command = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        # Exported viewpoint goals (batched learning flights only) and the pole-cap rows of the latest inputs.
        if viewpoint_camera is not None and self.regional.available:
            raise ValueError("Live single-vehicle flights use inspection_task; viewpoint goals are for batched flights")
        self.viewpoint_goals = (None if viewpoint_camera is None
                                else ViewpointGoals(viewpoint_camera, num_envs, self.device))
        self._attitude_polar_cap = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        # Normalized commands and their delayed, actually applied values: (N, 6).
        self._commanded_actions = torch.zeros(self.num_envs, ACTION_SIZE, device=self.device)
        self._applied_actions = torch.zeros_like(self._commanded_actions)
        self._action_buffer = torch.zeros(
            self.mission_cfg.latency_steps + 1, self.num_envs, ACTION_SIZE, device=self.device
        )

        # Comms path (D.3). Observation history has observation_delay_steps + 1 entries, allocated on first use;
        # a reset environment refills its history with its first observation instead of reading zeros.
        # Ground commands wait in a queue keyed by the control step on which they are delivered.
        self._observation_buffer: torch.Tensor | None = None
        self._observation_buffer_step: int | None = None
        self._observation_refill = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self._command_queue: list[dict[str, Any]] = []
        self.delivered_commands: list[dict[str, Any]] = []

        # Episode propellant and delta-v ledger (D.4), cumulative and float64. A control step contributes once,
        # after prepare_action has produced its applied wrench and before step() records it.
        self._thruster_impulse_ns = torch.zeros(num_envs, dtype=torch.float64, device=self.device)
        self._propellant_used_kg = torch.zeros_like(self._thruster_impulse_ns)
        self._delta_v_used_mps = torch.zeros_like(self._thruster_impulse_ns)
        self._ledger_pending = False
        # Propellant reserve: latched once triggered in an episode; the event marks the triggering step and the
        # stop marks arrival at the holding orbit, which ends the run.
        self._propellant_reserve = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._propellant_reserve_event = torch.zeros_like(self._propellant_reserve)
        self._propellant_reserve_stop = torch.zeros_like(self._propellant_reserve)

        self.thrusters = None
        self._applied_body_wrench = None
        self._wrench_sum = torch.zeros_like(self._commanded_actions)
        self._wrench_samples = 0
        if cfg.thruster_model is not None:
            from autonomous.environment.thruster_actuation import ThrusterActuation
            self.thrusters = ThrusterActuation(cfg.thruster_model, num_envs, self.step_dt, self.device)

        # The engine may request rewards and termination separately for the same control step.
        self._last_evaluated_step_id = -1
        self._last_telemetry: dict[str, Any] = {}
        self._terminal_telemetry: dict[str, Any] | None = None
        self._terminal_inspection_history: list[dict[str, Any]] | None = None
        # Runtime-only opt-in. Saved missions and automated evaluation never enable interactive recovery.
        self._interactive_recovery = False
        self._manual_control = False
        self._manual_steps = torch.zeros_like(self.step_count)
        self._recovery_timeout_s = 1800.
        self._recovery_state, self._recovery_event, self._recovery_failure = "idle", "", ""
        self._recovery_id = self._recovery_deadline = self._recovery_hold_steps = 0
        self._recovery_event_pending = False
        self._collision_detected = None
        self._collision_monitor_available = False
        self._invalid_state = torch.zeros_like(self._had_violation)
        self._batch_collision = None
        if runtime_config is not None:
            self.mission_cfg = runtime_config
            self.planner.cfg = runtime_config

        # Runtime assurance: with the filter on, every command passes the control-barrier-function filter before
        # it enters the actuator queue. Off by default; nothing is constructed then. An engine adapter may supply
        # control_state_reader() for the state at the control step; prepare_action(state=...) takes precedence.
        self.control_state_reader = None
        self.safety_filter = None
        if self.mission_cfg.safety_filter != "off":
            from types import SimpleNamespace
            from autonomous.environment.safety_filter import RuntimeAssuranceFilter
            external = None
            if self.mission_cfg.relative_motion_model != "none":
                def external(position, velocity):
                    return self.relative_motion_acceleration(
                        SimpleNamespace(position_m=position, linear_velocity_mps=velocity))
            self.safety_filter = RuntimeAssuranceFilter(self.mission_cfg, external_acceleration=external)

    # ====================================================================================================
    # EPISODE RESET
    # ====================================================================================================
    def reset(
        self, env_ids: torch.Tensor | None = None, *, seed: int = 0, preserve_terminal: bool = False,
        sampling_device=None,
    ) -> TargetRelativeState:
        """Reset selected task histories and return initial kinematics for the caller to write into physics.

        env_ids selects K environments from the batch; None selects all. Returned state arrays contain K rows.
        seed records episode provenance here; the engine/caller seeds Torch before sampling.
        preserve_terminal keeps the completed-step cache available across the engine's automatic reset.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        # Clear only the selected environments' actuator and task histories.
        self._action_buffer[:, env_ids, :] = 0
        self._observation_refill[env_ids] = True
        self._thruster_impulse_ns[env_ids] = 0
        self._propellant_used_kg[env_ids] = 0
        self._delta_v_used_mps[env_ids] = 0
        self._propellant_reserve[env_ids] = False
        self._propellant_reserve_event[env_ids] = False
        self._propellant_reserve_stop[env_ids] = False
        if len(env_ids) == self.num_envs:
            self._command_queue.clear()
        self._episode_step_limit[env_ids] = parameter_rows(self.mission_cfg.episode_length_steps, env_ids)
        self._commanded_actions[env_ids] = 0
        self._applied_actions[env_ids] = 0
        self._wrench_sum[env_ids] = 0
        if self.thrusters is not None:
            self.thrusters.reset(env_ids)
            if self._applied_body_wrench is not None:
                self._applied_body_wrench[env_ids] = 0
        self._covered[env_ids] = False
        self._unique_covered[env_ids] = False
        self._cycle_id[env_ids] = 1
        self.planner.reset(env_ids)
        if self.surface_survey is not None:
            self.surface_survey.reset(env_ids if self._tensor_survey else env_ids.detach().cpu().numpy())
        self.regional.reset(env_ids.detach().cpu().numpy())
        self._hold_steps[env_ids] = 0
        self._phase[env_ids] = int(MissionPhase.APPROACH)
        self._inspection_started[env_ids] = False
        self._abort_requested[env_ids] = False
        self._abort_trigger_step[env_ids] = self.mission_cfg.abort_trigger_step
        self._close_up_trigger_step[env_ids] = self.mission_cfg.close_up_trigger_step
        self._close_up_active[env_ids] = False
        self._close_up_hold_steps[env_ids] = 0
        self._close_up_fuel_needed_kg[env_ids] = 0
        if self.viewpoint_goals is not None:
            self.viewpoint_goals.reset(env_ids)
        self._episode_id[env_ids] += 1
        self._episode_seed[env_ids] = int(seed)
        self.step_count[env_ids] = 0
        for history in (
            self._abort_id, self._abort_completed_count, self._abort_succeeded, self._abort_event,
            self._return_event, self._maneuver_completed_events, self._maneuver_failed_events,
            self._had_violation, self._departure_tangent, self._orbit_normal, self._hover_position_m,
            self._hover_superseded_event, self._hover_superseded_command, self._attitude_polar_cap,
        ):
            history[env_ids] = 0
        self._pending_maneuver[env_ids] = int(Maneuver.NONE)
        self._manual_steps[env_ids] = 0
        self._invalid_state[env_ids] = False
        if self.num_envs == 1:
            self._manual_control = False
            self._recovery_state, self._recovery_event, self._recovery_failure = "idle", "", ""
            self._recovery_id = self._recovery_deadline = self._recovery_hold_steps = 0
            self._recovery_event_pending = False
            self._collision_detected = None

        # Explicit resets discard old results; automatic resets preserve them for reward and telemetry reads.
        if not preserve_terminal:
            self._last_evaluated_step_id = -1
            self._terminal_telemetry = None
            self._terminal_inspection_history = None
            self._last_telemetry = {}

        # Preserve the sampling order: direction, distance, then small inward speed.
        count = len(env_ids)
        sampling_device = self.device if sampling_device is None else torch.device(sampling_device)
        initial_direction = sample_directions_in_cone(
            count, self.mission_cfg.approach_axis_xyz,
            self.mission_cfg.corridor_half_angle_deg * 0.6, device=sampling_device,
        )
        self.planner.select_and_lock_goal(env_ids, initial_direction.to(self.device), self._covered)
        initial_distance_m = torch.empty(count, device=sampling_device).uniform_(
            self.mission_cfg.approach_start_min_m, self.mission_cfg.approach_start_max_m
        )
        initial_quaternion_xyzw = torch.tensor((0., 0., 0., 1.), device=self.device).repeat(count, 1)
        speed_limit = parameter_rows(self.mission_cfg.velocity_limit_mps, env_ids)
        if getattr(speed_limit, "ndim", 0):
            initial_speed_mps = torch.rand(count, device=sampling_device)
            initial_speed_mps *= speed_limit.to(sampling_device).clamp(max=0.04) * 0.5
        else:
            initial_speed_mps = torch.empty(count, device=sampling_device).uniform_(0.0, min(0.02, speed_limit * 0.5))
        initial_direction = initial_direction.to(self.device)
        initial_distance_m, initial_speed_mps = initial_distance_m.to(self.device), initial_speed_mps.to(self.device)
        return TargetRelativeState(
            initial_direction * initial_distance_m[:, None], initial_quaternion_xyzw,
            -initial_direction * initial_speed_mps[:, None], torch.zeros(count, 3, device=self.device),
        )

    # ====================================================================================================
    # POLICY OBSERVATION AND CAMERA POINTING
    # ====================================================================================================
    def build_policy_observation(self, state: TargetRelativeState) -> torch.Tensor:
        """Build the shared (N, 18) policy observation from kinematics and current task history.

        Optional noise affects normalized position and linear-velocity entries. Each call samples its own noise;
        image capture does not control this path or replace the supplied state.
        """
        observation = state.to_policy_observation(
            coverage_fraction=self._covered.float().mean(dim=1),
            abort_requested=self._abort_requested, cfg=self.mission_cfg,
        )
        if self.mission_cfg.sensor_noise_std > 0:
            for field_slice in (OBS_POSITION, OBS_LINEAR_VELOCITY):
                observation[:, field_slice] += (
                    torch.randn_like(observation[:, field_slice]) * self.mission_cfg.sensor_noise_std
                )
        if self.mission_cfg.observation_delay_steps == 0:
            return observation
        return self._delay_observation(observation)

    def _delay_observation(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the observation from observation_delay_steps control steps ago (comms delay, D.3).

        History shifts once per evaluated control step, so repeated engine calls within one step return the
        same delayed value. A freshly reset environment sees its first observation until real history exists.
        """
        if self._observation_buffer is None:
            self._observation_buffer = observation.unsqueeze(0).repeat(
                self.mission_cfg.observation_delay_steps + 1, 1, 1,
            )
        elif self._observation_buffer_step != self._last_evaluated_step_id:
            self._observation_buffer[:-1] = self._observation_buffer[1:].clone()
            self._observation_buffer[-1] = observation
        refill = self._observation_refill
        if refill.any():
            self._observation_buffer[:, refill] = observation[refill]
            refill[:] = False
        self._observation_buffer_step = self._last_evaluated_step_id
        return self._observation_buffer[0].clone()

    def compute_target_direction(self, state: TargetRelativeState) -> torch.Tensor:
        """Return desired camera pointing directions (N, 3) toward the visual target, in world axes."""
        target = self.visual_target.expand(self.num_envs, -1)
        survey_planner = self.segment_planner
        if survey_planner is not None:
            active, _, points = survey_planner.guidance(
                self._phase if self._tensor_survey else self._phase.detach().cpu().numpy(), pointing=True)
            mask = torch.as_tensor(active, device=self.device)
            # Correct camera translation so the optical centre, rather than the body origin, aims at the sample.
            offset = torch.as_tensor(self.regional.observer.geometry.camera_offset_m,
                                     dtype=state.position_m.dtype, device=self.device).expand(self.num_envs, -1)
            points = torch.as_tensor(points, dtype=state.position_m.dtype, device=self.device)
            points = points - rotate_vectors_xyzw(state.quaternion_xyzw, offset)
            target = torch.where(mask[:, None], points, target)
        elif self.viewpoint_goals is not None:
            target = self.viewpoint_goals.pointing_target(target, state.position_m.dtype, state.quaternion_xyzw,
                                                          self._phase)
        return direction_to_target(state.position_m, target)

    def compute_camera_pointing(
        self, state: TargetRelativeState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return actual camera boresight (N, 3), pointing error in degrees (N,), and aligned flags (N,)."""
        return compute_camera_pointing(
            state.quaternion_xyzw, self.compute_target_direction(state),
            self.mission_cfg.camera_alignment_tolerance_deg,
        )

    def get_controller_inputs(self, observation: torch.Tensor, state: TargetRelativeState) -> dict[str, Any]:
        """Attach current maneuver, navigation and pointing inputs without changing the supplied observation.

        This is the control boundary, so ground commands whose uplink delay has elapsed are delivered first.
        region_mode, target_attitude_valid and target_attitude (XYZW, observation dtype) describe the optional
        regional or exported-viewpoint attitude; Total rows carry False, False and the identity quaternion.
        """
        if self._command_queue:
            self._deliver_due_commands(state, self._last_evaluated_step_id)
        observation = observation.clone()
        observation[:, OBS_ABORT_REQUESTED] = self._abort_requested.to(observation)
        navigation = self.planner.goal_direction.detach().clone()
        survey_planner = self.segment_planner
        if self.segment_planner is not None:
            selected = torch.as_tensor(self.segment_planner.active, device=self.device)
            radial = state.position_m / state.position_m.norm(dim=1, keepdim=True).clamp_min(1e-9)
            navigation[selected] = radial[selected]
        if survey_planner is not None:
            active, directions, _ = survey_planner.guidance(
                self._phase if self._tensor_survey else self._phase.detach().cpu().numpy())
            mask = torch.as_tensor(active, device=self.device)
            navigation[mask] = torch.as_tensor(directions, dtype=navigation.dtype, device=self.device)[mask]
        elif self.viewpoint_goals is not None:
            radial = state.position_m / state.position_m.norm(dim=1, keepdim=True).clamp_min(1e-9)
            navigation = self.viewpoint_goals.navigation(navigation, radial, self._phase)
        region_mode, target_valid, target_attitude = self._target_attitude_inputs(observation)
        return {
            "observation": observation,
            "navigation_goal": navigation,
            "pointing_direction": self.compute_target_direction(state).detach().clone(),
            "inspection_enabled": (self._phase == MissionPhase.INSPECT).detach().clone(),
            "flight_phase": self._phase.detach().clone(),
            "orbit_normal": self._orbit_normal.detach().clone(),
            "hover_position_m": self._hover_position_m.detach().clone(),
            "region_mode": region_mode,
            "target_attitude_valid": target_valid,
            "target_attitude": target_attitude,
        }

    def _target_attitude_inputs(self, observation: torch.Tensor):
        """Return region mode, target-attitude validity (N,) and target body quaternions (N, 4) for controllers.

        Position and attitude are read from the supplied observation exactly as the regional controller reads
        them. Live regional rows reuse the planner's attitude guidance (the same call the Segment controller
        makes); batched viewpoint goals use the tensor solver and also refresh attitude_polar_cap.
        """
        region_mode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        valid = region_mode.clone()
        target = observation.new_zeros((self.num_envs, 4))
        target[:, 3] = 1
        self._attitude_polar_cap = region_mode.clone()
        planner = self.segment_planner
        if planner is not None:
            region_mode = torch.tensor(planner.active, dtype=torch.bool, device=self.device)
            if planner.active.any():
                position = observation[:, OBS_POSITION] * self.mission_cfg.max_range_m
                raw = observation[:, OBS_QUATERNION]
                current = raw / torch.linalg.norm(raw, dim=1, keepdim=True).clamp_min(1e-12)
                active, rotations = planner.attitude_guidance(
                    position.detach().cpu().numpy(), self._phase.detach().cpu().numpy(), current.detach().cpu().numpy())
                valid = torch.tensor(active, dtype=torch.bool, device=self.device)
                if active.any():
                    rotation = torch.as_tensor(rotations[active], dtype=observation.dtype, device=self.device)
                    target[valid] = rotation_matrix_to_quaternion_xyzw(rotation)
        elif self.viewpoint_goals is not None:
            region_mode = self.viewpoint_goals.active.clone()
            valid, target, self._attitude_polar_cap = self.viewpoint_goals.target_attitude(
                observation, self._phase, self.mission_cfg.max_range_m)
        return region_mode, valid, target

    @property
    def attitude_polar_cap(self) -> torch.Tensor:
        """(N,) rows whose latest viewpoint target attitude used the pole-cap roll correction (batch only)."""
        return self._attitude_polar_cap.clone()

    # ====================================================================================================
    # USER MANEUVERS: VALIDATE AT THE CURRENT PHYSICAL CONTROL BOUNDARY
    # ====================================================================================================
    def request_inspection_task(self, parameters, state, *, episode_id=None):
        """Send a component task through the same optional uplink delay as other ground commands."""
        return self.request_flight_command("inspection_task", state, episode_id=episode_id, parameters=parameters)

    @property
    def segment_planner(self):
        """Expose the optional planner to the shared controller without capturing an initial None reference."""
        return self.regional.planner

    def _apply_inspection_task(self, parameters, state, *, episode_id=None):
        """Apply one task atomically to the live single-vehicle flight, without resetting coverage or physics."""
        if not self.regional.commands_available:
            return {"accepted": False,
                    "reason": "Regional switching requires a supported single flight whose controller follows tasks"}
        if (int(self._phase[0]) not in (MissionPhase.INSPECT, MissionPhase.HOVER)
                or self._recovery_state in ("retreat", "return") or self._close_up_active[0]
                or self._propellant_reserve[0] or self._manual_control
                or episode_id is not None and int(self._episode_id[0]) != episode_id):
            return {"accepted": False, "reason": "Task replacement requires automatic Inspect or Hover in this episode"}
        try:
            parameters = normalize_inspection_command(parameters)
        except (TypeError, ValueError) as exc:
            return {"accepted": False, "reason": str(exc)}
        mode = parameters.pop("mode")
        step = int(self.step_count[0])
        if mode == "total_nbv":
            if self.segment_planner is not None:
                self.segment_planner.deactivate(0, step=step, reason="interrupted")
            direction = state.position_m / state.position_m.norm(dim=1, keepdim=True).clamp_min(1e-9)
            self.planner.select_and_lock_goal(torch.tensor([0], device=self.device), direction, self._covered)
        else:
            try:
                planner = self.regional.ensure_planner()
            except ValueError as exc:
                return {"accepted": False, "reason": str(exc)}
            planner.replace_task(0, SegmentTask(**parameters), step=step)
        if self._phase[0] == MissionPhase.HOVER:
            self._apply_flight_command("continue_inspection", state)
        return {"accepted": True, "inspection_mode": mode,
                "inspection_task_id": int(self.segment_planner.task_id[0]) if self.segment_planner else 0}

    def _apply_region_history(self, parameters, state, *, episode_id=None):
        """Toggle passive historical observation without changing the current task or physical state."""
        if (not self.regional.commands_available
                or int(self._phase[0]) not in (MissionPhase.INSPECT, MissionPhase.HOVER)
                or self._recovery_state in ("retreat", "return") or self._close_up_active[0]
                or self._propellant_reserve[0] or self._manual_control
                or episode_id is not None and int(self._episode_id[0]) != episode_id):
            return {"accepted": False, "reason": "History changes require supported automatic Inspect or Hover"}
        try:
            self.regional.set_history(normalize_history_command(parameters)["enabled"])
        except ValueError as exc:
            return {"accepted": False, "reason": str(exc)}
        return {"accepted": True, "region_history_enabled": self.regional.history_enabled}

    def request_flight_command(
        self, command: str, state: TargetRelativeState, *, episode_id: int | None = None, abort_id: int | None = None,
        env_mask=None, parameters=None,
    ) -> dict[str, Any]:
        """Apply an eligible maneuver at the physical control boundary and return its acceptance status.

        State covers the full batch; optional episode/retreat identities filter eligible environments. The shared
        rule table defines allowed phases. Stale or unavailable requests are rejected rather than queued.
        """
        if command in {"inspection_task", "region_history"}:
            try:
                normalize = normalize_inspection_command if command == "inspection_task" else normalize_history_command
                parameters = normalize(parameters or {})
            except (TypeError, ValueError) as exc:
                return {"accepted": False, "command": command, "reason": str(exc)}
        elif parameters is not None:
            raise ValueError("Only inspection_task and region_history accept parameters")
        if command not in FLIGHT_COMMAND_PHASES and command not in {"inspection_task", "region_history"}:
            raise ValueError(f"Unknown flight command: {command}")
        if self._recovery_state in ("retreat", "return"):
            return {"accepted": False, "command": command, "reason": "Automatic recovery is in progress"}
        delay = self.mission_cfg.command_delay_steps
        if delay > 0:
            if env_mask is not None:
                raise ValueError("Addressed batch commands currently require zero command delay")
            # Uplink delay (D.3): eligibility is judged on arrival, against the state the inspector is in then.
            # Delivered at the control boundary after step `due`, i.e. exactly `delay` steps later than an
            # immediate request made now.
            due = self._last_evaluated_step_id + delay
            self._command_queue.append(
                {"command": command, "episode_id": episode_id, "abort_id": abort_id, "due_step_id": due,
                 **({"parameters": parameters} if command in {"inspection_task", "region_history"} else {})},
            )
            return {"accepted": True, "command": command, "queued": True, "delay_steps": delay,
                    "due_step_id": due}
        if command == "inspection_task":
            return {"command": command, **self._apply_inspection_task(parameters, state, episode_id=episode_id)}
        if command == "region_history":
            return {"command": command, **self._apply_region_history(parameters, state, episode_id=episode_id)}
        return self._apply_flight_command(command, state, episode_id=episode_id, abort_id=abort_id, env_mask=env_mask)

    def _deliver_due_commands(self, state: TargetRelativeState, step_id: int) -> None:
        """Apply queued ground commands due at or before step_id, oldest first, at a control boundary."""
        due = [entry for entry in self._command_queue if entry["due_step_id"] <= step_id]
        if not due:
            return
        self._command_queue = [entry for entry in self._command_queue if entry["due_step_id"] > step_id]
        for entry in due:
            if entry["command"] == "inspection_task":
                result = self._apply_inspection_task(entry["parameters"], state, episode_id=entry["episode_id"])
            elif entry["command"] == "region_history":
                result = self._apply_region_history(entry["parameters"], state, episode_id=entry["episode_id"])
            else:
                result = self._apply_flight_command(
                    entry["command"], state, episode_id=entry["episode_id"], abort_id=entry["abort_id"],
                )
            self.delivered_commands.append({**entry, "delivered_step_id": step_id, **result})

    def _apply_flight_command(
        self, command: str, state: TargetRelativeState, *, episode_id: int | None = None,
        abort_id: int | None = None, env_mask=None,
    ) -> dict[str, Any]:
        """Apply an eligible maneuver now; return acceptance, or the reason it no longer applies."""
        if self._recovery_state in ("retreat", "return"):
            return {"accepted": False, "command": command, "reason": "Automatic recovery is in progress"}
        eligible = torch.zeros_like(self._phase, dtype=torch.bool)
        for phase in FLIGHT_COMMAND_PHASES[command]:
            eligible |= self._phase == phase
        if episode_id is not None:
            eligible &= self._episode_id == int(episode_id)
        if abort_id is not None:
            eligible &= self._abort_id == int(abort_id)
        if env_mask is not None:
            eligible &= env_mask
        if command != "abort":
            reserve_blocked = eligible & self._propellant_reserve
            eligible &= ~self._propellant_reserve
            if env_mask is None and bool(reserve_blocked.any()) and not eligible.any():
                return {"accepted": False, "command": command,
                        "reason": "Propellant reserve reached: the inspector is retreating to the holding orbit"}
        if env_mask is None and not eligible.any():
            return {"accepted": False, "command": command, "reason": "Flight state changed or command unavailable"}
        hover_pending = self._pending_maneuver == int(Maneuver.HOVER)
        if command == "abort":
            self._begin_abort(eligible, state.position_m, state.linear_velocity_mps)
        elif command == "return_to_inspect":
            self._pending_maneuver[eligible] = int(Maneuver.ABORT_INSPECT)
            self._phase[eligible] = int(MissionPhase.RETURN)
            self._abort_requested[eligible] = False
            self._return_event[eligible] = True
            self._hold_steps[eligible] = 0
        elif command == "hover":
            self._pending_maneuver[eligible] = int(Maneuver.HOVER)
            self._hover_position_m[eligible] = state.position_m[eligible]
            self._phase[eligible] = int(MissionPhase.HOVER)
        elif command == "continue_inspection":
            if self.segment_planner is not None:
                eligible &= ~torch.as_tensor(self.segment_planner.active & self.segment_planner.completed,
                                              device=self.device)
                if env_mask is None and not eligible.any():
                    return {"accepted": False, "command": command,
                            "reason": "Inspection task is complete; apply a new component task to continue"}
            if self.viewpoint_goals is not None:
                # Batch twin of the completed task: only resume_total or a new viewpoint leaves this Hover.
                eligible &= ~self.viewpoint_goals.final_completed()
                if env_mask is None and not eligible.any():
                    return {"accepted": False, "command": command,
                            "reason": "Viewpoint goal is complete; request a new goal or resume Total inspection"}
            self._pending_maneuver[eligible] = int(Maneuver.HOVER_INSPECT)
            self._hover_position_m[eligible] = 0
            self._phase[eligible] = int(MissionPhase.INSPECT)
            self._close_up_active[eligible] = False
        elif command == "close_up":
            refused = self._begin_close_up(eligible, state)
            if env_mask is None and not (eligible & ~refused).any():
                if bool((eligible & self._close_up_fuel_refused_event).any()):
                    return {"accepted": False, "command": command,
                            "reason": "Not enough propellant for the close-up while keeping the reserve"}
                return {"accepted": False, "command": command,
                        "reason": "The straight path to the close-up point would pass inside the keep-out margin"}
            eligible &= ~refused
        if command in HOVER_SUPERSEDING_COMMANDS:
            # A user Continue/Abort replacing an unsettled Hover; internal retreats are not interrupts.
            superseded = eligible & hover_pending & (self._pending_maneuver != int(Maneuver.HOVER))
            self._hover_superseded_event |= superseded
            self._hover_superseded_command = torch.where(
                superseded, HOVER_SUPERSEDING_COMMANDS.index(command) + 1, self._hover_superseded_command)
        return {"accepted": eligible if env_mask is not None else True, "command": command}

    # ====================================================================================================
    # EXPORTED VIEWPOINT GOALS (BATCHED LEARNING FLIGHTS)
    # ====================================================================================================
    def request_viewpoint_goal(
        self, state: TargetRelativeState, direction, aim_point_m, optical_up=None, *, final, viewpoint_id=None,
        env_mask,
    ) -> dict[str, Any]:
        """Give addressed automatic Inspect/Hover rows a new exported view goal; Hover rows continue toward it.

        direction (N, 3) is the goal's shell direction (the goal sits at direction x standoff_m), aim_point_m (N, 3)
        the target-local aim point and optical_up (N, 3) the calibrated camera up at that view; None derives it like
        the planner's candidate rotation. final and viewpoint_id are scalars or (N,) tensors. The environment never
        starts a Hover for a goal: the caller decides after viewpoint_completed_event. Returns {"accepted": (N,)}.
        """
        eligible = self._viewpoint_rows(env_mask)
        eligible = self.viewpoint_goals.assign(eligible, direction, aim_point_m, optical_up, final, viewpoint_id,
                                               self.mission_cfg.standoff_m)
        hovering = eligible & (self._phase == MissionPhase.HOVER)
        self._apply_flight_command("continue_inspection", state, env_mask=hovering)
        return {"accepted": eligible}

    def clear_viewpoint_goal(self, state: TargetRelativeState, *, env_mask) -> dict[str, Any]:
        """Return addressed automatic Inspect/Hover rows to Total NBV; the batch twin of inspection_task total_nbv.

        Active goals are released (an unfinished one records viewpoint_superseded_event) and their Total goal is
        reselected from the current radial direction; Hover rows then continue. Returns {"accepted": (N,)}.
        """
        eligible = self._viewpoint_rows(env_mask)
        released = self.viewpoint_goals.release(eligible)
        radial = state.position_m / state.position_m.norm(dim=1, keepdim=True).clamp_min(1e-9)
        # Reselect every row, then keep only released rows' goals: rows are independent, and no host sync is needed.
        goal_index, goal_direction = self.planner.goal_index.clone(), self.planner.goal_direction.clone()
        self.planner.select_and_lock_goal(torch.arange(self.num_envs, device=self.device), radial, self._covered)
        self.planner.goal_index.copy_(torch.where(released, self.planner.goal_index, goal_index))
        self.planner.goal_direction.copy_(torch.where(released[:, None], self.planner.goal_direction, goal_direction))
        hovering = eligible & (self._phase == MissionPhase.HOVER)
        self._apply_flight_command("continue_inspection", state, env_mask=hovering)
        return {"accepted": eligible}

    def _viewpoint_rows(self, env_mask) -> torch.Tensor:
        """Rows that may change goals now: addressed, automatic Inspect/Hover, without close-up or reserve."""
        if self.viewpoint_goals is None:
            raise ValueError("Viewpoint goals require an environment built with viewpoint_camera")
        if self.mission_cfg.command_delay_steps > 0:
            raise ValueError("Viewpoint goals currently require zero command delay")
        if (not torch.is_tensor(env_mask) or env_mask.dtype != torch.bool or env_mask.shape != (self.num_envs,)):
            raise ValueError("Viewpoint goals require an (N,) boolean env_mask")
        rows = env_mask.to(self.device) & ((self._phase == MissionPhase.INSPECT) | (self._phase == MissionPhase.HOVER))
        if self._recovery_state in ("retreat", "return") or self._manual_control:
            rows = torch.zeros_like(rows)
        return rows & ~self._close_up_active & ~self._propellant_reserve

    # ====================================================================================================
    # CLOSE-UP INSPECTION (C.4)
    # ====================================================================================================
    def close_up_points(self, position_m: torch.Tensor) -> torch.Tensor:
        """Return the (N, 3) close-up points: the target radius along the designated or current direction."""
        cfg = self.mission_cfg
        if cfg.close_up_direction_xyz is not None:
            direction = torch.as_tensor(cfg.close_up_direction_xyz, dtype=position_m.dtype, device=position_m.device)
            direction = (direction / torch.linalg.norm(direction)).expand_as(position_m)
        else:
            direction = position_m / torch.linalg.norm(position_m, dim=1, keepdim=True).clamp_min(1e-8)
        return direction * cfg.close_up_target_radius_m

    def close_up_path_clearance_m(self, position_m: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Return the (N,) smallest distance from the target to the straight segment from position to point."""
        delta = points - position_m
        length2 = (delta * delta).sum(dim=1).clamp_min(1e-12)
        t = (-(position_m * delta).sum(dim=1) / length2).clamp(0, 1)
        return torch.linalg.norm(position_m + t[:, None] * delta, dim=1)

    def close_up_fuel_needed_kg(self, state: TargetRelativeState, points: torch.Tensor) -> torch.Tensor:
        """Estimate the (N,) propellant a close-up from here burns, from this episode's measured burn rate.

        Time = hold + travel in and out at the current speed (at least close_up_min_speed_mps); the measured rate
        carries the real control losses, which an ideal delta-v estimate would miss. Zero before any burn.
        """
        cfg = self.mission_cfg
        elapsed_s = (self.step_count.to(torch.float64) * self.step_dt).clamp_min(self.step_dt)
        rate_kg_s = self._propellant_used_kg.to(torch.float64) / elapsed_s
        distance_m = torch.linalg.norm(points - state.position_m, dim=1).to(torch.float64)
        speed = torch.linalg.norm(state.linear_velocity_mps, dim=1).to(torch.float64)
        speed = speed.clamp_min(cfg.close_up_min_speed_mps)
        duration_s = cfg.close_up_hold_steps * self.step_dt + 2 * distance_m / speed
        return cfg.close_up_fuel_margin * rate_kg_s * duration_s

    def _begin_close_up(self, selected: torch.Tensor, state: TargetRelativeState) -> torch.Tensor:
        """Start close-ups for an (N,) selection in INSPECT; return the (N,) mask refused (path or propellant).

        With a propellant model the close-up also needs fuel - estimated need >= reserve (close_up_fuel_needed_kg).

        The point is held with the existing Hover maneuver, so the controller, its safety escape radius and the
        hover completion event are reused unchanged; the close-up flags mark these steps in telemetry.jsonl.
        """
        cfg = self.mission_cfg
        position_m = state.position_m
        points = self.close_up_points(position_m)
        clear = self.close_up_path_clearance_m(position_m, points) >= cfg.keepout_m + cfg.standoff_tolerance_m
        fuel_ok = torch.ones_like(selected)
        if self.thrusters is not None:
            needed = self.close_up_fuel_needed_kg(state, points)
            reserve_kg = cfg.propellant_reserve_fraction * self.thrusters.model["propellant_kg"]
            fuel_ok = (self.thrusters.fuel_kg - needed >= reserve_kg) & ~self._propellant_reserve
            self._close_up_fuel_needed_kg = torch.where(selected, needed, self._close_up_fuel_needed_kg)
        start = selected & clear & fuel_ok
        refused = selected & ~(clear & fuel_ok)
        self._close_up_fuel_refused_event |= selected & clear & ~fuel_ok
        self._pending_maneuver[start] = int(Maneuver.HOVER)
        self._hover_position_m[start] = points[start].to(self._hover_position_m.dtype)
        self._phase[start] = int(MissionPhase.HOVER)
        self._close_up_active[start] = True
        self._close_up_hold_steps[start] = 0
        self._close_up_started_event |= start
        self._close_up_refused_event |= refused
        return refused

    def _start_scheduled_close_up(self, state: TargetRelativeState) -> None:
        """Fire a scheduled close-up at the first INSPECT step at or after close_up_trigger_step."""
        due = ((self._close_up_trigger_step >= 0) & (self.step_count >= self._close_up_trigger_step)
               & (self._phase == MissionPhase.INSPECT) & ~self._close_up_active)
        if due.any():
            self._begin_close_up(due, state)
            self._close_up_trigger_step[due] = -1

    def _advance_close_up(self, state: TargetRelativeState, speed_mps: torch.Tensor,
                          evaluation: MissionEvaluation, angular_velocity_violation: torch.Tensor) -> None:
        """Count settled hold steps, then retreat to the outer orbit; any safety flag retreats at once."""
        cfg = self.mission_cfg
        active = self._close_up_active & (self._phase == MissionPhase.HOVER)
        ended_elsewhere = self._close_up_active & ~active   # an Abort command, the propellant reserve or recovery
        self._close_up_active &= active  # Continue/Abort commands or recovery end the close-up.
        self._close_up_aborted_event |= ended_elsewhere
        if not active.any():
            return
        unsafe = (evaluation.keepout_violation | evaluation.corridor_violation | evaluation.velocity_violation
                  | evaluation.outside_range | angular_velocity_violation | self._invalid_state)
        retreat_now = active & unsafe & ~evaluation.terminated
        settled = (torch.linalg.norm(state.position_m - self._hover_position_m, dim=1) < HOVER_POSITION_TOLERANCE_M) \
            & (speed_mps < cfg.settled_speed_tolerance_mps)
        self._close_up_hold_steps += (active & ~unsafe & settled).long()
        finished = active & ~unsafe & (self._close_up_hold_steps >= cfg.close_up_hold_steps)
        retreat = retreat_now | finished
        if retreat.any():
            self._begin_abort(retreat, state.position_m, state.linear_velocity_mps)
            self._close_up_active[retreat] = False
        self._close_up_completed_event |= finished
        self._close_up_aborted_event |= retreat_now
        self._close_up_active &= ~evaluation.terminated

    def _close_up_telemetry(self) -> dict[str, torch.Tensor]:
        """Close-up markers for telemetry.jsonl; telemetry.csv keeps its published column set."""
        return {
            "close_up_active": self._close_up_active.clone(),
            "close_up_hold_steps": self._close_up_hold_steps.clone(),
            "close_up_started_event": self._close_up_started_event.clone(),
            "close_up_completed_event": self._close_up_completed_event.clone(),
            "close_up_aborted_event": self._close_up_aborted_event.clone(),
            "close_up_refused_event": self._close_up_refused_event.clone(),
            "close_up_fuel_refused_event": self._close_up_fuel_refused_event.clone(),
            "close_up_fuel_needed_kg": self._close_up_fuel_needed_kg.clone(),
            "close_up_target_radius_m": torch.full_like(self._close_up_hold_steps, 0, dtype=torch.float32)
            + self.mission_cfg.close_up_target_radius_m,
        }

    def flight_state(self, index: int = 0) -> dict[str, Any]:
        """Describe the current phase and legal controls, including the pre-action state used by capture."""
        phase = PHASE_NAMES[int(self._phase[index])]
        commands = [] if self._recovery_state in ("retreat", "return") else list(allowed_flight_commands(phase))
        if (self.segment_planner is not None and self.segment_planner.active[index]
                and self.segment_planner.status[index] == "completed"
                and "continue_inspection" in commands):
            commands.remove("continue_inspection")
        if (self.regional.commands_available and phase in {"inspect", "hover"}
                and self._recovery_state not in {"retreat", "return"} and not self._close_up_active[index]
                and not self._propellant_reserve[index] and not self._manual_control):
            commands.extend(("inspection_task", "region_history"))
        return {
            "phase": phase, "episode_id": int(self._episode_id[index]), "abort_id": int(self._abort_id[index]),
            "available_commands": commands,
            **self.recovery_status(), "step": int(self.step_count[index]),
            "last_delivered_command": self.delivered_commands[-1] if self.delivered_commands else None,
            "dt_s": self.step_dt,
            "manual_steps": int(self._manual_steps[index]),
            "automatic_steps": int(self.step_count[index] - self._manual_steps[index]),
            "safety_failed": bool(self._had_violation[index]),
            **{key: value[index] for key, value in self.regional.telemetry(self.step_count.cpu().numpy()).items()},
        }

    def enable_interactive_recovery(self, enabled=True, *, timeout_seconds=1800.) -> None:
        """Explicitly opt one interactive Scripted body into recovery; this is never a saved mission option."""
        if type(enabled) is not bool or enabled and self.num_envs != 1:
            raise ValueError("Interactive recovery requires one vehicle and an explicit boolean mode")
        if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 3600:
            raise ValueError("Recovery timeout must be between 1 and 3600 simulation seconds")
        self._interactive_recovery, self._recovery_timeout_s = enabled, float(timeout_seconds)

    def set_manual_control(self, active: bool) -> None:
        """Allow radius/contact safety recovery only during actual manual ownership or requested recovery."""
        if type(active) is not bool:
            raise ValueError("Manual ownership must be boolean")
        if active and self._recovery_state in ("retreat", "return"):
            raise ValueError("Finish automatic recovery before manual takeover")
        self._manual_control = active

    def update_collision_observation(self, detected: bool | None, available: bool) -> None:
        """Receive this control step's real contact observation; absence of a monitor is explicitly unknown."""
        if torch.is_tensor(detected):
            if detected.shape != (self.num_envs,) or detected.dtype != torch.bool or available is not True:
                raise ValueError("Batch contact observations require (N,) booleans and available monitors")
            self._batch_collision = detected.to(self.device)
            self._collision_monitor_available = True
            self._collision_detected = None
            return
        self._batch_collision = None
        if type(available) is not bool or detected is not None and type(detected) is not bool:
            raise ValueError("Collision observation must be boolean or unknown")
        self._collision_monitor_available = available
        self._collision_detected = detected if available else None

    def recovery_status(self) -> dict[str, Any]:
        """Return authoritative interaction state without querying or changing physical state."""
        return {"recovery_state": self._recovery_state, "recovery_id": self._recovery_id,
                "recovery_event": self._recovery_event, "recovery_failure": self._recovery_failure,
                "collision_detected": self._batch_collision if self._batch_collision is not None else self._collision_detected,
                "collision_monitor_available": self._collision_monitor_available}

    def note_runtime_failure(self, reason: str) -> dict[str, Any]:
        """Latch native failure evidence without inventing a physical step or changing the last valid kinematics."""
        self._had_violation.fill_(True)
        if self._recovery_state in ("retreat", "return"):
            self._fail_recovery(str(reason))
        return self.flight_state()

    def request_manual_recovery(self, state: TargetRelativeState) -> dict[str, Any]:
        """Begin one bounded retreat/return from the current real state; never reset body or task history."""
        if not self._interactive_recovery:
            return {"accepted": False, "reason": "Interactive Scripted recovery is unavailable"}
        if self._recovery_state in ("retreat", "return"):
            return {"accepted": False, "reason": "Automatic recovery is already in progress"}
        if not self._manual_control:
            return {"accepted": False, "reason": "Take manual control before requesting automatic recovery"}
        values = (state.position_m, state.linear_velocity_mps, state.quaternion_xyzw, state.angular_velocity_radps)
        radius = torch.linalg.norm(state.position_m, dim=1)
        if (not all(torch.isfinite(value).all() for value in values) or bool((radius < 1e-4).any())
                or bool((torch.linalg.norm(state.quaternion_xyzw, dim=1) < 1e-6).any())
                or bool((radius > self.mission_cfg.max_range_m).any())):
            return {"accepted": False, "reason": "Current physical state cannot be recovered safely"}
        self._recovery_id += 1
        self._recovery_state, self._recovery_event, self._recovery_failure = "retreat", "start", ""
        self._recovery_event_pending = True
        self._recovery_deadline = int(self.step_count[0]) + math.ceil(self._recovery_timeout_s / self.step_dt)
        self._recovery_hold_steps = 0
        self._manual_control = False
        self._phase.fill_(int(MissionPhase.ABORT))
        self._abort_requested.fill_(True)
        self._hold_steps.zero_()
        self._pending_maneuver.fill_(int(Maneuver.NONE))
        return {"accepted": True, "recovery_id": self._recovery_id}

    def _begin_abort(
        self, selected: torch.Tensor, position_m: torch.Tensor, linear_velocity_mps: torch.Tensor,
    ) -> None:
        """Start retreats for a boolean (N,) selection and preserve their original tangential motion.

        Position and velocity are (N, 3) in task-relative world axes, measured in metres and m/s. Only selected
        maneuver fields and hold counters change; physical state, episode clocks and cumulative history survive.
        """
        radial = position_m / torch.linalg.norm(position_m, dim=1, keepdim=True).clamp_min(1e-8)
        tangent = linear_velocity_mps - (linear_velocity_mps * radial).sum(dim=1, keepdim=True) * radial
        self._departure_tangent[selected] = tangent[selected]
        self._abort_id[selected] += 1
        self._pending_maneuver[selected] = int(Maneuver.ABORT)
        self._abort_succeeded[selected] = False
        self._abort_requested[selected] = True
        self._abort_event[selected] = True
        self._phase[selected] = int(MissionPhase.ABORT)
        self._hold_steps[selected] = 0
        self._hover_position_m[selected] = 0

    # ====================================================================================================
    # ACTUATOR PROCESSING
    # ====================================================================================================
    def prepare_action(
        self, actions: torch.Tensor, quaternion_xyzw: torch.Tensor | None = None, *,
        state: TargetRelativeState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clamp and delay normalized actions (N, 6), then return world-frame force in N and torque in N*m.

        The queue has latency_steps + 1 entries. After shifting in this command, its oldest entry is applied.
        This method prepares the wrench; the engine bridge applies it and advances physics. With the safety filter
        on, state (the inspector's kinematics at this control step) is required, and the filter's admissible command
        replaces the clamped one before it enters the queue; the commands already queued are the filter's prediction
        horizon.
        """
        if not torch.isfinite(actions).all():
            raise ValueError("Actuator commands must be finite")
        self._commanded_actions = actions.clone().clamp(-1.0, 1.0)
        if self.safety_filter is not None:
            if state is None and self.control_state_reader is not None:
                state = self.control_state_reader()
            if state is None:
                raise ValueError("The safety filter needs the inspector state at the control step")
            self._commanded_actions = self.safety_filter.filter(
                self._commanded_actions, state, self._action_buffer[1:])
        self._action_buffer[:-1] = self._action_buffer[1:].clone()
        self._action_buffer[-1] = self._commanded_actions
        self._applied_actions = self._action_buffer[0].clone()
        self._ledger_pending = True
        force = self._applied_actions[:, :3] * parameter_rows(self.mission_cfg.max_thrust_n, column=True)
        torque = self._applied_actions[:, 3:] * parameter_rows(self.mission_cfg.max_torque_nm, column=True)
        if self.thrusters is None:
            return force, torque
        if quaternion_xyzw is None:
            raise ValueError("Physical thrusters require the current body quaternion")
        conjugate = quaternion_xyzw.clone()
        conjugate[:, :3] *= -1
        force /= (torch.linalg.norm(force, dim=1, keepdim=True)
                  / parameter_rows(self.mission_cfg.max_thrust_n, column=True)).clamp_min(1)
        torque /= (torch.linalg.norm(torque, dim=1, keepdim=True)
                   / parameter_rows(self.mission_cfg.max_torque_nm, column=True)).clamp_min(1)
        wrench_body = torch.cat((rotate_vectors_xyzw(conjugate, force),
                                 rotate_vectors_xyzw(conjugate, torque)), dim=1)
        self._applied_body_wrench = self.thrusters.advance(wrench_body)
        self._wrench_sum.zero_()
        self._wrench_samples = 0
        return self.physical_wrench(quaternion_xyzw, record=False)

    def physical_wrench(self, quaternion_xyzw, *, record=True):
        """Rotate the valve wrench each physics substep; record its actual mean world-axis action."""
        from autonomous.environment.flight_math import rotate_vectors_xyzw

        force = rotate_vectors_xyzw(quaternion_xyzw, self._applied_body_wrench[:, :3])
        torque = rotate_vectors_xyzw(quaternion_xyzw, self._applied_body_wrench[:, 3:])
        action = torch.cat((force / parameter_rows(self.mission_cfg.max_thrust_n, column=True),
                            torque / parameter_rows(self.mission_cfg.max_torque_nm, column=True)), dim=1)
        if record:
            self._wrench_sum += action
            self._wrench_samples += 1
            self._applied_actions = self._wrench_sum / self._wrench_samples
        else:
            self._applied_actions = action
        return force, torque

    # ====================================================================================================
    # CONTROL-STEP EVALUATION
    # ====================================================================================================
    def step(
        self, state: TargetRelativeState, step_count: torch.Tensor, *, step_id: int, active_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate supplied kinematics once per control step; return reward, terminated and time-out (N,).

        step_count (N,) contains episode-local counters. step_id identifies the shared engine control step,
        so repeated reward/termination callbacks return cached results without advancing task history again.
        """
        current_step_id = int(step_id)
        if current_step_id == self._last_evaluated_step_id:
            return self._last_telemetry["reward"], self._cached_terminated, self._cached_time_out
        frozen = self._freeze_inactive_histories(active_mask) if active_mask is not None else []
        self._last_evaluated_step_id = current_step_id
        self.step_count = step_count.clone()
        if not self._recovery_event_pending:
            self._recovery_event = ""
        self._recovery_event_pending = False
        state_values = (state.position_m, state.linear_velocity_mps, state.quaternion_xyzw,
                        state.angular_velocity_radps)
        self._invalid_state = ~torch.stack([torch.isfinite(value).all(dim=1) for value in state_values]).all(dim=0)
        self._invalid_state |= torch.linalg.norm(state.position_m, dim=1) < 1e-4
        self._invalid_state |= torch.linalg.norm(state.quaternion_xyzw, dim=1) < 1e-6
        if self._command_queue:
            # Fallback for callers that skip get_controller_inputs: deliver anything already overdue.
            self._deliver_due_commands(state, current_step_id - 1)
        self._advance_propellant_ledger()
        self._check_propellant_reserve(state)
        self._start_scheduled_close_up(state)

        # Keep the transition step in its maneuver score, even if completion changes the phase/pending request.
        maneuver_step = (
            (self._pending_maneuver != Maneuver.NONE) | (self._phase == MissionPhase.HOVER)
            | (self._phase == MissionPhase.ABORT) | (self._phase == MissionPhase.OUTER_ORBIT)
            | (self._phase == MissionPhase.RETURN)
        )
        (
            range_m, speed_mps, radial_direction, radial_velocity_mps, corridor_angle_deg, progress, evaluation,
        ) = self._advance_task_state(state.position_m, state.linear_velocity_mps)
        # Start ordinary scoring on the first INSPECT step; later drift must not disable it again.
        self._inspection_started |= self._phase == MissionPhase.INSPECT
        time_out = self.step_count >= self._episode_step_limit
        if self._recovery_state in ("retreat", "return") and bool(time_out.any()):
            self._fail_recovery("Episode budget expired during recovery")
        # A reserve retreat that reached the holding orbit ends the run there, with its remaining propellant,
        # once its abort maneuver has settled: terminating with the abort still pending would record the
        # intended retreat as a failed abort (_settle_maneuver treats a pending maneuver at termination as failed).
        self._propellant_reserve_stop = (
            self._propellant_reserve & (self._phase == MissionPhase.OUTER_ORBIT)
            & (self._pending_maneuver == int(Maneuver.NONE))
        )
        evaluation.terminated = evaluation.terminated | self._propellant_reserve_stop
        self._cached_terminated = evaluation.terminated
        self._cached_time_out = time_out

        # Compute measurements and reward before assembling a snapshot for the recorder.
        # Include scheduled retreats that were accepted during this step's task update.
        maneuver_step |= self._pending_maneuver != Maneuver.NONE
        metrics = self._calculate_step_metrics(
            state, range_m, speed_mps, radial_velocity_mps, progress, evaluation, time_out, maneuver_step,
        )
        self._advance_close_up(state, speed_mps, evaluation, metrics["angular_velocity_violation"])
        self._unique_covered |= progress.covered
        unique_coverage_fraction = self._unique_covered.float().mean(dim=1)
        self._had_violation |= (
            evaluation.keepout_violation | evaluation.corridor_violation | evaluation.velocity_violation
            | evaluation.outside_range | metrics["angular_velocity_violation"] | self._invalid_state
        )
        if self._collision_detected is True or self._recovery_state == "failed":
            self._had_violation.fill_(True)
        if self._batch_collision is not None:
            self._had_violation |= self._batch_collision
        evaluation.task_success = episode_success(
            unique_coverage_fraction, self._had_violation,
            self._abort_id, self._abort_completed_count, self.mission_cfg.coverage_target,
        )
        if self.mission_cfg.inspection_target != "whole":
            evaluation.task_success.zero_()  # Regional completion is not a qualified whole-target success.
        cycle_completed = cycle_completion_mask(progress, evaluation, self.mission_cfg)

        # Assemble every output field once, before clearing cycle history or one-step maneuver events.
        self._last_telemetry = self._build_step_telemetry(
            state=state, range_m=range_m, speed_mps=speed_mps, corridor_angle_deg=corridor_angle_deg,
            progress=progress, evaluation=evaluation, time_out=time_out, metrics=metrics,
            unique_coverage_fraction=unique_coverage_fraction, cycle_completed=cycle_completed,
        )
        self._update_surface_survey(state, unique_coverage_fraction, evaluation.terminated)
        self._update_viewpoint_goals(state, metrics["camera_aligned"], evaluation.terminated)
        self._update_coverage_cycles(radial_direction, cycle_completed)
        for event in (
            self._abort_event, self._return_event, self._maneuver_completed_events, self._maneuver_failed_events,
            self._close_up_started_event, self._close_up_completed_event, self._close_up_aborted_event,
            self._close_up_refused_event, self._close_up_fuel_refused_event,
            self._hover_superseded_event, self._hover_superseded_command,
        ):
            event.zero_()

        # Preserve final results until the recorder reads them, even if the engine resets immediately.
        if torch.any(self._cached_terminated | self._cached_time_out):
            self.finish_inspection_tasks("timeout" if bool(self._cached_time_out[0]) else "terminated")
            self._terminal_telemetry = {
                key: value.clone() if hasattr(value, "clone") else value
                for key, value in self._last_telemetry.items()
            }
        for owner, name, mask, values in frozen:
            current = getattr(owner, name)
            current.copy_(torch.where(mask.reshape((-1,) + (1,) * (current.ndim - 1)), values, current))
        return self._last_telemetry["reward"], self._cached_terminated, self._cached_time_out

    def _freeze_inactive_histories(self, active_mask):
        """Preserve completed rows while explicit batch callers continue other episodes without auto-reset."""
        inactive = ~active_mask
        groups = [(self, (
            "step_count", "_covered", "_unique_covered", "_cycle_id", "_hold_steps", "_phase",
            "_inspection_started", "_abort_requested", "_abort_trigger_step", "_abort_id",
            "_abort_completed_count", "_abort_succeeded", "_abort_event", "_return_event", "_pending_maneuver",
            "_maneuver_completed_events", "_maneuver_failed_events", "_had_violation", "_departure_tangent",
            "_orbit_normal", "_hover_position_m", "_thruster_impulse_ns", "_propellant_used_kg", "_delta_v_used_mps",
            "_propellant_reserve", "_propellant_reserve_event", "_propellant_reserve_stop",
            "_close_up_active", "_close_up_hold_steps", "_close_up_trigger_step",
            "_close_up_started_event", "_close_up_completed_event", "_close_up_aborted_event",
            "_close_up_refused_event", "_close_up_fuel_refused_event", "_close_up_fuel_needed_kg",
            "_hover_superseded_event", "_hover_superseded_command")),
            (self.planner, ("goal_direction", "goal_index", "goal_reached_event", "_patrol_active", "_patrol_covered"))]
        if self.viewpoint_goals is not None:
            groups.append((self.viewpoint_goals, ViewpointGoals.EPISODE_FIELDS))
        if self.surface_survey is not None:
            if not self._tensor_survey:
                raise ValueError("Active-row stepping requires the explicit tensor survey backend")
            groups.append((self.surface_survey, ("covered", "next_measurement_s")))
        return [(owner, name, inactive, getattr(owner, name).clone())
                for owner, names in groups for name in names]

    def _update_surface_survey(self, state, whole_coverage, terminated) -> None:
        """Measure the current optical view, then select guidance for the next action after scoring this one."""
        self._last_telemetry.update(self.regional.telemetry(self.step_count.cpu().numpy()))
        if self.surface_survey is None and self.regional.observer is None:
            return
        from autonomous.environment.flight_math import rotate_vectors_xyzw

        # Transfer one small state snapshot; target geometry and coverage remain shared CPU-side data.
        axes = torch.eye(3, dtype=state.position_m.dtype, device=self.device)
        rotations = torch.stack([rotate_vectors_xyzw(state.quaternion_xyzw, axis.expand(self.num_envs, -1))
                                 for axis in axes], dim=2).detach()
        positions, phases = state.position_m.detach(), self._phase.clone()
        phases[terminated] = -1
        if self._tensor_survey:
            times = self.step_count.double() * self.step_dt
        else:
            positions, rotations, phases = [v.cpu().numpy() for v in (positions, rotations, phases)]
            # Preserve the original float64 cadence; float32 can postpone a due measurement by one step.
            times = self.step_count.cpu().numpy() * self.step_dt
        if self.surface_survey is not None:
            self.surface_survey.observe(positions, rotations, phases, times)
            fractions = self.surface_survey.fractions()
            for name in REGION_COLUMNS:
                region = name.removesuffix("_coverage_fraction")
                i = self.surface_survey.geometry.region_names.index(region)
                self._last_telemetry[name] = torch.as_tensor(fractions[:, i], device=self.device)
        observed = self.regional.observe(positions, rotations, phases, times)
        if self.segment_planner is not None:
            self._update_segment_task(state, positions, phases, observed)
        else:
            self._last_telemetry.update(self.regional.telemetry(self.step_count.cpu().numpy()))

    def _update_segment_task(self, state, positions, phases, observed):
        """Record measured component coverage and trigger one physical Hover after task completion."""
        planner = self.segment_planner
        covered = self.regional.observer.covered
        phases = phases.copy()
        phases[self._close_up_active.cpu().numpy()] = -1
        if self._manual_control:
            phases[:] = -1  # Keep measured coverage, but do not take flight ownership from the operator.
        used_goal = planner.goal.copy()
        if observed is not None:
            # Manual Hover keeps its original anchor; drifting past a candidate cannot complete that visit.
            hover_positions = self._hover_position_m.detach().cpu().numpy()
            settled = ((torch.linalg.norm(state.position_m - self._hover_position_m, dim=1)
                        < HOVER_POSITION_TOLERANCE_M)
                       & (torch.linalg.norm(state.linear_velocity_mps, dim=1)
                          < self.mission_cfg.settled_speed_tolerance_mps)).cpu().numpy()
            completion_allowed = [
                phase != MissionPhase.HOVER or bool(
                    goal >= 0 and settled[i]
                    and ((hover_positions[i] - planner.viewpoints[goal]) ** 2).sum()
                    <= GOAL_REACHED_DISTANCE_M ** 2)
                for i, (phase, goal) in enumerate(zip(phases, used_goal))
            ]
            planner.update(positions, phases, covered, observed, steps=self.step_count.cpu().numpy(),
                           completion_allowed=completion_allowed, measured=self.regional.observer.last_measured)
        self._last_telemetry.update(self.regional.telemetry(self.step_count.cpu().numpy()))
        active = torch.as_tensor(planner.active, device=self.device)
        self._last_telemetry["navigation_goal_index"][active] = torch.as_tensor(used_goal, device=self.device)[active]
        self._last_telemetry["nbv_goal_reached_event"][active] = False
        complete = torch.as_tensor(planner.completed, device=self.device)
        regional_success = complete & ~self._had_violation & (self._abort_id == self._abort_completed_count)
        self._last_telemetry["task_success"] = torch.where(active, regional_success,
                                                        self._last_telemetry["task_success"])
        no_view = torch.as_tensor(planner.status == "no_valid_view", device=self.device)
        # Completion can survive Abort/Return; rejoin the part's view before holding position again.
        at_visible_view = torch.as_tensor([
            bool(goal >= 0 and observed is not None and observed[i, planner.candidate_samples[goal]]
                 and ((positions[i] - planner.viewpoints[goal]) ** 2).sum() <= GOAL_REACHED_DISTANCE_M ** 2)
            for i, goal in enumerate(planner.goal)
        ], device=self.device)
        hover = active & ((complete & at_visible_view) | no_view) & (self._phase == MissionPhase.INSPECT)
        if not self._manual_control and bool(hover.any()):
            self._apply_flight_command("hover", state, env_mask=hover)

    def _update_viewpoint_goals(self, state, aligned, terminated) -> None:
        """Advance exported goals after scoring and record their jsonl fields on every row of every flight.

        As for regional tasks, the completion step itself is still recorded in INSPECT. The 1 s cadence is the
        survey's measurement step when a survey exists. No Hover starts here: batch callers schedule it.
        """
        goals = self.viewpoint_goals
        if goals is None:
            self._last_telemetry.update(idle_viewpoint_telemetry(self.num_envs, self.device))
            return
        measured = (torch.ones_like(aligned) if self.surface_survey is None
                    else torch.as_tensor(self.surface_survey.last_measured, dtype=torch.bool, device=self.device))
        self._last_telemetry.update(goals.update(
            state.position_m, state.quaternion_xyzw, self._phase, aligned, measured, terminated,
            self.mission_cfg.standoff_m, self.step_dt))

    def _advance_task_state(
        self, position_m: torch.Tensor, linear_velocity_mps: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, MissionProgress, MissionEvaluation,
    ]:
        """Update task history and return shared geometry, progress and safety results.

        Positions/velocities are (N, 3), in metres and m/s. Progress precedes safety and maneuver completion; NBV
        updates only eligible inspection targets. Return range, speed, radial direction and corridor angle so later
        evaluation and cycle maintenance reuse this step's geometry.
        """
        cfg = self.mission_cfg
        range_m, speed_mps, radial_direction, corridor_angle_deg, radial_velocity_mps = relative_motion_geometry(
            position_m, linear_velocity_mps, cfg.approach_axis_xyz
        )

        progress = update_mission_progress(
            phase=self._phase, abort_requested=self._abort_requested,
            abort_trigger_step=self._abort_trigger_step, step_count=self.step_count,
            hold_steps=self._hold_steps, covered=self._covered, radial_direction=radial_direction,
            surface_normals=self._surface_normals, range_m=range_m, speed_mps=speed_mps, cfg=cfg,
        )
        self._phase = progress.phase
        self._abort_requested = progress.abort_requested
        self._hold_steps = progress.hold_steps
        self._covered = progress.covered
        if progress.trigger_event.any():
            self._begin_abort(progress.trigger_event, position_m, linear_velocity_mps)
            self._abort_trigger_step[progress.trigger_event] = -1

        # Evaluate safety before admitting a completed maneuver or updating inspection targets.
        evaluation = evaluate_safety_and_outcome(
            phase=self._phase, abort_requested=self._abort_requested,
            range_m=range_m, speed_mps=speed_mps, corridor_angle_deg=corridor_angle_deg,
            radial_velocity_mps=radial_velocity_mps, cfg=cfg,
        )
        self._phase = evaluation.phase
        self._apply_interactive_safety(evaluation)
        if self._recovery_state in ("retreat", "return"):
            self._advance_recovery(range_m, speed_mps, radial_direction, evaluation)
        else:
            self._advance_maneuver(position_m, range_m, radial_direction, radial_velocity_mps, evaluation)
        evaluation.phase = self._phase
        if self.segment_planner is None or not self.segment_planner.active.any():
            # Exported viewpoint rows keep their Total goal locked until the goal is released.
            exclude = None if self.viewpoint_goals is None else self.viewpoint_goals.active
            self.planner.update_locked_goal(radial_direction, self._covered, self._phase, exclude=exclude)
        return range_m, speed_mps, radial_direction, radial_velocity_mps, corridor_angle_deg, progress, evaluation

    def _apply_interactive_safety(self, evaluation: MissionEvaluation) -> None:
        """Retain violations while selectively preventing native auto-reset during interactive ownership."""
        recovering = self._recovery_state in ("retreat", "return")
        tolerant = self._interactive_recovery and (self._manual_control or recovering)
        evaluation.terminated = (evaluation.outside_range.clone() if tolerant else evaluation.terminated)
        if self._collision_detected is True and not tolerant:
            evaluation.terminated.fill_(True)
        if self._batch_collision is not None and not tolerant:
            evaluation.terminated |= self._batch_collision
        evaluation.terminated |= self._invalid_state
        if recovering:
            if bool(evaluation.terminated.any()):
                self._fail_recovery("Invalid physical state" if bool(self._invalid_state.any()) else "Outside maximum range")
            elif int(self.step_count[0]) >= self._recovery_deadline:
                self._fail_recovery("Recovery timed out")
                evaluation.terminated.fill_(True)

    def _advance_recovery(self, range_m, speed_mps, radial_direction, evaluation) -> None:
        """Require a stable safe arrival at each sphere before automatically returning and resuming inspection."""
        cfg = self.mission_cfg
        if bool((self.step_count >= self._episode_step_limit).any()):
            self._fail_recovery("Episode budget expired during recovery")
            return
        target = cfg.abort_orbit_radius_m if self._recovery_state == "retreat" else cfg.standoff_m
        stable = (abs(float(range_m[0]) - target) <= cfg.standoff_tolerance_m
                  and float(speed_mps[0]) <= cfg.settled_speed_tolerance_mps
                  and not bool(evaluation.keepout_violation[0]) and self._collision_detected is not True)
        self._recovery_hold_steps = self._recovery_hold_steps + 1 if stable else 0
        if self._recovery_hold_steps < cfg.hold_min_steps:
            return
        self._recovery_hold_steps = 0
        if self._recovery_state == "retreat":
            self._recovery_state, self._recovery_event = "return", "return"
            self._phase.fill_(int(MissionPhase.RETURN))
            self._abort_requested.fill_(False)
            self._hold_steps.zero_()
        else:
            self._recovery_state, self._recovery_event = "completed", "completed"
            self._phase.fill_(int(MissionPhase.INSPECT))
            self._abort_requested.fill_(False)
            indices = torch.arange(self.num_envs, device=self.device)
            self.planner.select_and_lock_goal(indices, radial_direction, self._covered)

    def _fail_recovery(self, reason: str) -> None:
        """Latch an unsuccessful recovery without changing the body or clearing recorded violations."""
        self._recovery_state, self._recovery_event, self._recovery_failure = "failed", "failed", reason

    def _advance_maneuver(
        self, position_m: torch.Tensor, range_m: torch.Tensor, radial_direction: torch.Tensor,
        radial_velocity_mps: torch.Tensor, evaluation: MissionEvaluation,
    ) -> None:
        """Enter orbit/inspection control after arrival, without settling the request reward yet.

        Position/unit direction are (N, 3); range and outward-positive radial speed are (N,) in metres and m/s.
        Retreat arrival fixes the orbit plane. Return arrival unlocks inspection and selects its NBV goal.
        The next controller can then accelerate tangentially; outcome settlement checks actual cruise motion.
        """
        arrived = (
            (self._phase == MissionPhase.ABORT) & evaluation.abort_success
            & ((range_m - self.mission_cfg.abort_orbit_radius_m).abs()
               <= self.mission_cfg.standoff_tolerance_m) & ~evaluation.terminated
        )
        if arrived.any():
            self._orbit_normal[arrived] = orbit_plane_normal(position_m[arrived], self._departure_tangent[arrived])
            self._phase[arrived] = int(MissionPhase.OUTER_ORBIT)
        returned = (
            (self._phase == MissionPhase.RETURN) & (self._hold_steps >= self.mission_cfg.hold_min_steps)
            & (radial_velocity_mps.abs() <= self.mission_cfg.settled_speed_tolerance_mps) & ~evaluation.terminated
        )
        if returned.any():
            indices = torch.nonzero(returned, as_tuple=False).flatten()
            self.planner.select_and_lock_goal(indices, radial_direction[indices], self._covered)
            self._phase[returned] = int(MissionPhase.INSPECT)

    def _settle_maneuver(
        self, state: TargetRelativeState, range_m: torch.Tensor, speed_mps: torch.Tensor,
        radial_velocity_mps: torch.Tensor, evaluation: MissionEvaluation, time_out: torch.Tensor,
        angular_velocity_violation: torch.Tensor,
    ) -> torch.Tensor:
        """Settle each pending request once from physical outcomes, and return the measured hover error.

        Accepted replacement commands overwrite the pending request without failure; a Continue/Abort replacing a
        pending Hover is marked by hover_superseded_event (telemetry.jsonl). Pause/Stop do not evaluate
        another step. At the step limit, success on this final safe step wins; otherwise the pending request fails.
        Collision/range termination always fails. Nonterminal violations prevent success and retain safety penalties.
        """
        cfg = self.mission_cfg
        hover_error = torch.linalg.norm(state.position_m - self._hover_position_m, dim=1)
        hovering = self._phase == MissionPhase.HOVER
        target_radius = torch.where(
            self._pending_maneuver == Maneuver.ABORT, cfg.abort_orbit_radius_m, cfg.standoff_m,
        )
        cruising = orbit_cruise_complete(
            range_m=range_m, speed_mps=speed_mps, radial_velocity_mps=radial_velocity_mps,
            target_radius_m=target_radius, cfg=cfg,
        )
        safe = ~(
            evaluation.keepout_violation | evaluation.outside_range | evaluation.corridor_violation
            | evaluation.velocity_violation | angular_velocity_violation | evaluation.terminated
        )
        reached = (
            hovering & (hover_error < HOVER_POSITION_TOLERANCE_M) & (speed_mps < cfg.settled_speed_tolerance_mps),
            (self._phase == MissionPhase.INSPECT) & cruising,
            (self._phase == MissionPhase.OUTER_ORBIT) & cruising,
            (self._phase == MissionPhase.INSPECT) & cruising,
        )
        for maneuver, candidate in enumerate(reached):
            pending = self._pending_maneuver == maneuver
            completed = pending & candidate & safe
            failed = pending & ~completed & (evaluation.terminated | time_out)
            self._maneuver_completed_events[:, maneuver] = completed
            self._maneuver_failed_events[:, maneuver] = failed
            self._pending_maneuver[completed | failed] = int(Maneuver.NONE)
        abort_completed = self._maneuver_completed_events[:, Maneuver.ABORT]
        self._abort_completed_count += abort_completed.long()
        self._abort_succeeded |= abort_completed
        return torch.where(hovering, hover_error, torch.full_like(hover_error, float("nan")))

    def _advance_propellant_ledger(self) -> None:
        """Add this control step's impulse, propellant and delta-v to the episode ledger (D.4).

        Valve model: impulse is thrust x on-time summed over valves (opposing valves both spend propellant),
        propellant = impulse / (Isp g0), matching ThrusterActuation's own fuel decrement. Ideal actuation has
        no propellant; its impulse is |applied net force| x dt. Delta-v divides each step's impulse by the mass
        at the start of that step, which integrates to the rocket equation as dt -> 0.
        """
        if not self._ledger_pending:
            return
        self._ledger_pending = False
        if self.thrusters is not None:
            impulse = (self.thrusters.on_time_s.double() * self.thrusters.thrust.double()).sum(dim=1)
            used = impulse / (self.thrusters.model["specific_impulse_s"] * STANDARD_GRAVITY_MPS2)
        else:
            force = self._applied_actions[:, :3].double() * parameter_rows(self.mission_cfg.max_thrust_n, column=True)
            impulse = torch.linalg.norm(force, dim=1) * self.step_dt
            used = torch.zeros_like(impulse)
        mass_kg = self.mission_cfg.mass_kg - self._propellant_used_kg
        self._delta_v_used_mps += impulse / mass_kg
        self._thruster_impulse_ns += impulse
        self._propellant_used_kg += used

    # ====================================================================================================
    # RELATIVE MOTION ABOUT THE TARGET (E.1)
    # ====================================================================================================
    def hill_rotation(self) -> torch.Tensor:
        """Return the (3, 3) world-to-Hill rotation: rows are radial, along-track and cross-track in world axes."""
        radial = torch.tensor(self.mission_cfg.hill_radial_axis_xyz, dtype=torch.float64, device=self.device)
        along = torch.tensor(self.mission_cfg.hill_along_track_axis_xyz, dtype=torch.float64, device=self.device)
        return torch.stack((radial, along, torch.linalg.cross(radial, along)))

    def relative_motion_acceleration(self, state: TargetRelativeState) -> torch.Tensor:
        """Return world-axis CW acceleration (N, 3) in m/s^2 for target-relative state; zero when disabled.

        Hill frame: x'' = 3n^2 x + 2n y', y'' = -2n x', z'' = -n^2 z (the same terms as
        relative_dynamics.cw_acceleration, which the offline RK4 reference integrates).
        """
        position = torch.as_tensor(state.position_m, device=self.device)
        if self.mission_cfg.relative_motion_model == "none":
            return torch.zeros_like(position, dtype=torch.float32)
        rotation = self.hill_rotation()
        p = position.double() @ rotation.T
        v = torch.as_tensor(state.linear_velocity_mps, device=self.device).double() @ rotation.T
        n = self.mission_cfg.cw_mean_motion_radps
        hill = torch.stack((3 * n * n * p[:, 0] + 2 * n * v[:, 1], -2 * n * v[:, 0], -n * n * p[:, 2]), dim=1)
        return (hill @ rotation).to(position.dtype if position.is_floating_point() else torch.float32)

    def relative_motion_force(self, state: TargetRelativeState) -> torch.Tensor:
        """Return the world-axis force (N, 3) in N that produces the CW acceleration on the wet vehicle mass."""
        return self.relative_motion_acceleration(state) * self.mission_cfg.mass_kg

    def _check_propellant_reserve(self, state: TargetRelativeState) -> None:
        """Start the abort retreat once the valve tank falls to the reserve; latch the rule for the episode.

        Onboard and immediate (no comms delay). Vehicles already retreating or holding keep their maneuver; the
        latch still blocks a later return and ends the run on reaching the holding orbit.
        """
        self._propellant_reserve_event = torch.zeros_like(self._propellant_reserve)
        fraction = self.mission_cfg.propellant_reserve_fraction
        if self.thrusters is None or fraction <= 0:
            return
        reserve_kg = fraction * self.thrusters.model["propellant_kg"]
        triggered = (self.thrusters.fuel_kg <= reserve_kg) & ~self._propellant_reserve
        if not bool(triggered.any()):
            return
        self._propellant_reserve |= triggered
        self._propellant_reserve_event = triggered
        retreating = (self._phase == MissionPhase.ABORT) | (self._phase == MissionPhase.OUTER_ORBIT)
        start = triggered & ~retreating
        if bool(start.any()):
            self._begin_abort(start, state.position_m, state.linear_velocity_mps)

    def _ledger_telemetry(self) -> dict[str, torch.Tensor]:
        """Cumulative ledger values for the step snapshot; propellant fields are NaN without a valve model."""
        modelled = self.thrusters is not None
        nan = torch.full_like(self._propellant_used_kg, float("nan"))
        return {
            "thruster_impulse_ns": self._thruster_impulse_ns.clone(),
            "propellant_used_kg": self._propellant_used_kg.clone() if modelled else nan,
            "propellant_remaining_kg": self.thrusters.fuel_kg.clone() if modelled else nan.clone(),
            "delta_v_used_mps": self._delta_v_used_mps.clone(),
            "propellant_exhausted": (self.thrusters.exhausted.clone() if modelled
                                     else torch.zeros_like(self._propellant_used_kg, dtype=torch.bool)),
        }

    def _calculate_step_metrics(
        self, state: TargetRelativeState, range_m: torch.Tensor, speed_mps: torch.Tensor,
        radial_velocity_mps: torch.Tensor, progress: MissionProgress, evaluation: MissionEvaluation,
        time_out: torch.Tensor, maneuver_step: torch.Tensor,
    ) -> dict[str, Any]:
        """Measure effort/pointing, settle request outcomes, then calculate reward and termination codes."""
        cfg = self.mission_cfg
        translation_effort_ns, attitude_effort_nms = applied_action_effort(
            self._applied_actions, parameter_rows(cfg.max_thrust_n, column=True),
            parameter_rows(cfg.max_torque_nm, column=True), self.step_dt
        )
        angular_speed_radps = torch.linalg.norm(state.angular_velocity_radps, dim=1)
        angular_velocity_violation = angular_speed_radps > cfg.angular_velocity_limit_radps
        _, camera_pointing_error_deg, camera_aligned = self.compute_camera_pointing(state)
        standoff_error_m = torch.abs(range_m - cfg.standoff_m)
        hover_position_error_m = self._settle_maneuver(
            state, range_m, speed_mps, radial_velocity_mps, evaluation, time_out, angular_velocity_violation,
        )
        maneuver_reward = compute_maneuver_reward(
            self._maneuver_completed_events, self._maneuver_failed_events, cfg.reward_weights,
        )
        reward = compute_reward(
            gained_patches=progress.gained_patches, standoff_error_m=standoff_error_m,
            translation_effort_ns=translation_effort_ns, evaluation=evaluation,
            inspection_started=self._inspection_started,
            weights=cfg.reward_weights, attitude_effort_nms=attitude_effort_nms,
            maneuver_step=maneuver_step, maneuver_reward=maneuver_reward,
            angular_velocity_violation=angular_velocity_violation,
        )
        termination = compute_termination_codes(self.step_count, evaluation, time_out)
        safe_stop = self._propellant_reserve_stop & ~evaluation.keepout_violation & ~evaluation.outside_range
        termination[safe_stop] = int(TerminationCode.PROPELLANT_RESERVE)
        if self._interactive_recovery and (self._manual_control or self._recovery_state in ("retreat", "return")):
            termination[evaluation.keepout_violation & ~evaluation.terminated & ~time_out] = int(TerminationCode.NONE)
        if self._collision_detected is True:
            termination[evaluation.terminated] = int(TerminationCode.COLLISION)
        if self._batch_collision is not None:
            termination[self._batch_collision & evaluation.terminated] = int(TerminationCode.COLLISION)
        if self._recovery_state == "failed":
            termination[evaluation.terminated | time_out] = int(TerminationCode.RECOVERY_FAILED)
        termination[self._invalid_state] = int(TerminationCode.INVALID_STATE)
        return {
            "standoff_error_m": standoff_error_m,
            "angular_speed_radps": angular_speed_radps,
            "angular_velocity_violation": angular_velocity_violation,
            "camera_pointing_error_deg": camera_pointing_error_deg,
            "camera_aligned": camera_aligned,
            "new_coverage": progress.gained_patches.float() / float(cfg.coverage_patches),
            "translation_effort_ns": translation_effort_ns,
            "attitude_effort_nms": attitude_effort_nms,
            "reward": reward,
            "maneuver_reward": maneuver_reward,
            "hover_position_error_m": hover_position_error_m,
            "termination_code": termination,
        }

    def _build_step_telemetry(
        self, *, state: TargetRelativeState, range_m: torch.Tensor, speed_mps: torch.Tensor,
        corridor_angle_deg: torch.Tensor, progress: MissionProgress, evaluation: MissionEvaluation,
        time_out: torch.Tensor, metrics: dict[str, Any], unique_coverage_fraction: torch.Tensor,
        cycle_completed: torch.Tensor,
    ) -> dict[str, Any]:
        """Build the complete step snapshot without changing history or evaluating more rules.

        Read maneuver fields from persistent state, not intermediate arrival candidates. Copy event and cycle fields
        before their post-recording reset; supplied coverage fractions and completion masks are already computed.
        """
        return {
            **build_telemetry(
                **metrics,
                episode_id=self._episode_id.clone(),
                seed=self._episode_seed.clone(),
                step=self.step_count.clone(),
                dt_s=torch.full_like(self.step_count, self.step_dt, dtype=torch.float32),
                phase_id=self._phase.clone(),
                position_m=state.position_m.clone(),
                quaternion_xyzw=state.quaternion_xyzw.clone(),
                linear_velocity_mps=state.linear_velocity_mps.clone(),
                angular_velocity_radps=state.angular_velocity_radps.clone(),
                commanded_action=self._commanded_actions.clone(),
                applied_action=self._applied_actions.clone(),
                range_m=range_m.clone(),
                speed_mps=speed_mps.clone(),
                navigation_goal_index=self.planner.goal_index.clone(),
                nbv_goal_reached_event=self.planner.goal_reached_event.clone(),
                corridor_angle_deg=corridor_angle_deg.clone(),
                corridor_violation=evaluation.corridor_violation.clone(),
                keepout_violation=evaluation.keepout_violation.clone(),
                velocity_violation=evaluation.velocity_violation.clone(),
                abort_requested=self._abort_requested.clone(),
                abort_trigger_event=self._abort_event.clone(),
                abort_success=self._abort_succeeded.clone(),
                coverage_fraction=progress.coverage_fraction.clone(),
                task_success=evaluation.task_success.clone(),
                outside_range=evaluation.outside_range.clone(),
                time_out=time_out.clone(),
            ),
            "cycle_id": self._cycle_id.clone(),
            "inspection_target": self.mission_cfg.inspection_target,
            "completed_cycles": (self._cycle_id - 1 + cycle_completed.long()),
            "cycle_completed": cycle_completed.clone(),
            "unique_coverage_fraction": unique_coverage_fraction,
            "abort_id": self._abort_id.clone(),
            "return_trigger_event": self._return_event.clone(),
            **{
                f"{prefix}_{outcome}_event": events[:, index].clone()
                for index, prefix in enumerate(MANEUVER_EVENT_PREFIXES)
                for outcome, events in (
                    ("completed", self._maneuver_completed_events), ("failed", self._maneuver_failed_events),
                )
            },
            "maneuver_reward": metrics["maneuver_reward"],
            "hover_position_error_m": metrics["hover_position_error_m"],
            "coverage_target": torch.full_like(range_m, self.mission_cfg.coverage_target),
            **self.recovery_status(), "safety_failed": self._had_violation.clone(),
            "manual_steps": self._manual_steps.clone(),
            "automatic_steps": self.step_count - self._manual_steps,
            **self._ledger_telemetry(),
            "propellant_reserve_active": self._propellant_reserve.clone(),
            "propellant_reserve_event": self._propellant_reserve_event.clone(),
            **self._close_up_telemetry(),
            "hover_superseded_event": self._hover_superseded_event.clone(),
            "hover_superseded_command": self._hover_superseded_command.clone(),
            **self._safety_filter_telemetry(),
        }

    def _safety_filter_telemetry(self) -> dict[str, torch.Tensor]:
        """This step's filter record for telemetry.jsonl; empty while the filter is off, so default records keep
        their fields. Before the first filtered command every row reads inactive with no barrier values."""
        if self.safety_filter is None:
            return {}
        last = self.safety_filter.last
        if last is None:
            zeros = torch.zeros(self.num_envs, device=self.device)
            return {name: (zeros.bool() if name == "safety_filter_active" else
                           zeros.long() if name == "safety_filter_constraints" else
                           torch.full_like(zeros, float("nan")) if name.endswith("_barrier") else zeros.clone())
                    for name in SAFETY_FILTER_STEP_FIELDS}
        return {name: value.clone() for name, value in last.items()}

    def _update_coverage_cycles(
        self, radial_direction: torch.Tensor, cycle_completed: torch.Tensor,
    ) -> None:
        """Start new coverage cycles only after the completed-cycle snapshot has been assembled.

        radial_direction (N, 3) is this step's unit direction; cycle_completed is boolean (N,). Clear only completed
        cycles and select their next goals. Cumulative coverage, motion, actuator delay and episode clocks survive.
        This method mutates cycle state, never the recorded telemetry.
        """
        if torch.any(cycle_completed):
            completed_env_ids = torch.nonzero(cycle_completed, as_tuple=False).flatten()
            self._covered[completed_env_ids] = False
            self._cycle_id[completed_env_ids] += 1
            self.planner.select_and_lock_goal(completed_env_ids, radial_direction[completed_env_ids], self._covered)

    # ====================================================================================================
    # ABORT SCHEDULING AND RESULT ACCESS
    # ====================================================================================================
    def set_abort_trigger_step(self, step: int) -> None:
        """Set the episode-local abort trigger for all environments; a negative step disables the trigger."""
        self._abort_trigger_step.fill_(int(step))

    def set_episode_step_limit(self, steps: int | torch.Tensor, *, active_mask=None) -> None:
        """Set scalar or per-row deadlines; inactive rows retain their terminal deadline.

        Tensor validation stays on device so batch scheduling does not synchronize every control step.
        Reset restores the configured ordinary flight limit for the addressed rows.
        """
        if not torch.is_tensor(steps):
            if type(steps) is not int or not 1 <= steps <= MAX_EPISODE_STEPS:
                raise ValueError(f"Episode deadline must be an integer in [1, {MAX_EPISODE_STEPS}]")
            if active_mask is not None:
                raise ValueError("An active mask requires per-row tensor deadlines")
            if torch.any(self.step_count >= steps):
                raise ValueError("Episode deadline must be after the current control step")
            self._episode_step_limit.fill_(steps)
            return
        if (steps.shape != self.step_count.shape or steps.device != self.step_count.device
                or steps.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Per-row deadlines require an integer tensor on the task device with shape (N,)")
        active = torch.ones_like(self.step_count, dtype=torch.bool) if active_mask is None else active_mask
        if (not torch.is_tensor(active) or active.shape != steps.shape or active.device != steps.device
                or active.dtype != torch.bool):
            raise ValueError("Deadline active mask must be a boolean tensor on the task device with shape (N,)")
        valid = ((steps >= 1) & (steps <= MAX_EPISODE_STEPS) & (steps > self.step_count)) | ~active
        torch._assert_async(valid.all(), "Active episode deadlines must be bounded and after the current step")
        self._episode_step_limit.copy_(torch.where(active, steps, self._episode_step_limit))

    def compensate_manual_step(self) -> None:
        """Reserve one manual physics step without consuming the automatic flight budget.

        The real step/time counters and all safety terminations remain unchanged. Episode reset restores
        the original automatic deadline; only the interactive loop calls this before a manual action.
        """
        self._episode_step_limit.add_(1)
        self._manual_steps.add_(1)

    def finish_inspection_tasks(self, reason: str) -> None:
        """Close unfinished region visits and retain their history across native automatic reset."""
        if self.segment_planner is None or self._terminal_inspection_history is not None:
            return
        self.segment_planner.deactivate(0, step=int(self.step_count[0]), reason=reason)
        self._terminal_inspection_history = self.segment_planner.history(0)
        terminal = self.segment_planner.telemetry(self.regional.observer.covered, self.step_count.cpu().numpy())
        # Keep the mode that executed this final row; only its terminal statuses change.
        for key in ("inspection_task_status", "region_visit_status"):
            if key in self._last_telemetry:
                self._last_telemetry[key] = terminal[key]

    def get_inspection_history(self) -> list[dict[str, Any]]:
        """Return this episode's visit ledger, including after the engine has reset its live planner."""
        if self._terminal_inspection_history is not None:
            from copy import deepcopy
            return deepcopy(self._terminal_inspection_history)
        return self.segment_planner.history(0) if self.segment_planner is not None else []

    def get_last_telemetry(self) -> dict[str, Any]:
        """Return a copied terminal snapshot once, otherwise a copy of the latest evaluated control step."""
        source = self._terminal_telemetry if self._terminal_telemetry is not None else self._last_telemetry
        result = {key: value.clone() if hasattr(value, "clone") else value for key, value in source.items()}
        self._terminal_telemetry = None
        return result
