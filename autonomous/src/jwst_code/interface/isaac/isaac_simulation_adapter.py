"""Connect task, policy, recording and capture to an already running Isaac application.

The launcher owns application startup/shutdown. Live and headless workers use run_inspection() for
episode/step order and the core environment for all flight decisions.
Callbacks capture images before actions and link them to the resulting telemetry after each step.
This synchronous execution path owns resource cleanup on completion, failure or cancellation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

from autonomous.environment.inspection_environment import run_inspection
from autonomous.evaluation.recorder import FlightRunRecorder
from interface.policy_registry import load_policy_module
from interface.dashboard.dashboard_flights import FlightControl
from interface.isaac.isaac_camera_display import (
    capture_viewport_frame, select_overview_camera, warmup_overview_steps,
)


# ========================================================================================================
# INPUT VALIDATION BEFORE APPLICATION STARTUP
# ========================================================================================================
def prepare_run_arguments(args: argparse.Namespace) -> dict | None:
    """Resolve shared CLI/JSON settings and validate the selected policy once before acquiring Isaac.

    The standalone launcher prepares inputs before starting Isaac and passes this result to the runtime.
    Other callers must also prepare inputs explicitly before execution.
    Each integration delegates model-file checks to its core controller.
    """
    from interface.dashboard.dashboard_config import apply_to_args

    run_config = apply_to_args(args)
    policy = load_policy_module(args.controller, "isaac")
    args.checkpoint = policy.resolve_checkpoint(args.checkpoint)
    from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
    from autonomous.behavior_cloning.flight_cases import load_experiment

    args.experiment_plan = load_experiment(args.flight_experiment) if getattr(args, "flight_experiment", "") else None
    if args.experiment_plan is not None:
        args.episodes = len(args.experiment_plan["scenarios"])
        args.abort_every = 0
        cases = args.experiment_plan["scenarios"]
        for case in cases:
            budget = case.get("base_steps", case.get("episode_steps", args.max_steps))
            if budget != args.max_steps:
                raise ValueError("Flight plans must use one matching native run base/fixed step budget")
    limits_path = getattr(args, "acceptance_limits", "")
    supplied_limits = json.loads(Path(limits_path).read_text(encoding="utf-8")) if limits_path else {}
    if not isinstance(supplied_limits, dict) or set(supplied_limits) - set(asdict(AcceptanceLimits())):
        raise ValueError("Unknown flight acceptance limits")
    args.assessment_limits = asdict(AcceptanceLimits(**supplied_limits))
    if getattr(args, "bc_dataset_dir", ""):
        if args.controller != "scripted" or args.observation_source != "truth":
            raise ValueError("BC demonstrations require the Scripted teacher with truth observations")
        if Path(args.bc_dataset_dir).expanduser().exists():
            raise ValueError("BC dataset directory must be new")
        if not 1 <= args.bc_history_steps <= 32:
            raise ValueError("BC history length must be in [1, 32]")
    return run_config


# ========================================================================================================
# SHARED RUN: ASSEMBLY, EPISODE CALLBACKS AND RESOURCE CLEANUP
# ========================================================================================================
def run_isaac_simulation(args: argparse.Namespace, *, run_config: dict | None) -> dict[str, Any]:
    """Assemble components, bind synchronous callbacks to the core loop and return the recorded result.

    Inputs come from prepare_run_arguments() before app startup. Capture completes before each selected action;
    failures or cancellation propagate through the same record finalization and resource cleanup path.
    """
    from interface.isaac.isaac_physx_bridge import IsaacInspectionEnv

    cfg = _build_environment_config(args, run_config)
    control = group2_capture = recorder = solar_view = demonstrations = None
    dataset_status = "failed"
    environment = IsaacInspectionEnv(cfg=cfg)
    try:
        # Protect all setup after native environment creation, including metadata and output directories.
        args.scene_metadata = environment.get_scene_metadata()
        args.runtime_metadata = {
            **getattr(args, "runtime_metadata", {}),
            "controller": args.controller, "observation_source": args.observation_source,
            "display_speed": args.display_speed, "render_interval_physics_steps": cfg.sim.render_interval,
            "coverage_patches": environment.mission_cfg.coverage_patches,
            "view_candidates": environment.mission_cfg.view_candidates,
            "camera_pointing_target": "visual_target_center_m",
            "camera_alignment_tolerance_deg": environment.mission_cfg.camera_alignment_tolerance_deg,
        }
        _configure_output_paths(args)
        control = FlightControl(args.out_dir)
        policy = load_policy_module(args.controller, "isaac")
        controller, policy_metadata = policy.create_controller(environment, args)
        args.runtime_metadata.update(policy_metadata)
        from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, FlightAssessment, aggregate_assessments
        from autonomous.behavior_cloning.flight_cases import ScenarioScheduler

        plan = getattr(args, "experiment_plan", None)
        limits = AcceptanceLimits(**getattr(args, "assessment_limits", {}))
        scenario_scheduler = ScenarioScheduler(plan, limits) if plan is not None else None
        assess = plan is not None or bool(getattr(args, "bc_dataset_dir", ""))
        assessments, assessment = [], None
        if assess:
            args.runtime_metadata["flight_experiment"] = plan
            args.runtime_metadata["acceptance_limits"] = asdict(limits)
        if hasattr(controller, "policy_cfg"):
            args.runtime_metadata["effective_scripted_parameters"] = asdict(controller.policy_cfg)

        # Display owns camera/frame synchronization; this adapter publishes readiness and pause hooks.
        viewport = select_overview_camera(args.scene_metadata)
        solar_scene = _create_solar_scene(args.scene_metadata)
        if solar_scene is not None:
            args.runtime_metadata["solar_system"] = solar_scene.metadata()
            if viewport is not None:
                from interface.isaac.isaac_solar_overview import SolarOverview

                solar_view = SolarOverview(viewport, solar_scene, args.scene_metadata)
        if viewport is not None:
            from interface.isaac.isaac_camera_display import live_pause

            control.pause_context = lambda: live_pause(
                viewport, environment.get_capture_snapshot,
            )
        args.runtime_metadata.update(
            viewport_ready=False, viewport_state="warming_up" if viewport is not None else "unavailable",
        )
        group2_capture = _create_group2_capture(environment, args, run_config)
        recorder = FlightRunRecorder(args, environment.mission_cfg)
        if getattr(args, "bc_dataset_dir", ""):
            from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter

            demonstrations = DemonstrationWriter(
                args.bc_dataset_dir, environment.mission_cfg, controller.policy_cfg,
                history_steps=args.bc_history_steps,
                admission_policy=("safe_demonstrations" if plan and all(s.get("collection")
                                  for s in plan["scenarios"]) else "flight_qualification"),
                provenance={"run_id": args.run_id, "scene": args.scene_metadata,
                            "experiment": plan, "run_config": run_config, "acceptance_limits": asdict(limits),
                            "source_sha256": recorder.metadata["source_sha256"], "runtime": args.runtime_metadata},
            )

        # Callbacks share only the current capture and one-shot diagnostic flag, not policy/task state.
        captured_frame = None
        diagnostic_saved = False
        recovery = None

        def on_episode_start(episode, seed):
            """Reset background time, warm up the first overview and start capture; return False on warm-up stop."""
            nonlocal assessment, recovery
            if solar_scene is not None:
                solar_scene.update(0.0)
            if episode == 1 and viewport is not None:
                ready = _warmup_overview(viewport, environment, recorder, control)
                if not ready:
                    return False
            if assess:
                assessment = FlightAssessment(limits, mission=cfg.mission)
            if demonstrations is not None:
                demonstrations.begin_episode(episode, seed)
                from autonomous.behavior_cloning.p2_collect_demonstrations import RecoveryPerturbation

                scenario = plan["scenarios"][episode - 1] if plan else {"seed": seed}
                recovery = RecoveryPerturbation(environment.mission_cfg, scenario)
            if group2_capture is not None:
                group2_capture.begin_episode(episode=episode, seed=seed)
            print(f"ISAAC reset episode={episode}/{args.episodes} seed={seed}", flush=True)
            return True

        def on_step_start(episode, seed, step):
            """Capture a pre-action truth-state image at the configured cadence and retain its returned frame."""
            nonlocal captured_frame
            captured_frame = None
            if group2_capture is not None and step % args.group2_capture_every == 0:
                captured_frame = group2_capture.capture(
                    episode=episode, seed=seed, step=step, dt_s=environment.step_dt,
                    true_state=environment.get_true_state(), phase=environment.flight_state()["phase"],
                )

        def on_step_end(step, action, row):
            """Assess completed physics, commit its demonstration and link any pre-action image to telemetry."""
            nonlocal diagnostic_saved
            if assessment is not None:
                assessment.append(row)
            if demonstrations is not None:
                demonstrations.after_step(step)
                recovery.after_step()
            if solar_scene is not None:
                solar_scene.update(step * environment.step_dt)
            if args.capture_frame and not diagnostic_saved and step >= 10:
                capture_viewport_frame(viewport, args.capture_frame)
                diagnostic_saved = True
            if captured_frame is not None:
                action_values = action.detach().cpu().tolist()
                group2_capture.record_transition(captured_frame, action=action_values, telemetry=row)

        def on_episode_end(completed):
            """Assess the episode, qualify its demonstration and finalize its optional image archive."""
            if assessment is not None:
                assessed = assessment.finish(
                    completed=completed, scenario=scenario_scheduler.current if scenario_scheduler else None,
                    schedule=scenario_scheduler.results[-1] if scenario_scheduler else None,
                )
                if scenario_scheduler and scenario_scheduler.current.get("collection"):
                    from autonomous.behavior_cloning.p2_collect_demonstrations import assess_demonstration

                    assessed["demonstration"] = assess_demonstration(assessed, scenario_scheduler.current, limits)
                assessments.append(assessed)
                if demonstrations is not None:
                    assessed["recovery_perturbation"] = recovery.summary()
                    demonstrations.end_episode(completed=completed, assessment=assessed)
            if group2_capture is not None:
                group2_capture.end_episode(completed=completed)

        # Core code retains reset, policy, physics, telemetry and stop ordering for all policies and launch modes.
        result = run_inspection(
            args, environment, controller, recorder, control=control,
            on_episode_start=on_episode_start, on_step_start=on_step_start,
            on_step_end=on_step_end, on_episode_end=on_episode_end,
            on_action=demonstrations.before_action if demonstrations is not None else None,
            scenario_scheduler=scenario_scheduler,
            action_transform=(lambda *values: recovery.apply(*values)) if demonstrations is not None else None,
        )
        dataset_status = getattr(recorder, "state", "completed")
        if assess:
            report = {"schema": "jwst-flight-assessment-v1", "plan": plan, "limits": asdict(limits),
                      "mission": asdict(environment.mission_cfg), "episodes": assessments,
                      "controller_parameters": (asdict(controller.policy_cfg)
                                                if hasattr(controller, "policy_cfg") else None),
                      "scenarios": scenario_scheduler.results if scenario_scheduler else [],
                      "aggregate": aggregate_assessments(assessments) if assessments else None}
            path = Path(args.out_dir) / "flight_assessment.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            result["flight_assessment"] = str(path)
        return result
    except BaseException as exc:
        dataset_status = "failed"
        if recorder is not None and not recorder.closed:
            recorder.finish(state="failed", error=str(exc))
        raise
    finally:
        # Release control, capture and overview before the environment; a failed close must not skip later resources.
        try:
            try:
                if demonstrations is not None:
                    demonstrations.close(status=dataset_status)
            finally:
                if control is not None:
                    control.close()
        finally:
            try:
                if group2_capture is not None:
                    group2_capture.close()
            finally:
                try:
                    if solar_view is not None:
                        solar_view.close()
                finally:
                    environment.close()


# ========================================================================================================
# OUTPUT LOCATIONS
# ========================================================================================================
def _configure_output_paths(args: argparse.Namespace) -> None:
    """Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths."""
    if not getattr(args, "run_id", ""):
        from datetime import datetime, timezone
        import uuid

        args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        args.out_dir = str(Path(args.out_dir) / args.run_id / "metrics")
    output_dir = Path(args.out_dir).expanduser().resolve()
    if not args.group2_storage_root:
        run_dir = output_dir.parent if output_dir.name == "metrics" else output_dir
        args.group2_storage_root = str(run_dir / "group2_capture")
        args.group2_retention_root = args.group2_retention_root or str(run_dir.parent)


# ========================================================================================================
# ENVIRONMENT CONFIGURATION AND OPTIONAL COMPONENTS
# ========================================================================================================
def _create_solar_scene(scene_metadata):
    """Attach orbital presentation only when the selected Group 1 composition declares its data file."""
    if scene_metadata.get("scene_source") != "group1" or scene_metadata["group1_scene_mode"] != "solar":
        return None
    import omni.usd
    from interface.group1.group1_solar_system import SolarSystemScene

    stage = omni.usd.get_context().get_stage()
    mount = scene_metadata["overview_camera_prim"].rsplit("/", 1)[0]
    background_path = mount + "/SpaceBackground"
    background = stage.GetPrimAtPath(background_path)
    if not background or not background.GetAttribute("background:dataFile"):
        return None
    return SolarSystemScene(stage, background_path, target_center_m=scene_metadata["visual_target_center_m"])


def relative_motion_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Translate the E.1 launcher options into mission fields; omitted options keep the config defaults."""
    model = getattr(args, "relative_motion", "none") or "none"
    rate = getattr(args, "cw_mean_motion_radps", None)
    period = getattr(args, "cw_orbit_period_s", None)
    if period is not None:
        from autonomous.environment.relative_dynamics import mean_motion_from_period

        rate = mean_motion_from_period(period)
    if model == "none" and rate is not None:
        raise ValueError("A CW mean motion or period needs --relative-motion cw")
    settings: dict[str, Any] = {"relative_motion_model": model}
    if rate is not None:
        settings["cw_mean_motion_radps"] = float(rate)
    for option, field in (("hill_radial_axis", "hill_radial_axis_xyz"),
                          ("hill_along_track_axis", "hill_along_track_axis_xyz")):
        axis = getattr(args, option, None)
        if axis is not None:
            settings[field] = tuple(float(value) for value in axis)
    return settings


def _build_environment_config(args: argparse.Namespace, run_config):
    """Build one Isaac environment configuration from resolved options without creating the environment.

    Core configuration defines task timing/rules; display_speed changes only the render interval.
    Import native configuration only after the caller has started Isaac.
    """
    from interface.dashboard.dashboard_config import mission_config
    from interface.isaac.isaac_physx_bridge import IsaacInspectionEnvCfg

    cfg = IsaacInspectionEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.sim.render_interval = cfg.decimation * args.display_speed
    cfg.seed = args.seed
    cfg.scene_source = args.scene_source
    cfg.group1_scene_mode = args.group1_scene_mode
    cfg.mission = replace(cfg.mission, episode_length_steps=args.max_steps)
    # Comms delays (D.3) live in the mission config, so the run manifest records them with the other settings.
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
    cfg.episode_length_s = args.max_steps * cfg.mission.dt_s
    cfg.scene_usd_path = str(Path(args.scene_usd).expanduser().resolve())
    cfg.group1_scene_usd_path = str(Path(args.group1_scene_usd).expanduser().resolve()) if args.group1_scene_usd else ""
    cfg.target_usd_path = str(Path(args.target_usd).expanduser().resolve()) if args.target_usd else ""
    if cfg.scene_source == "group1" and cfg.target_usd_path:
        raise ValueError("--target-usd is only valid with --scene-source=simple")
    return cfg


def _create_group2_capture(environment, args: argparse.Namespace, run_config):
    """Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None.

    Group2Capture owns the camera, Factory and image storage. Close it if metadata setup fails before
    returning ownership to the shared run's cleanup block. No observation or flight decision is changed here.
    """
    if not args.group2_factory_root:
        return None
    from interface.group2.group2_capture import Group2Capture

    storage_options = {}
    if run_config and not getattr(args, "legacy_capture_storage", False):
        storage_options = {
            "cadence_steps": args.group2_capture_every, "archive_enabled": run_config["capture"]["archive"],
        }
    capture = Group2Capture(
        factory_root=args.group2_factory_root, out_dir=args.out_dir,
        scene_metadata=args.scene_metadata, snapshot=environment.get_capture_snapshot,
        resolution=args.group2_resolution, pt_spp=args.group2_pt_spp,
        storage_root=args.group2_storage_root, save_mode=args.group2_save_mode,
        retention_root=args.group2_retention_root, keep_episodes=args.group2_keep_episodes,
        **storage_options,
    )
    try:
        args.runtime_metadata["group2_capture"] = {
            "output": str(capture.output), "every_steps": args.group2_capture_every,
            "resolution": list(args.group2_resolution), "pt_spp_requested": args.group2_pt_spp,
            "state_source": "truth", "model_inference": False,
            "backend": "independent_viewport_capture",
            "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
            "flight_guides_in_rgb": False,
            "image_storage_root": str(capture.storage.root),
            "image_retention_root": args.group2_retention_root or None,
            "save_mode": args.group2_save_mode, "keep_episodes_per_mode": args.group2_keep_episodes,
        }
    except BaseException:
        capture.close()
        raise
    return capture


# ========================================================================================================
# OVERVIEW WARM-UP AND RECORDED READINESS
# ========================================================================================================
def _warmup_overview(viewport, environment, recorder, control):
    """Drive overview frame waits with Kit updates; record readiness/error and return False on stop."""
    if viewport is None:
        return True
    import omni.kit.app
    from interface.isaac.isaac_camera_display import drive_updates

    recorder.update_runtime(viewport_ready=False, viewport_state="warming_up")
    try:
        warmup_steps = warmup_overview_steps(
            viewport, environment.get_capture_snapshot, keep_waiting=lambda: control.command() != "stop",
        )
        ready = drive_updates(warmup_steps, omni.kit.app.get_app().update)
        if not ready:
            recorder.update_runtime(viewport_ready=False, viewport_state="stopped")
            return False
        recorder.update_runtime(viewport_ready=True, viewport_state="ready")
        print(f"VIEWPORT READY camera={viewport.camera_path} rendered_frames=2", flush=True)
        return True
    except Exception as exc:
        recorder.update_runtime(viewport_ready=False, viewport_state="error", viewport_error=str(exc))
        raise
