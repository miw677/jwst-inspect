"""Connect task, policy, recording and capture to an already running Isaac application.

The launcher owns application startup/shutdown. Live and headless workers use run_inspection() for
episode/step order and the core environment for all flight decisions.
Callbacks capture images before actions and link them to the resulting telemetry after each step.
This synchronous execution path owns resource cleanup on completion, failure or cancellation.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import os
from pathlib import Path
import time
from typing import Any

from autonomous.environment.flight_loop import run_inspection
from autonomous.evaluation.recorder import FlightRunRecorder
from interface.policy_registry import load_policy_module
from interface.flight_control import FlightControl
from interface.task_storage import group2_run_paths
from interface.isaac.isaac_learning import FlightLearningHooks, prepare_learning_arguments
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
    from interface.run_config import apply_to_args

    run_config = apply_to_args(args)
    policy = load_policy_module(args.controller, "isaac")
    args.checkpoint = policy.resolve_checkpoint(args.checkpoint)
    prepare_learning_arguments(args, run_config)
    return run_config


# ========================================================================================================
# SHARED RUN: ASSEMBLY, EPISODE CALLBACKS AND RESOURCE CLEANUP
# ========================================================================================================
def run_isaac_simulation(args: argparse.Namespace, *, run_config: dict | None, session=None) -> dict[str, Any]:
    """Assemble one native flight, run the shared loop and finalize it on completion, failure or cancellation.

    Inputs come from prepare_run_arguments() before app startup. Per-flight resources and callbacks belong
    to _IsaacFlightRun; the core loop still owns reset, command, action, physics and telemetry order.
    """
    from interface.isaac.isaac_physx_bridge import IsaacInspectionEnv, build_environment_config

    cfg = build_environment_config(args, run_config)
    flight = _IsaacFlightRun(args, run_config, cfg, session)
    flight.environment = IsaacInspectionEnv(cfg=cfg)
    try:
        flight.prepare()
        learning = flight.learning
        result = run_inspection(
            args, flight.environment, flight.controller, flight.recorder, control=flight.control,
            on_episode_start=flight.on_episode_start, on_step_start=flight.on_step_start,
            on_step_end=flight.on_step_end, on_episode_end=flight.on_episode_end,
            on_action=learning.record_action if learning.demonstrations is not None else None,
            scenario_scheduler=learning.scenario_scheduler,
            action_transform=(learning.transform_action if learning.demonstrations is not None
                              and learning.dagger_teacher is None else None),
            manual_controller=flight.manual_controller, lighting=flight.lighting,
            on_transition_start=flight.on_transition_start if flight.handoff is not None else None,
            on_episode_recorded=flight.on_episode_recorded if flight.case_publisher is not None else None,
        )
        flight.dataset_status = getattr(flight.recorder, "state", "completed")
        learning.write_assessment(result, flight.controller, flight.environment.mission_cfg)
        return result
    except BaseException as exc:
        flight.record_failure(exc)
        raise
    finally:
        flight.close()


class _IsaacFlightRun:
    """Own one flight's native resources and callbacks without duplicating policy or task state."""

    def __init__(self, args, run_config, cfg, session):
        """Initialize ownership before native creation so any partially prepared flight can be closed."""
        self.args, self.run_config, self.cfg, self.session = args, run_config, cfg, session
        self.environment = self.controller = self.control = self.recorder = self.learning = None
        self.group2_capture = self.manual_controller = self.lighting = self.flight_panel = None
        self.solar_scene = self.solar_view = self.solar_log = self.solar_writer = self.viewport = None
        self.handoff = self.captured_frame = None
        self.case_publisher = self.region_flow = self.source_export = None
        self.perception_gate = self.gated_controller = None
        self.episode_id = None
        self.automatic_capture = self.photo_available = self.diagnostic_saved = False
        self.dataset_status, self.dataset_error = "failed", ""

    def prepare(self):
        """Build metadata, controls, policy, display and writers in their existing native startup order."""
        # Protect all setup after native environment creation, including metadata and output directories.
        self.args.scene_metadata = self.environment.get_scene_metadata()
        self.args.runtime_metadata = {
            **getattr(self.args, "runtime_metadata", {}),
            "controller": self.args.controller, "observation_source": self.args.observation_source,
            "simulation_device": str(self.environment.device),
            "display_speed": self.args.display_speed, "render_interval_physics_steps": self.cfg.sim.render_interval,
            "coverage_patches": self.environment.mission_cfg.coverage_patches,
            "view_candidates": self.environment.mission_cfg.view_candidates,
            "camera_pointing_target": "visual_target_center_m",
            "camera_alignment_tolerance_deg": self.environment.mission_cfg.camera_alignment_tolerance_deg,
        }
        _configure_output_paths(self.args)
        self.control = FlightControl(self.args.out_dir, session=self.session)
        self.solar_scene = _create_solar_scene(self.args.scene_metadata)
        self._configure_solar_dynamics()
        policy = load_policy_module(self.args.controller, "isaac")
        self.controller, policy_metadata = policy.create_controller(self.environment, self.args)
        self.args.runtime_metadata.update(policy_metadata)
        self.args.runtime_metadata["policy_device"] = str(getattr(self.controller, "device", self.environment.device))
        self.learning = FlightLearningHooks(self.args, self.cfg.mission)
        case_request = os.environ.get('JWST_BC_CASE_REQUEST')
        if case_request:
            from interface.isaac.isaac_bc_cases import ProcessCasePublisher

            self.case_publisher = ProcessCasePublisher(case_request, self.learning.plan)
            self.case_publisher.install_stop_handlers()
        if hasattr(self.controller, "policy_cfg"):
            self.args.runtime_metadata["effective_scripted_parameters"] = asdict(self.controller.policy_cfg)

        # Display owns camera/frame synchronization; this adapter publishes readiness and pause hooks.
        self.viewport = select_overview_camera(self.args.scene_metadata)
        if self.solar_scene is not None:
            self.args.runtime_metadata["solar_system"] = self.solar_scene.metadata()
            if getattr(self.environment, "external_dynamics", None) is not None:
                self.args.runtime_metadata["solar_system"]["dynamics"] = "solar-v3-relative-physx-v1"
            if self.viewport is not None:
                from interface.isaac.isaac_solar_overview import SolarOverview

                self.solar_view = SolarOverview(self.viewport, self.solar_scene, self.args.scene_metadata)
        if self.viewport is not None:
            from interface.isaac.isaac_camera_display import live_pause

            # The pause hook retains only its two inputs, not the whole per-flight resource owner.
            viewport, environment = self.viewport, self.environment
            self.control.pause_context = lambda: live_pause(viewport, environment.get_capture_snapshot)
        self.args.runtime_metadata.update(
            viewport_ready=False, viewport_state="warming_up" if self.viewport is not None else "unavailable",
        )
        self.group2_capture = _create_group2_capture(self.environment, self.args, self.run_config)
        self.automatic_capture = self.group2_capture is not None
        if getattr(self.args, "group2_source_export", ""):
            # Segmentation collection only; G2_benchmark is never imported otherwise.
            from G2_benchmark.capture.flight_export import FlightSourceExport

            self.source_export = FlightSourceExport(self.args.group2_source_export, self.group2_capture, self.args)
            self.args.runtime_metadata["group2_source_export"] = str(self.source_export.root)
        if getattr(self.args, "perception_gate", None):
            # Opt-in perception-gated dwell; a default flight creates and imports nothing of it.
            self._start_perception_gate()
        self.photo_available = bool(
            self.viewport is not None and not self.learning.enabled and self.args.controller != "bc"
            and self.run_config and self.run_config["scene"] == "group1"
            and self.run_config["capture"]["factory_root"]
        )
        self.control.publish_capture(
            force=True, state="starting", available=False, busy=False,
            reason="Waiting for flight" if self.photo_available else
            "Take photo requires a live camera-enabled flight; unavailable in automated assessments",
        )
        self.manual_controller, self.lighting, self.flight_panel = _create_manual_controls(
            self.args, self.environment, self.controller, self.control, self.viewport, automated=self.learning.enabled,
        )
        if (self.session is not None and self.viewport is not None
                and not self.learning.enabled and self.flight_panel is None):
            from interface.isaac.isaac_flight_controls import IsaacFlightControls
            self.flight_panel = IsaacFlightControls(self.control, config=self.run_config, session=self.session)
        self.recorder = FlightRunRecorder(self.args, self.environment.mission_cfg)
        from autonomous.environment.flight_loop import record_inspection_artifacts
        record_inspection_artifacts(self.environment, self.recorder)
        self.learning.start_recording(
            self.controller, self.recorder, self.run_config, mission=self.environment.mission_cfg,
        )
        self._start_handoff()
        self._start_region_flow()

    def _start_perception_gate(self):
        """Load the frozen Group 2 model, wrap the Scripted law and describe both before the recorder writes the manifest."""
        from interface.group2.group2_storage import SAVE_INTERVALS
        from interface.group2.perception_gate import POLICY_INPUTS_FILE, PerceptionGate, require_gate_settings
        from interface.group2.perception_gated_controller import PerceptionGatedController

        # Every flight is checked, not only the launch: a streamed session keeps the gate flags for its later flights.
        require_gate_settings(self.args, self.run_config, SAVE_INTERVALS)
        if self.group2_capture is None:
            raise ValueError("--perception-gate needs automatic capture, and this flight created none")

        self.perception_gate = PerceptionGate(self.args.perception_gate, self.args.out_dir, self.args.perception_stream)
        policy_inputs = Path(self.args.out_dir).expanduser().resolve() / POLICY_INPUTS_FILE
        self.gated_controller = PerceptionGatedController(self.controller, self.perception_gate, policy_inputs,
                                                          self.perception_gate.enforce)
        self.controller = self.gated_controller
        self.args.runtime_metadata["group2_capture"]["model_inference"] = True
        self.args.runtime_metadata["perception_gate"] = self.perception_gate.runtime_record(policy_inputs)

    def _start_region_flow(self):
        """Attach the region check flow named by JWST_REGION_FLOW (off by default) to one ordinary flight episode."""
        from interface.isaac.region_flow_driver import FLOW_ENV, RegionFlowDriver

        flow = os.environ.get(FLOW_ENV)
        if not flow:
            return
        if self.learning.enabled or self.args.episodes != 1:
            raise ValueError("A region flow check owns exactly one ordinary flight episode, never an assessment")
        self.region_flow = RegionFlowDriver(flow, self.environment, self.control, self.recorder)

    def _configure_solar_dynamics(self):
        """Attach optional external forces and start their writer before common recording begins."""
        if self.run_config and self.run_config.get("solar_dynamics"):
            if self.solar_scene is None:
                raise ValueError("Solar orbital dynamics requires the published Solar scene")
            from interface.group1.group1_solar_dynamics import SolarDynamics
            from pxr import Usd, UsdGeom
            import omni.usd
            import csv

            body = omni.usd.get_context().get_stage().GetPrimAtPath(self.args.scene_metadata["inspector_prim"])
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            box = bounds.ComputeRelativeBound(body.GetChild("Visual"), body).ComputeAlignedRange()
            self.environment.external_dynamics = SolarDynamics(
                self.solar_scene, self.environment.mission_cfg, [list(box.GetMin()), list(box.GetMax())],
            )
            identity = self.environment.external_dynamics.metadata()
            self.environment.mission_cfg = replace(self.environment.mission_cfg, external_dynamics=identity)
            self.environment.task.mission_cfg = self.environment.mission_cfg
            self.cfg.mission = self.environment.mission_cfg
            self.args.runtime_metadata["external_dynamics"] = identity
            # This writer starts before FlightRunRecorder; native --out-dir need not exist yet.
            Path(self.args.out_dir).mkdir(parents=True, exist_ok=True)
            self.solar_log = (Path(self.args.out_dir) / "solar_dynamics.csv").open("x", encoding="utf-8", newline="")
            self.solar_writer = csv.writer(self.solar_log)
            self.solar_writer.writerow(["episode_id", "step", "et_tdb_s", "force_x_n", "force_y_n", "force_z_n",
                                        "torque_x_nm", "torque_y_nm", "torque_z_nm"])

    def _start_handoff(self):
        """Start passive U2 export when eligible; its failure must leave flight execution available."""
        handoff_enabled = (self.args.controller == "bc"
                           or self.args.controller == "scripted" and not self.learning.enabled)
        if handoff_enabled and getattr(self.args, "u2_handoff", False):
            try:
                from interface.group2.u2_recording import U2FlightRecorder

                purpose = getattr(self.args, "u2_context", "") or (
                    "dagger_sampling" if self.learning.dagger_teacher is not None else
                    "bc_validation" if self.args.controller == "bc" and self.learning.enabled
                    else f"{self.args.controller}_flight")
                model = {}
                if self.args.controller == "bc":
                    from interface.group2.u2_validation import sha256_file

                    model = {"checkpoint": self.args.checkpoint, "sha256": sha256_file(Path(self.args.checkpoint))}
                self.handoff = U2FlightRecorder(
                    self.args.u2_handoff_root, run_id=self.args.run_id, mission=self.environment.mission_cfg,
                    source_metadata={"backend": self.args.backend, "scene": self.args.scene_metadata,
                                     "controller": self.args.controller, "purpose": purpose, "model": model,
                                     "experiment": self.learning.plan,
                                     "run_config": self.run_config, "runtime": dict(self.args.runtime_metadata),
                                     "source_sha256": self.recorder.metadata["source_sha256"]},
                )
                if self.args.controller == "bc":
                    self.controller.capture_inference = True
                self.learning.capture_labels = self.learning.dagger_teacher is not None
                self.recorder.update_runtime(u2_handoff={"path": self.args.u2_handoff_root, "status": "recording"})
            except Exception as exc:
                self.recorder.update_runtime(u2_handoff={"path": self.args.u2_handoff_root, "status": "failed",
                                                        "error": str(exc)})
                print(f"U2 handoff unavailable: {exc}", flush=True)

    def _record_handoff(self, method, *values, **options):
        """Disable a failed optional export without changing flight commands, safety or stop handling."""
        if self.handoff is None:
            return
        try:
            if method == "attach_artifacts" and self.solar_log is not None and not self.solar_log.closed:
                # Its ordinary cadence flush may leave the last 1-9 physical samples buffered.
                self.solar_log.flush()
            getattr(self.handoff, method)(*values, **options)
        except Exception as exc:
            failed, self.handoff = self.handoff, None
            self.learning.capture_labels = False
            if hasattr(self.controller, "capture_inference"):
                self.controller.capture_inference = False
            error = str(exc)
            try:
                failed.close(status="failed", error=error)
            except Exception as close_error:
                error += f"; handoff close: {close_error}"
            self.recorder.update_runtime(u2_handoff={"path": self.args.u2_handoff_root,
                                                    "status": "failed", "error": error})
            print(f"U2 handoff stopped recording: {error}", flush=True)

    def on_episode_start(self, episode, seed):
        """Reset background time, warm up the first overview and start capture; return False on warm-up stop."""
        self.episode_id = episode
        if self.solar_scene is not None:
            self.solar_scene.update(0.0)
        if episode == 1 and self.viewport is not None:
            ready = _warmup_overview(self.viewport, self.environment, self.recorder, self.control)
            if not ready:
                return False
        self.learning.begin_episode(episode, seed)
        if self.group2_capture is not None:
            self.group2_capture.begin_episode(episode=episode, seed=seed)
        if self.perception_gate is not None:
            self.perception_gate.begin_episode(episode)
        if self.handoff is not None:
            self._record_handoff("begin_episode", episode, seed, self.environment.get_true_state(),
                                 self.environment.flight_state()["phase"])
        print(f"ISAAC reset episode={episode}/{self.args.episodes} seed={seed}", flush=True)
        if self.session is not None:
            self.session.publish("running")
        return True

    def on_step_start(self, episode, seed, step):
        """Serve one-shot and scheduled photos on the simulation thread at the same pre-action boundary."""
        self.learning.before_action()
        self.captured_frame = None
        if self.perception_gate is not None:
            self.perception_gate.begin_step(episode, step)
        self.control.publish_capture(
            state="running", episode_id=episode, available=self.photo_available,
            phase=self.environment.flight_state()["phase"] if self.session is not None else "",
            reason="" if self.photo_available else self.control.capture_status.get("reason", ""),
        )
        request = self.control.consume_photo_request(episode) if self.photo_available else None
        if request is not None:
            try:
                if self.group2_capture is None:
                    self.group2_capture = _create_group2_capture(
                        self.environment, self.args, self.run_config, automatic=False,
                    )
                    self.group2_capture.begin_episode(episode=episode, seed=seed)
                    self.recorder.update_runtime(**self.args.runtime_metadata)
                control_mode = "manual" if self.manual_controller and self.manual_controller.active else "automatic"
                photo = self.group2_capture.capture(
                    episode=episode, seed=seed, step=step, dt_s=self.environment.step_dt,
                    true_state=self.environment.get_true_state(), phase=self.environment.flight_state()["phase"],
                    manual=True, context={"run_id": self.args.run_id, "controller": self.args.controller,
                                          "control_mode": control_mode,
                                          "inspection": self._capture_inspection_context(),
                                          "telemetry": str(Path(self.args.out_dir) / "telemetry.csv"),
                                          "request_id": request["id"]},
                )
                self.control.finish_photo(record=photo)
            except Exception as exc:
                self.control.finish_photo(error=str(exc))
                # Freeze/pose validation failures must not be hidden while continuing the physics loop.
                raise
        if self.automatic_capture and step % self.args.group2_capture_every == 0:
            self.control.publish_capture(force=True, busy=True)
            try:
                self.captured_frame = self.group2_capture.capture(
                    episode=episode, seed=seed, step=step, dt_s=self.environment.step_dt,
                    true_state=self.environment.get_true_state(), phase=self.environment.flight_state()["phase"],
                    context={"inspection": self._capture_inspection_context()},
                )
            finally:
                self.control.publish_capture(force=True, busy=False)
            if self.perception_gate is not None:
                # The gate reads the two image files of this frozen capture, never the frame record and its truth.
                gate, frame = self.perception_gate, self.captured_frame
                gate.observe(episode, step, frame["frame_id"], Path(frame[gate.image_key]),
                             Path(frame[gate.counterfactual_key]))
            if self.source_export is not None:
                # Still frame k: no physics step has run since the frozen capture, so lamps sit at pose k.
                self.source_export.add_frame(self.captured_frame)
        planner = getattr(getattr(self.environment, "task", self.environment), "planner", None)
        if self.group2_capture is not None and getattr(planner, "capture_requested", False):
            # Viewpoint-policy flights reading their own images (vp_policy, image_source "capture"): the view at the
            # viewpoint reached is this step's capture, taken on the planner's request; no other flight raises it.
            if self.captured_frame is None:
                self.control.publish_capture(force=True, busy=True)
                try:
                    self.captured_frame = self.group2_capture.capture(
                        episode=episode, seed=seed, step=step, dt_s=self.environment.step_dt,
                        true_state=self.environment.get_true_state(), phase=self.environment.flight_state()["phase"],
                        context={"inspection": self._capture_inspection_context()},
                    )
                finally:
                    self.control.publish_capture(force=True, busy=False)
            planner.take_view(self.captured_frame)
        if self.region_flow is not None:
            self.region_flow.before_step(episode, step)

    def _capture_inspection_context(self):
        """Copy pre-action coverage/task facts, never the later action's post-state coverage."""
        from autonomous.environment.segment_nbv_planner import SEGMENT_TELEMETRY_DEFAULTS
        state = self.environment.flight_state()
        return {key: state.get(key, default) for key, default in SEGMENT_TELEMETRY_DEFAULTS.items()}

    def on_transition_start(self, episode, seed, step, inputs, action, *, control_mode):
        """Record the already selected input/command; never rebuild an observation or query a policy."""
        if self.handoff is None:
            return
        inference = getattr(self.controller, "last_inference", None)
        observed_inputs = {**inputs, "bc_inference": inference} if inference is not None else inputs
        self._record_handoff("record_action", episode, seed, step, observed_inputs, action, control_mode=control_mode,
                             teacher_action=self.learning.handoff_teacher_action)

    def on_step_end(self, step, action, row):
        """Assess completed physics, commit its demonstration and link any pre-action image to telemetry."""
        self.learning.after_step(step, row)
        if self.region_flow is not None:
            self.region_flow.after_step(row)
        self._record_handoff("after_step", step, action, row)
        if self.solar_scene is not None:
            self.solar_scene.update(step * self.environment.step_dt)
        if self.solar_log is not None and self.environment.external_wrench is not None:
            wrench = self.environment.external_wrench
            self.solar_writer.writerow([
                row["episode_id"], step, self.solar_scene.epoch_et + wrench["simulation_seconds"],
                *wrench["force_n"], *wrench["torque_nm"],
            ])
            if step % 10 == 0:
                self.solar_log.flush()
        if self.args.capture_frame and not self.diagnostic_saved and step >= 10:
            capture_viewport_frame(self.viewport, self.args.capture_frame)
            self.diagnostic_saved = True
        if self.captured_frame is not None:
            action_values = action.detach().cpu().tolist()
            self.group2_capture.record_transition(self.captured_frame, action=action_values, telemetry=row)

    def on_episode_end(self, completed):
        """Assess the episode, qualify its demonstration and finalize its optional image archive."""
        self.learning.end_episode(completed)
        if self.region_flow is not None:
            self.region_flow.finish(completed)
        self._record_handoff("end_episode", completed)
        if self.group2_capture is not None:
            self.group2_capture.end_episode(completed=completed)

    def on_episode_recorded(self, episode, completed):
        """Publish immutable case outputs only after the common recorder finalized this episode."""
        if completed:
            self.case_publisher.publish(episode, recorder=self.recorder, learning=self.learning,
                                        controller=self.controller, mission=self.environment.mission_cfg)

    def record_failure(self, exc):
        """Save partial flight/recovery state using only completed physical rows for operator counters."""
        self.dataset_status = "failed"
        self.dataset_error = str(exc)
        if self.region_flow is not None:
            self.region_flow.finish(False, error=str(exc))
        if self.recorder is not None and not self.recorder.closed:
            core = getattr(self.environment, "task", None)
            if getattr(core, "segment_planner", None) is not None and self.episode_id is not None:
                core.finish_inspection_tasks("failed")
                self.recorder.record_inspection_tasks(self.episode_id, core.get_inspection_history())
            recovery = self.environment.note_runtime_failure(str(exc))
            if self.manual_controller is not None:
                recovery["manual_assisted"] = self.manual_controller.status()["manual_assisted"]
            self.recorder.note_runtime_failure(str(exc), recovery=recovery)
            self.recorder.finish(state="failed", error=str(exc))
            if self.manual_controller is not None and self.control is not None:
                # A failed native step may have reserved a manual budget slot but produced no physical row.
                latest = self.recorder.latest or {}
                if latest.get("episode_id") != recovery.get("episode_id"):
                    latest = {}
                counters = {key: latest.get(key, 0) for key in ("step", "manual_steps", "automatic_steps")}
                self.control.publish_operator({
                    **self.control.operator_status, **self.manual_controller.status(), **recovery, **counters,
                    "enabled": False, "active": False, "state": "failed", "available_commands": [], "error": str(exc),
                }, force=True)

    def close(self):
        """Close all per-flight writers, copy final U2 artifacts, then release the native environment.

        ExitStack runs callbacks in reverse registration order, continuing after any cleanup exception.
        Its callbacks cannot suppress failures; later close failures retain their original precedence.
        """
        try:
            with ExitStack() as cleanup:
                for resource in (self.case_publisher, self.solar_log, self.solar_view, self.perception_gate,
                                 self.gated_controller, self.group2_capture, self.control):
                    if resource is not None:
                        cleanup.callback(resource.close)
                if self.control is not None and self.flight_panel is not None:
                    cleanup.callback(self.flight_panel.close)
                if self.learning is not None:
                    cleanup.callback(self.learning.close, status=self.dataset_status)
        except BaseException as cleanup_error:
            self.dataset_status = "failed"
            self.dataset_error = "; ".join(filter(None, [self.dataset_error, f"Cleanup failed: {cleanup_error}"]))
            raise
        finally:
            try:
                if self.handoff is not None:
                    self.recorder.update_runtime(u2_handoff={"path": self.args.u2_handoff_root,
                                                           "status": self.dataset_status,
                                                           "error": self.dataset_error})
                    self._record_handoff("attach_artifacts", self.args.out_dir,
                                         capture_roots={"auto_capture": self.args.group2_storage_root,
                                                        "manual_capture": self.args.runtime_metadata.get(
                                                            "group2_capture", {}).get("manual_capture_root", "")})
                    self._record_handoff("close", status=self.dataset_status, error=self.dataset_error)
            finally:
                self.environment.close()


# ========================================================================================================
# REUSABLE NATIVE SESSION
# ========================================================================================================
def run_interactive_session(args, config, application, run_flight):
    """Keep Isaac alive between flights; closing the native app or receiving a signal ends the session."""
    from interface.flight_session import FlightSession
    from interface.isaac.isaac_flight_controls import IsaacFlightControls
    from interface.run_config import apply_to_args

    session = FlightSession(args, config)
    result = None
    try:
        while application.is_running() and not session.closing():
            result = run_flight(args, run_config=config, session=session)
            if session.closing() or not application.is_running():
                break
            session.publish("idle")
            control = FlightControl(args.out_dir, session=session)
            panel = IsaacFlightControls(control, config=config, session=session)
            try:
                config = None
                while application.is_running() and not session.closing():
                    config = session.next_config()
                    if config is not None:
                        break
                    application.update()
                    session.publish("idle")
                    time.sleep(0.02)
            finally:
                panel.close()
                control.close()
            if config is None or session.closing():
                break
            # Clear explicit first-launch overrides; the shared validated form now owns the settings.
            from autonomous.environment.parameter_settings import CONTROL_PARAMETERS
            from interface.run_config import REWARD_RANGES
            fresh = vars(args).copy()
            for key in (*CONTROL_PARAMETERS, *("reward_" + name for name in REWARD_RANGES),
                        "inspection_target", "inspection_mode", "region_history_enabled", "segment_regions",
                        "segment_planning_mode", "segment_completion_rule", "segment_coverage_target",
                        "angular_speed_limit", "capture", "capture_archive", "capture_semantic_gt",
                        "group2_option", "u2_handoff", "stop_on_coverage_target", "episodes", "seed", "max_steps",
                        "continuous"):
                fresh.pop(key, None)
            fresh.update(config_edits=[], run_config="", group2_save_mode=None, legacy_capture_storage=False,
                         legacy_group2_delivery=False)
            fresh["runtime_metadata"] = {key: value for key, value in fresh.get("runtime_metadata", {}).items()
                                         if key in {"isaac_sim_version", "isaac_lab_version", "kit_portable_root"}}
            args = argparse.Namespace(**fresh)
            config = apply_to_args(args, raw_config=config)
            session.new_flight(args, config)
            import omni.usd
            omni.usd.get_context().new_stage()
        return result
    except BaseException as exc:
        session.publish("failed", error=str(exc))
        raise
    finally:
        if session.state["state"] != "failed":
            session.publish("closed")


# ========================================================================================================
# OPTIONAL OPERATOR CONTROLS AND OUTPUT LOCATIONS
# ========================================================================================================
def _create_manual_controls(args, environment, controller, control, viewport, *, automated):
    """Attach manual controls to ordinary Scripted flights; assessments, gate and collection jobs stay automatic."""
    if (args.controller != "scripted" or automated or getattr(args, "require_green", False)
            or getattr(args, "exit_after_flight", False)):
        return None, None, None
    from autonomous.controllers.manual_controller import ManualFlightController

    environment.enable_interactive_recovery()
    manual = ManualFlightController(environment.mission_cfg, controller.policy_cfg)
    lighting = environment.inspection_lighting
    args.runtime_metadata["manual_controls"] = {**manual.status(), "lighting": lighting.status()}
    panel = None
    if viewport is not None:
        from interface.isaac.isaac_flight_controls import IsaacFlightControls

        panel = IsaacFlightControls(control, config=args.resolved_run_config, session=control.session)
    return manual, lighting, panel


def _configure_output_paths(args: argparse.Namespace) -> None:
    """Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths."""
    standalone_root = None
    if not getattr(args, "run_id", ""):
        from datetime import datetime, timezone
        import uuid

        standalone_root = Path(args.out_dir).expanduser().resolve()
        args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        args.out_dir = str(Path(args.out_dir) / args.run_id / "metrics")
    output_dir = Path(args.out_dir).expanduser().resolve()
    run_dir = output_dir.parent if output_dir.name == "metrics" else output_dir
    root = standalone_root or Path(os.environ.get('JWST_OUTPUT_ROOT') or run_dir)
    option = getattr(args, 'group2_option', None) or 'optionA'
    paths = group2_run_paths(root, args.run_id, getattr(args, 'controller', 'scripted'), option=option)
    if not getattr(args, "u2_handoff_root", "") and option != 'optionB':
        args.u2_handoff_root = str(paths['u2_handoff'])
    if not args.group2_storage_root:
        args.group2_storage_root = str(paths['auto_capture'])
        args.group2_retention_root = args.group2_retention_root or str(paths['auto_capture'].parent)
        args.group2_manual_storage_root = (getattr(args, 'group2_manual_storage_root', '')
                                          or os.environ.get('GROUP2_MANUAL_STORAGE_ROOT')
                                          or str(paths['manual_capture']))


# ========================================================================================================
# ENVIRONMENT CONFIGURATION AND OPTIONAL COMPONENTS
# ========================================================================================================
def _create_solar_scene(scene_metadata):
    """Attach Solar v3 presentation from its declared epoch and the verified frozen reference package."""
    if scene_metadata.get("scene_source") != "group1" or scene_metadata["group1_scene_mode"] != "solar":
        return None
    import omni.usd
    from interface.group1.group1_solar_system import SolarSystemScene

    stage = omni.usd.get_context().get_stage()
    mount = scene_metadata["overview_camera_prim"].rsplit("/", 1)[0]
    background_path = mount + "/SpaceBackground"
    background = stage.GetPrimAtPath(background_path)
    if not background:
        raise ValueError("Solar composition is missing its SpaceBackground prim")
    version = background.GetAttribute("background:sourceVersion")
    epoch = background.GetAttribute("background:epochTdb")
    if not version or version.Get() != "solar_system_observatory/v3" or not epoch or not epoch.Get():
        raise ValueError("Solar composition must declare the v3 source version and epoch")
    return SolarSystemScene(stage, background_path, target_center_m=scene_metadata["visual_target_center_m"])


def _create_group2_capture(environment, args: argparse.Namespace, run_config, *, automatic=True):
    """Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None.

    Group2Capture owns the camera, Factory and image storage. Close it if metadata setup fails before
    returning ownership to the shared run's cleanup block. No observation or flight decision is changed here.
    """
    if getattr(args, "controller", "scripted") == "bc":
        return None
    factory_root = args.group2_factory_root if automatic else run_config["capture"]["factory_root"]
    if not factory_root:
        return None
    from interface.group2.group2_capture import Group2Capture
    from interface.group2.group2_storage import capture_option
    from interface.group2.render_profiles import LEGACY, PT_WAIT_FRAMES, PT_WAIT_STALL_S_DEFAULT

    # The run config's path-traced wait and render profile; a run without one captures as before they existed.
    capture_settings = (run_config or {}).get("capture") or {}
    profile_options = {
        "pt_wait": capture_settings.get("pt_wait", PT_WAIT_FRAMES),
        "pt_wait_stall_s": capture_settings.get("pt_wait_stall_s", PT_WAIT_STALL_S_DEFAULT),
        "render_profile": capture_settings.get("render_profile", LEGACY),
    }
    storage_options = {}
    if run_config and not getattr(args, "legacy_capture_storage", False):
        storage_options = {
            "cadence_steps": args.group2_capture_every, "archive_enabled": run_config["capture"]["archive"],
        }
    metrics_dir = Path(args.out_dir).expanduser().resolve()
    run_dir = metrics_dir.parent if metrics_dir.name == "metrics" else metrics_dir
    manual_root = getattr(args, "group2_manual_storage_root", "") or os.environ.get("GROUP2_MANUAL_STORAGE_ROOT", "")
    automatic_root = Path(args.group2_storage_root).expanduser() if args.group2_storage_root else None
    delivery_option = getattr(args, 'group2_option', None)
    if (getattr(args, 'legacy_group2_delivery', False) and automatic_root is not None
            and capture_option(automatic_root) is None):
        delivery_option = None
    if (not manual_root and automatic_root is not None and automatic_root.parent.name == "auto_capture"
            and (automatic_root.parent.parent.name == "group2"
                 or automatic_root.parent.parent.name in {'optionA', 'optionB'}
                 and automatic_root.parent.parent.parent.name == 'group2')):
        manual_root = automatic_root.parent.parent / "manual_capture" / automatic_root.name
    manual_root = Path(manual_root).expanduser() if manual_root else run_dir / "manual_capture"
    capture = Group2Capture(
        factory_root=factory_root, out_dir=args.out_dir,
        scene_metadata=args.scene_metadata, snapshot=environment.get_capture_snapshot,
        resolution=args.group2_resolution, pt_spp=args.group2_pt_spp,
        storage_root=args.group2_storage_root, save_mode=args.group2_save_mode,
        retention_root=args.group2_retention_root, keep_episodes=args.group2_keep_episodes,
        automatic_enabled=automatic, manual_root=manual_root,
        source_flight_id=args.run_id,
        delivery_option=delivery_option,
        semantic_gt=bool(run_config and run_config["capture"].get("semantic_gt", False)),
        **profile_options, **storage_options,
    )
    try:
        args.runtime_metadata["group2_capture"] = {
            "output": str(capture.output), "every_steps": args.group2_capture_every,
            "resolution": list(args.group2_resolution), "pt_spp_requested": args.group2_pt_spp,
            "state_source": "truth", "model_inference": False,
            "backend": "independent_viewport_capture",
            "camera_pose_source": "physx_world_pose_with_fixed_camera_extrinsics",
            "flight_guides_in_rgb": False,
            "image_storage_root": str(capture.storage.root) if automatic else None,
            "manual_capture_root": str(manual_root), "automatic_enabled": automatic,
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
