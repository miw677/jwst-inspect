"""Bind BC sampling, DAgger labels and flight assessments to the shared native flight loop.

The core owns all learning, scheduling and admission rules. This adapter holds their per-flight state;
it never creates an Isaac application, environment, controller loop or physical reset.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

from autonomous.behavior_cloning.flight_cases import ScenarioScheduler, load_experiment
from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, FlightAssessment, aggregate_assessments
from autonomous.evaluation.artifact_io import atomic_json


def prepare_learning_arguments(args, run_config):
    """Validate a flight experiment or recording request before the caller starts Isaac."""
    args.experiment_plan = load_experiment(args.flight_experiment) if getattr(args, "flight_experiment", "") else None
    if args.experiment_plan is not None:
        if args.abort_every > 0:
            raise ValueError("--flight-experiment owns maneuver timing; do not also supply --abort-every")
        args.episodes = len(args.experiment_plan["scenarios"])
        args.abort_every = 0
        for case in args.experiment_plan["scenarios"]:
            budget = case.get("base_steps", case.get("episode_steps", args.max_steps))
            if budget != args.max_steps:
                raise ValueError("Flight plans must use one matching native run base/fixed step budget")
    limits_path = getattr(args, "acceptance_limits", "")
    supplied_limits = json.loads(Path(limits_path).read_text(encoding="utf-8")) if limits_path else {}
    if not isinstance(supplied_limits, dict) or set(supplied_limits) - set(asdict(AcceptanceLimits())):
        raise ValueError("Unknown flight acceptance limits")
    args.assessment_limits = asdict(AcceptanceLimits(**supplied_limits))
    dagger_teacher = getattr(args, "bc_dagger_teacher_config", "")
    if dagger_teacher and (not getattr(args, "bc_dataset_dir", "") or args.controller != "bc"):
        raise ValueError("DAgger requires a BC policy and a new recording directory")
    if getattr(args, "bc_dataset_dir", ""):
        if (args.controller != ("bc" if dagger_teacher else "scripted") or args.observation_source != "truth"):
            raise ValueError("BC demonstrations require the Scripted teacher with truth observations")
        if dagger_teacher:
            teacher_config = json.loads(Path(dagger_teacher).read_text(encoding="utf-8"))
            if teacher_config.get("controller") != "scripted" or run_config is None:
                raise ValueError("DAgger teacher requires a saved Scripted configuration")
            if any(teacher_config.get(key) != run_config.get(key) for key in
                   ("scene", "group1_scene_mode", "mission", "reward", "scripted")):
                raise ValueError("DAgger teacher and BC playback contracts differ")
        if Path(args.bc_dataset_dir).expanduser().exists():
            raise ValueError("BC dataset directory must be new")


class FlightLearningHooks:
    """Keep assessment, dataset and teacher-label state outside the common scene/capture lifecycle."""

    def __init__(self, args, mission):
        self.args, self.mission = args, mission
        self.plan = getattr(args, "experiment_plan", None)
        self.limits = AcceptanceLimits(**getattr(args, "assessment_limits", {}))
        self.scenario_scheduler = ScenarioScheduler(self.plan, self.limits) if self.plan is not None else None
        self.enabled = self.plan is not None or bool(getattr(args, "bc_dataset_dir", ""))
        self.assessments, self.assessment = [], None
        self.demonstrations = self.dagger_teacher = self.recovery = None
        self.capture_labels = False
        self.handoff_teacher_action = None
        self._stop_poll_at = 0.
        if self.enabled:
            args.runtime_metadata["flight_experiment"] = self.plan
            args.runtime_metadata["acceptance_limits"] = asdict(self.limits)

    def start_recording(self, controller, recorder, run_config, *, mission):
        """Create the optional writer after common recording is ready; the caller retains cleanup ownership."""
        if not getattr(self.args, "bc_dataset_dir", ""):
            return
        from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter

        args = self.args
        self.recording_mission = mission
        if getattr(args, "bc_dagger_teacher_config", ""):
            from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
            from autonomous.environment.definitions import ScriptedControllerConfig
            from autonomous.environment.parameter_settings import build_scripted_config

            teacher_path = Path(args.bc_dagger_teacher_config)
            teacher_config = json.loads(teacher_path.read_text(encoding="utf-8"))
            teacher_plan = load_experiment(teacher_path.with_name("teacher_experiment.json"))
            # The learning teacher: Scripted on Total rows, following viewpoint guidance where the inputs carry it.
            self.dagger_teacher = GuidedScriptedFlightController(mission, build_scripted_config(
                mission, ScriptedControllerConfig(**teacher_config["scripted"]), teacher_plan))
            args.runtime_metadata["dagger"] = {
                "label_source": "scripted_memoryless_same_state_guidance", "executed_policy": "bc",
                "teacher_intervention_steps": 0,
            }
        self.demonstrations = DemonstrationWriter(
            args.bc_dataset_dir, mission, (self.dagger_teacher or controller).policy_cfg,
            admission_policy=("dagger_samples" if self.dagger_teacher is not None else
                              "safe_demonstrations" if self.plan and all(s.get("collection")
                              for s in self.plan["scenarios"]) else "flight_qualification"),
            provenance={"run_id": args.run_id, "scene": args.scene_metadata, "experiment": self.plan,
                        "run_config": run_config, "acceptance_limits": asdict(self.limits),
                        "source_sha256": recorder.metadata["source_sha256"], "runtime": args.runtime_metadata},
        )

    def begin_episode(self, episode, seed):
        """Reset only learning accumulators after the shared flight loop starts an episode."""
        self.handoff_teacher_action = None
        if self.enabled:
            self.assessment = FlightAssessment(self.limits, mission=self.mission,
                                               scenario=self.plan["scenarios"][episode - 1] if self.plan else None)
        if self.demonstrations is not None:
            from autonomous.behavior_cloning.p2_collect_demonstrations import RecoveryPerturbation

            self.demonstrations.begin_episode(episode, seed)
            scenario = self.plan["scenarios"][episode - 1] if self.plan else {"seed": seed}
            self.recovery = RecoveryPerturbation(self.recording_mission, scenario)

    def before_action(self):
        """Honor a workflow/Slurm stop at a pre-physics boundary without dropping completed transitions."""
        now = time.monotonic()
        if self.enabled and now - self._stop_poll_at >= .2:
            from autonomous.behavior_cloning.workflow_checkpoint import raise_if_stopping

            raise_if_stopping()
            self._stop_poll_at = now

    def record_action(self, episode, seed, step, inputs, action):
        """Store the policy inputs with the teacher's command; the executed (perturbed or BC) command stays in telemetry.

        DAgger labels are the memoryless teacher's commands (reset before every query, as expert_relabel does): the
        camera-up roll reference is the teacher's private memory and, outside viewpoint rows, the BC frame holds no
        roll input, so a stateful label after a BC-flown roll offset would carry a roll torque that no input explains.
        Process flights never fly viewpoint goals, so no stored row is a pole-cap row here.
        """
        if self.dagger_teacher is not None:
            self.dagger_teacher.reset()
            label = self.dagger_teacher.act(**inputs)
            self.demonstrations.before_action(episode, seed, step, inputs, label)
            if self.capture_labels:
                self.handoff_teacher_action = label.detach().clone()
        else:
            self.demonstrations.before_action(episode, seed, step, inputs, action)

    def transform_action(self, *values):
        """Delegate seeded teacher perturbations; the learner's DAgger action is never replaced."""
        return self.recovery.apply(*values)

    def after_step(self, step, row, *, batch_recorded=False):
        """Assess completed physics and commit its demonstration at the existing post-step boundary."""
        if self.assessment is not None:
            self.assessment.append(row)
        if self.demonstrations is not None and not batch_recorded:
            self.demonstrations.after_step(step)
            if self.dagger_teacher is None:
                self.recovery.after_step()

    def end_episode(self, completed):
        """Apply the core's qualification rules without changing safety termination or partial-data retention."""
        if self.assessment is None:
            return
        scheduler = self.scenario_scheduler
        assessed = self.assessment.finish(
            completed=completed, scenario=scheduler.current if scheduler else None,
            schedule=scheduler.results[-1] if scheduler else None,
            reason="manual_stop" if not completed else scheduler.end_reason if scheduler else None,
        )
        if scheduler and scheduler.current.get("collection"):
            from autonomous.behavior_cloning.p2_collect_demonstrations import assess_demonstration

            assessed["demonstration"] = assess_demonstration(assessed, scheduler.current, self.limits)
        self.assessments.append(assessed)
        if self.demonstrations is not None:
            if self.dagger_teacher is None:
                assessed["recovery_perturbation"] = self.recovery.summary()
            else:
                assessed["dagger"] = {"executed_policy": "bc", "teacher_intervention_steps": 0}
            self.demonstrations.end_episode(completed=completed, assessment=assessed)

    def write_assessment(self, result, controller, mission):
        """Attach the same durable assessment report after the core loop finalizes its recorder."""
        if not self.enabled:
            return
        path = Path(self.args.out_dir) / "flight_assessment.json"
        atomic_json(path, self.assessment_report(controller, mission), nonfinite="error")
        result["flight_assessment"] = str(path)

    def assessment_report(self, controller, mission, *, episode=None):
        """Build the authoritative assessment for the whole run or one finalized episode snapshot."""
        selected = slice(None) if episode is None else slice(episode - 1, episode)
        plan = self.plan if episode is None else {**self.plan, "scenarios": self.plan["scenarios"][selected]}
        assessments = self.assessments[selected]
        return {"schema": "jwst-flight-assessment-v1", "plan": plan, "limits": asdict(self.limits),
                  "mission": asdict(mission), "episodes": assessments,
                  "controller_parameters": asdict(controller.policy_cfg) if hasattr(controller, "policy_cfg") else None,
                  "scenarios": self.scenario_scheduler.results[selected] if self.scenario_scheduler else [],
                  "aggregate": aggregate_assessments(assessments) if assessments else None}

    def close(self, status):
        """Finalize any writer before the shared adapter releases controls and native resources."""
        if self.demonstrations is not None:
            self.demonstrations.close(status=status)
