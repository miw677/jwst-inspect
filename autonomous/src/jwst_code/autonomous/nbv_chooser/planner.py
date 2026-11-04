"""Fly a trained chooser: an NBVPlanner whose goal choice is the learned policy.

install_chooser(task, bundle) replaces task.planner. Every replanning trigger (arrival within the goal tolerance,
a goal with no uncovered patches, the completed-survey patrol map) is the inherited NBVPlanner code; only
select_and_lock_goal changes. On the oracle track the policy reads the direction and coverage map the Scripted
planner reads. On the estimated-state track it reads only the declared position estimate (estimated_state.py) and
its own coverage belief, never the truth direction or the truth map; goal exhaustion is judged on the belief, and
arrival is the flight controller's own report of reaching its goal (Scripted flies on truth state). Inference is deterministic (highest score) and draws no random numbers from the global
stream, so scenario sampling matches the Scripted flight of the same seed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from autonomous.environment.definitions import MissionPhase
from autonomous.environment.nbv_planner import NBVPlanner
from autonomous.nbv_chooser.estimated_state import EstimatedStateConfig, PositionEstimator
from autonomous.nbv_chooser.features import FEATURE_VERSION, CandidateGeometry
from autonomous.nbv_chooser.policy import ChooserPolicy

BUNDLE_SCHEMA = "nbv-chooser-bundle-v1"
OBSERVING_PHASES = (int(MissionPhase.HOLD), int(MissionPhase.INSPECT), int(MissionPhase.HOVER))


def _sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_bundle(checkpoint, out_dir, *, checkpoint_label=None):
    """Write chooser.pt (inference-only weights, normalization and the declared inputs) and bundle.json.

    checkpoint_label replaces the training checkpoint's absolute path in the record (a published folder names
    its own relative path instead of a member's scratch).
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = payload["config"]
    bundle = {
        "schema": BUNDLE_SCHEMA, "feature_version": payload["feature_version"], "policy_config": payload["policy_config"],
        "model": payload["model"], "track": config["track"], "start": config["start"], "seed": config["seed"],
        "estimated_state": config["estimated"] if config["track"] == "estimated" else None,
        "iteration": payload["iteration"], "transitions": payload["transitions"],
        "demo_transitions": payload["demo_transitions"],
        "training_checkpoint": checkpoint_label or str(Path(checkpoint).resolve()),
        "training_checkpoint_sha256": _sha256(checkpoint), "validation": payload["best"],
    }
    path = out / "chooser.pt"
    torch.save(bundle, path)
    meta = {k: v for k, v in bundle.items() if k != "model"}
    meta["bundle_sha256"] = _sha256(path)
    (out / "bundle.json").write_text(json.dumps(meta, indent=1, default=float) + "\n", encoding="utf-8")
    return meta


def load_bundle(path, device="cpu"):
    bundle = torch.load(path, map_location=device, weights_only=False)
    if bundle.get("schema") != BUNDLE_SCHEMA:
        raise ValueError(f"{path} is not a viewpoint chooser bundle ({BUNDLE_SCHEMA})")
    if bundle["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"bundle features {bundle['feature_version']} != runtime {FEATURE_VERSION}")
    policy = ChooserPolicy(tuple(bundle["policy_config"]["hidden"])).to(device)
    policy.load_state_dict(bundle["model"])
    policy.eval()
    return bundle, policy


class LearnedNBVPlanner(NBVPlanner):
    """NBVPlanner with a learned select_and_lock_goal; all other planner behaviour is inherited."""

    def __init__(self, cfg, surface_normals, num_envs, device, *, policy, bundle, task, cruise_mps,
                 decision_log=None):
        super().__init__(cfg, surface_normals, num_envs, device)
        self.policy, self.bundle, self.task = policy, bundle, task
        self.geometry = CandidateGeometry.from_mission(cfg, device)
        self.cruise_mps = float(cruise_mps)
        self.estimated = bundle["track"] == "estimated"
        self.estimator = None
        if self.estimated:
            self.estimator = PositionEstimator(EstimatedStateConfig(**bundle["estimated_state"]), num_envs, device,
                                               history_step_s=float(cfg.dt_s))
            self.belief = torch.zeros(num_envs, len(surface_normals), dtype=torch.bool, device=device)
            self._needs_start = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._inside_update = False
        self._log = Path(decision_log) if decision_log else None
        self.decision_count = 0

    def reset(self, env_ids):
        super().reset(env_ids)
        if self.estimated:
            self.belief[env_ids] = False
            self._needs_start[env_ids] = True

    def _start_estimates(self, env_ids, radial):
        """Seed each new episode's estimate from its scenario seed (own generator) and its first position."""
        rows = env_ids[self._needs_start[env_ids]]
        if not len(rows):
            return
        seed = int(self.task._episode_seed[rows[0]])
        self.estimator.reseed(1_000_003 * seed + 17)
        positions = torch.zeros(self.n_envs, 3, device=radial.device)
        positions[env_ids] = radial * float(self.cfg.standoff_m)
        self.estimator.reset(positions, rows)
        self._needs_start[rows] = False

    @property
    def n_envs(self):
        return self.goal_index.shape[0]

    def update_locked_goal(self, radial, covered, phase, exclude=None):
        """Estimated track: advance the estimate and belief, then apply the inherited triggers.

        The inherited code judges goal exhaustion on the belief (the chooser's map) and arrival on the supplied
        direction, which is the flight controller's own report of reaching its goal (Scripted flies on truth
        state; a biased estimate would otherwise never 'arrive' at a goal the vehicle holds). The policy's
        inputs at every re-plan are the estimate and the belief only (select_and_lock_goal).
        """
        if not self.estimated:
            return super().update_locked_goal(radial, covered, phase, exclude)
        self._start_estimates(torch.arange(self.n_envs, device=radial.device), radial)
        self.estimator.advance(radial * float(self.cfg.standoff_m))
        estimate = self.estimator.direction()
        observing = torch.zeros_like(phase, dtype=torch.bool)
        for value in OBSERVING_PHASES:
            observing |= phase == value
        self.belief |= self.geometry.visible(estimate) & observing[:, None]
        self._inside_update = True
        try:
            return super().update_locked_goal(radial, self.belief, phase, exclude)
        finally:
            self._inside_update = False

    def select_and_lock_goal(self, env_ids, radial, covered):
        """Choose goals for env_ids with the policy (same eligibility as the Scripted rule)."""
        planning = covered[env_ids]
        if self.estimated:
            if not self._inside_update:
                self._start_estimates(env_ids, radial)      # reset-time choice: start this episode's estimate
            # The estimate replaces the supplied direction, the belief the supplied map.
            radial = self.estimator.direction()[env_ids]
            planning = self.belief[env_ids]
        if not self.cfg.continuous_inspection:
            planning = torch.where(self._patrol_active[env_ids, None], self._patrol_covered[env_ids], planning)
        limit = self.task._episode_step_limit[env_ids].to(torch.float32)
        time_left = (limit - self.task.step_count[env_ids].to(torch.float32)) * float(self.cfg.dt_s)
        rate = torch.full_like(time_left, self.cruise_mps / float(self.cfg.standoff_m))
        feats = self.geometry.features(radial.to(torch.float32), planning, time_left, rate)
        with torch.inference_mode():
            action, _, _ = self.policy.act(feats["candidate"], feats["context"], feats["mask"], deterministic=True)
        self.goal_index[env_ids] = action
        self.goal_direction[env_ids] = self.candidate_directions.index_select(0, action)
        self._record(env_ids, action, radial, planning, time_left)

    def _record(self, env_ids, action, radial, planning, time_left):
        self.decision_count += len(env_ids)
        if self._log is None:
            return
        greedy = self.geometry.greedy_choice(radial.to(torch.float32), planning)
        with self._log.open("a", encoding="utf-8") as stream:
            for i, row in enumerate(env_ids.tolist()):
                stream.write(json.dumps({
                    "env": row, "seed": int(self.task._episode_seed[row]), "step": int(self.task.step_count[row]),
                    "choice": int(action[i]), "scripted_choice": int(greedy[i]),
                    "chooser_coverage": round(planning[i].float().mean().item(), 6),
                    "time_left_s": round(float(time_left[i]), 1),
                    "track": self.bundle["track"],
                }) + "\n")

    @property
    def metadata(self):
        return {
            "view_planner": "ppo_viewpoint_chooser", "inspection_controller": "scripted",
            "chooser_track": self.bundle["track"], "chooser_seed": self.bundle["seed"],
            "chooser_start": self.bundle["start"], "chooser_feature_version": self.bundle["feature_version"],
            "chooser_estimated_state": self.bundle["estimated_state"],
            "chooser_training_checkpoint_sha256": self.bundle["training_checkpoint_sha256"],
            "chooser_cruise_mps": self.cruise_mps, "policy_consumes_images": False,
            "inference": "deterministic", "policy_quality_verified": False,
        }


def install_chooser(task, bundle_path, cruise_mps, *, decision_log=None):
    """Replace task.planner by the learned planner, carrying over any goal already locked."""
    bundle, policy = load_bundle(bundle_path, task.device)
    old = task.planner
    planner = LearnedNBVPlanner(task.mission_cfg, old.surface_normals, task.num_envs, task.device, policy=policy,
                                bundle=bundle, task=task, cruise_mps=cruise_mps, decision_log=decision_log)
    for name in ("goal_direction", "goal_index", "goal_reached_event", "_patrol_active", "_patrol_covered"):
        getattr(planner, name).copy_(getattr(old, name))
    task.planner = planner
    meta = planner.metadata
    meta["chooser_bundle"] = str(Path(bundle_path).resolve())
    meta["chooser_bundle_sha256"] = _sha256(bundle_path)
    return planner, meta
