"""Fly a viewpoint policy (BC or PPO from learn.py) with the team's flight stack: the policy chooses each next viewpoint
of one atlas episode, and the unchanged Scripted controller flies there.

install_policy(task, spec) replaces task.planner with PolicyPlanner, as the PPO viewpoint chooser does
(autonomous.nbv_chooser.planner); only the choice of the next goal changes. Approach, shell cruise, attitude,
keep-out recovery, aborts, retreat and return are the team's code, and every step counts toward the flight's safety
statistics as for any controller.

The episode is the evaluation episode of the spec's seed, exactly as learn.evaluate plays it: its candidate atlas
poses, its hidden-attitude rotation and its start pose. Travel in the policy's observation is the atlas arc model;
the log records the flown arc beside it. What the policy reads at each viewpoint depends on image_source:
- "atlas" (default): the atlas image of the goal pose under the spec's renderer (raster, rt or pt), segmented by the
  spec's perception model beforehand (the atlas features). The decisions then equal learn.evaluate's.
- "capture": the flight's own image at the viewpoint it reached. On arrival the planner raises capture_requested;
  the flight adapter captures that step (Group 2 capture, real-time and path-traced renders of the same pose) and
  passes the frame to take_view, which segments the spec's stream (rt: realtime_rgb, pt: pathtraced_rgb) with the
  perception checkpoint and writes the 24 features over the atlas features of that candidate before the policy
  decides. The policy reads only the features of viewpoints it has taken, so every image it reads is the flight's own.

Sequence:
- reset and install: the goal is the episode's start pose; the approach and the first cruise fly there.
- arrival: within tolerance_deg of the goal, in INSPECT, held for dwell_s. Each arrival takes the view (at once, or
  through the capture); if the episode is not over, the policy's next choice is applied to the episode (budget,
  coverage) and becomes the goal. When no candidate is left within the budget, the log records the end, and then
  after_end decides: "hold" (default) keeps the goal at the last viewpoint until the flight ends; "nbv" hands every
  later goal to the team's Total NBV choice (NBVPlanner, this class's parent, as scripted flights fly it), so the
  flight goes on covering the viewing directions the mission's coverage counts instead of parking at the last view.
- any other goal request from the environment (initial, after an abort's return, a recovery, a coverage cycle)
  re-locks the current goal: only arrivals advance the episode. After the end with "nbv", the NBV choice serves it.

The spec is a JSON file (schema SPEC_SCHEMA): atlas, model, variant, policy, episode_seed; optional dwell_s,
tolerance_deg (default: the mission's nbv_goal_tolerance_deg), image_source and after_end (AFTER_END, default
"hold"); image_source "capture" also needs checkpoint (the perception model's snapshot, or the JSON manifest of a
flip-averaged ensemble, segmenters.py) and a variant of rt or pt. policy is one checkpoint or a list of them: a seed
ensemble (policy.PolicyEnsemble) chooses the argmax of its members' mean probabilities, as learn.py evaluate does with
several --policy files; its members must read the same episodes.

The mission's task and choice can differ from the policy's training (Gwen, 2026-11-06: the shortest flights with the
most coverage): candidates (how many atlas poses an episode offers; every pose with the atlas's size) and
travel_budget_m replace the trained settings, and chooser picks among the policy's likely candidates by distance as
learn.py evaluate does, one of {"near_ratio": r}, {"distance_weight": w} or {"tour_horizon": h} (learn.near_choice,
distance_choice, tour_choice). The set policy reads each candidate on its own, so any number of candidates fits it.
"""
from __future__ import annotations

from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path

import torch

from autonomous.environment.definitions import MissionPhase
from autonomous.environment.nbv_planner import NBVPlanner
from autonomous.viewpoint_policy.atlas import CLASSES, Atlas, mask_features
from autonomous.viewpoint_policy.env import EpisodeSettings, ViewpointEpisodes, floor_features
from autonomous.viewpoint_policy.policy import PolicyEnsemble, SetPolicy

SPEC_SCHEMA = "jwst-viewpoint-flight-v1"
REQUIRED = ("atlas", "model", "variant", "policy", "episode_seed")
DEFAULT_DWELL_S = 3.0
STANDOFF_TOLERANCE_M = 0.05          # the atlas images were rendered at its standoff; the flight must fly the same shell
IMAGE_SOURCES = ("atlas", "capture")
AFTER_END = ("hold", "nbv")          # after the episode's end: keep the last viewpoint, or the NBV choice
CHOOSERS = ("near_ratio", "distance_weight", "tour_horizon")    # how learn.py evaluate weighs distance
# variant -> the Group 2 capture record key of that renderer's image (interface/group2/perception_gate STREAM_KEYS)
CAPTURE_KEYS = {"rt": "realtime_rgb", "pt": "pathtraced_rgb"}


def _sha256(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def angle_rad(a: torch.Tensor, b: torch.Tensor) -> float:
    """The angle between two directions, as atan2(|a x b|, a . b) of the float64 unit vectors: exact near 0, where
    acos of a dot product is not (a float32 'unit' vector repeated at rest would read about 1e-4 rad per step)."""
    a = a.detach().to(torch.float64)
    b = b.detach().to(torch.float64)
    a, b = a / a.norm().clamp_min(1e-12), b / b.norm().clamp_min(1e-12)
    return math.atan2(float(torch.linalg.cross(a, b).norm()), float(a @ b))


def policy_paths(spec) -> list[str]:
    """The spec's policy as a list: its one checkpoint, or the members of a seed ensemble."""
    paths = [spec["policy"]] if isinstance(spec["policy"], str) else spec["policy"]
    if not (isinstance(paths, list) and paths and all(isinstance(path, str) for path in paths)):
        raise ValueError("policy must be a checkpoint path or a non-empty list of them (a seed ensemble)")
    return list(paths)


def read_spec(path) -> dict:
    """The flight spec with its defaults; refuse a missing key, another schema or a missing file."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("schema") != SPEC_SCHEMA:
        raise ValueError(f"{path} is not a viewpoint flight spec ({SPEC_SCHEMA})")
    missing = [key for key in REQUIRED if key not in spec]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    spec = {"dwell_s": DEFAULT_DWELL_S, "tolerance_deg": None, "image_source": "atlas", "after_end": "hold",
            "candidates": None, "travel_budget_m": None, "chooser": None, **spec}
    if spec["image_source"] not in IMAGE_SOURCES:
        raise ValueError(f"image_source must be one of {IMAGE_SOURCES}")
    if spec["after_end"] not in AFTER_END:
        raise ValueError(f"after_end must be one of {AFTER_END}, not {spec['after_end']!r}")
    files = ("atlas", "policy", "checkpoint") if spec["image_source"] == "capture" else ("atlas", "policy")
    for key in files:
        if key not in spec:
            raise ValueError(f"{path} lacks {key}, which image_source {spec['image_source']!r} needs")
        for name in policy_paths(spec) if key == "policy" else [spec[key]]:
            if not Path(name).is_file():
                raise FileNotFoundError(f"{key} file missing: {name}")
    if spec["image_source"] == "capture" and spec["variant"] not in CAPTURE_KEYS:
        raise ValueError(f"A captured image is one of {tuple(CAPTURE_KEYS)}, not {spec['variant']!r}")
    if not (math.isfinite(float(spec["dwell_s"])) and float(spec["dwell_s"]) >= 0):
        raise ValueError("dwell_s must be a non-negative number of seconds")
    if spec["tolerance_deg"] is not None and not 0 < float(spec["tolerance_deg"]) < 90:
        raise ValueError("tolerance_deg must be between 0 and 90 degrees")
    if spec["candidates"] is not None and not (isinstance(spec["candidates"], int) and spec["candidates"] >= 2):
        raise ValueError("candidates must be a whole number of at least 2 atlas poses")
    budget = spec["travel_budget_m"]
    if budget is not None and not (isinstance(budget, (int, float)) and math.isfinite(budget) and budget > 0):
        raise ValueError("travel_budget_m must be a positive number of metres")
    chooser = spec["chooser"]
    if chooser is not None:
        if not (isinstance(chooser, dict) and len(chooser) == 1 and set(chooser) <= set(CHOOSERS)):
            raise ValueError(f"chooser must be one of {{name: value}} with name in {CHOOSERS}")
        (name, value), = chooser.items()
        number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        valid = ((name == "near_ratio" and number and 0 < value <= 1)
                 or (name == "distance_weight" and number and value > 0)
                 or (name == "tour_horizon" and isinstance(value, int) and value >= 2))
        if not valid:
            raise ValueError(f"chooser {name} {value!r}: near_ratio in (0, 1], distance_weight above 0, "
                             "tour_horizon of at least 2")
    return spec


def episode_settings(trained: dict, variant: str) -> EpisodeSettings:
    """The policy's training settings with the flight's renderer as the only variant and the default reward (older
    checkpoints lack keys added since; those take their defaults)."""
    known = {field.name for field in fields(EpisodeSettings)}
    values = {key: value for key, value in trained.items() if key in known}
    values["variants"] = (variant,)
    values["noise"] = None                   # training-only feature noise: a flight reads its features as they are
    values["reward"] = "parts"               # the reward trains a policy; a flight reads images and state only
    values["budget_range"] = None            # training-only budgets: a flight flies one budget
    return EpisodeSettings(**values)


class PolicyPlanner(NBVPlanner):
    """NBVPlanner whose goals are one viewpoint-policy episode's choices; one flight (num_envs 1)."""

    def __init__(self, cfg, surface_normals, num_envs, device, *, task, policy, episodes, seed, dwell_s,
                 tolerance_deg, decision_log=None, view_reader=None, after_end="hold", chooser=None):
        """view_reader(frame) -> (family-id mask, record) reads a capture (image_source "capture"); None reads the
        atlas features (image_source "atlas"). after_end (AFTER_END): what chooses the goals after the episode.
        chooser ({name: value}, name in CHOOSERS, or None: the most likely): how a choice weighs distance."""
        super().__init__(cfg, surface_normals, num_envs, device)
        if num_envs != 1:
            raise ValueError("A viewpoint-policy flight flies one vehicle (num_envs 1)")
        if after_end not in AFTER_END:
            raise ValueError(f"after_end must be one of {AFTER_END}, not {after_end!r}")
        self.after_end = after_end
        self.chooser = dict(chooser) if chooser else None
        self.task, self.policy, self.episodes, self.seed = task, policy, episodes, int(seed)
        self.tolerance_deg = float(tolerance_deg)
        self.dwell_steps = max(1, round(float(dwell_s) / float(cfg.dt_s)))
        self.standoff_m = float(cfg.standoff_m)
        self.view_reader = view_reader
        self._log = Path(decision_log) if decision_log else None
        self._start_episode()

    # ----------------------------------------------------------------------------------------------------
    # Episode state
    # ----------------------------------------------------------------------------------------------------
    def _start_episode(self) -> None:
        self.episodes.reset([self.seed])
        self.target = 0                       # the candidate flown to: the start pose first
        self.started = self.finished = False
        self.held = 0
        self.locked_step = 0
        self.flown_m = 0.0                    # arc flown on the shell since the episode's start pose
        self.flown_since_m = 0.0
        self._last_radial = None
        self._covered = None                  # the flight's covered patches at the latest step (mission-aware policies)
        self.decisions = 0
        self.capture_requested = False        # read by the flight adapter: capture this step for take_view
        self._pending_angle = None

    def reset(self, env_ids) -> None:
        super().reset(env_ids)
        self._start_episode()

    def _pose(self, candidate: int) -> int:
        return int(self.episodes.subset[0, candidate])

    def _lock(self, env_ids) -> None:
        direction = self.episodes.cand_directions[0, self.target].to(self.goal_direction)
        self.goal_direction[env_ids] = direction
        self.goal_index[env_ids] = self._pose(self.target)

    # ----------------------------------------------------------------------------------------------------
    # Planner interface
    # ----------------------------------------------------------------------------------------------------
    def _nbv_after_end(self) -> bool:
        return self.finished and self.after_end == "nbv"

    def select_and_lock_goal(self, env_ids, radial, covered) -> None:
        """Every goal request re-locks the current viewpoint; only arrivals advance the episode. After the end with
        after_end "nbv", the team's NBV choice serves the request."""
        if self._nbv_after_end():
            super().select_and_lock_goal(env_ids, radial, covered)
            return
        self._lock(env_ids)

    def update_locked_goal(self, radial, covered, phase, exclude=None) -> None:
        """Track the flown arc, detect arrival with its dwell, and choose the next viewpoint on arrival. After the end
        with after_end "nbv", the team's NBV planner checks and re-chooses the goal as in a scripted flight."""
        self.goal_reached_event.zero_()
        unit = radial[0].detach().to(torch.float64)
        if self._last_radial is not None and self.started:
            arc = angle_rad(unit, self._last_radial) * self.standoff_m
            self.flown_m += arc
            self.flown_since_m += arc
        self._last_radial = unit
        if getattr(self.episodes, "mission_on", False):
            self._covered = covered[0].detach().clone()
        if self._nbv_after_end():
            super().update_locked_goal(radial, covered, phase, exclude)
            return
        inspecting = int(phase[0]) == int(MissionPhase.INSPECT) and not (exclude is not None and bool(exclude[0]))
        angle = math.degrees(angle_rad(unit, self.goal_direction[0]))
        if self.capture_requested or not inspecting or angle > self.tolerance_deg:
            self.held = 0
            return
        self.held += 1
        if self.held < self.dwell_steps:
            return
        self.held = 0
        if self.finished:
            return
        self.goal_reached_event[0] = True
        if self.view_reader is None:
            self._arrive(angle, {"image": "atlas"})
        else:
            self.capture_requested, self._pending_angle = True, angle

    def take_view(self, frame) -> None:
        """The flight's capture at the viewpoint reached: its features replace the candidate's, then the arrival."""
        if not self.capture_requested:
            return
        mask, record = self.view_reader(frame)
        features = floor_features(mask_features(mask)[None], self.episodes.settings.feature_floor)[0]
        self.episodes.cand_features[0, self.target] = torch.as_tensor(
            features, dtype=self.episodes.cand_features.dtype, device=self.episodes.cand_features.device)
        self.capture_requested = False
        self._arrive(self._pending_angle, {**record, "features": [round(float(v), 6) for v in features]})

    def _arrive(self, angle_deg: float, view: dict) -> None:
        """The view at the current goal is taken: start the episode or apply the next choice, or end it."""
        step = int(self.task.step_count[0]) if hasattr(self.task, "step_count") else 0
        event = "decision" if self.started else "start"
        self.started = True
        record = {"event": event, "flight_step": step, "time_s": round(step * float(self.cfg.dt_s), 2),
                  "candidate": self.target, "atlas_pose": self._pose(self.target),
                  "arrival_angle_deg": round(angle_deg, 3), "flown_arc_m": round(self.flown_since_m, 3),
                  "goal_age_s": round((step - self.locked_step) * float(self.cfg.dt_s), 2), "view": view}
        self.flown_since_m = 0.0
        if bool(self.episodes.done[0]):
            self.finished = True
            self._write({**record, **self._episode_record(), "event": "end", "after_end": self.after_end})
            return
        if getattr(self.episodes, "mission_on", False) and self._covered is not None:
            # A mission-aware policy reads the mission's coverage: the flight's own patches seen so far, not the
            # episode's arc model of them.
            self.episodes.mission_covered[0] = self._covered.to(self.episodes.mission_covered.device)
        glob, cand, mask = self.episodes.observe()
        with torch.inference_mode():
            action = self._choose(glob, cand, mask)
        self.episodes.step(action)
        self.target = int(action[0])
        self.locked_step = step
        self.decisions += 1
        self._lock(torch.zeros(1, dtype=torch.long, device=self.goal_direction.device))
        self._write({**record, **self._episode_record(), "next_candidate": self.target,
                     "next_atlas_pose": self._pose(self.target)})

    def _choose(self, glob, cand, mask):
        """The next candidate: the policy's most likely, or learn.py evaluate's choice by distance (chooser)."""
        if not self.chooser:
            return self.policy.act(glob, cand, mask)
        from autonomous.viewpoint_policy import learn

        (name, value), = self.chooser.items()
        choose = {"near_ratio": learn.near_choice, "distance_weight": learn.distance_choice,
                  "tour_horizon": learn.tour_choice}[name]
        return choose(self.episodes, self.policy.probabilities(glob, cand, mask), mask, value)

    def _episode_record(self) -> dict:
        regions = self.episodes.region_coverage()[0]
        return {"views": int(self.episodes.steps[0]), "coverage": round(float(regions.mean()), 6),
                **{f"coverage_{name}": round(float(regions[r]), 6) for r, name in enumerate(CLASSES)},
                "atlas_travel_m": round(float(self.episodes.travel[0]), 3),
                "budget_left_m": round(float(self.episodes.budget[0]), 3), "flown_total_m": round(self.flown_m, 3),
                "episode_done": bool(self.episodes.done[0]),
                **({"mission_coverage": round(float(self.episodes.mission_coverage()[0]), 6)}
                   if getattr(self.episodes, "mission_tracked", False) else {})}

    def _write(self, record: dict) -> None:
        if self._log is None:
            return
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with self._log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"seed": self.seed, **record}) + "\n")


def capture_reader(checkpoint, key, device=None):
    """view_reader for image_source "capture": the frame's image under key, segmented by the checkpoint (G2_benchmark's
    own loader and preprocessing, as interface/group2/live_wrapper and the perception gate use them), or by the
    flip-averaged ensemble an ensemble manifest lists (segmenters.load_segmenter)."""
    from G2_benchmark.dataset.images import decode_rgb

    from autonomous.viewpoint_policy.segmenters import load_segmenter

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    segmenter = load_segmenter(checkpoint, device)
    if tuple(segmenter.names[1:len(CLASSES) + 1]) != CLASSES:
        raise ValueError(f"{checkpoint}: family ids {segmenter.names} differ from the policy's {CLASSES}")

    def read(frame):
        path = Path(frame[key])
        mask = segmenter(decode_rgb(path))["mask"]
        return mask, {"image": str(path), "image_sha256": _sha256(path), "frame_id": frame.get("frame_id"),
                      "stream": key}
    return read


def install_policy(task, spec_path, *, decision_log=None, view_reader=None):
    """Replace task.planner by a PolicyPlanner for the spec's episode; return (planner, metadata). view_reader replaces
    the capture reader of image_source "capture" (tests)."""
    spec = read_spec(spec_path)
    atlas = Atlas.load(spec["atlas"])
    cfg = task.mission_cfg
    if abs(float(atlas.standoff_m) - float(cfg.standoff_m)) > STANDOFF_TOLERANCE_M:
        raise ValueError(f"The atlas was rendered at {atlas.standoff_m:.3f} m and the mission flies "
                         f"{float(cfg.standoff_m):.3f} m; the images would not be the flight's")
    paths = policy_paths(spec)
    blobs = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    members = [SetPolicy.from_checkpoint(blob).eval() for blob in blobs]
    trained = [dict(blob.get("provenance", {}).get("settings", {})) for blob in blobs]
    settings = episode_settings(trained[0], spec["variant"])
    for path, other in zip(paths[1:], trained[1:]):
        if episode_settings(other, spec["variant"]) != settings:
            raise ValueError(f"{path} was trained on other episodes than {paths[0]}; a seed ensemble's members must "
                             f"read the same episodes")
    overrides = {key: spec[key] for key in ("candidates", "travel_budget_m") if spec[key] is not None}
    settings = replace(settings, **overrides)                    # the mission's task, when it is not the training's
    policy = members[0] if len(members) == 1 else PolicyEnsemble(members)
    other_mission = (settings.mission_patches != int(cfg.coverage_patches)
                     or abs(settings.mission_half_angle_deg - float(cfg.coverage_half_angle_deg)) > 1e-9)
    if settings.mission_weight > 0 and other_mission:
        raise ValueError(f"The policy learned a mission coverage of {settings.mission_patches} patches at "
                         f"{settings.mission_half_angle_deg} deg; this mission counts {cfg.coverage_patches} at "
                         f"{cfg.coverage_half_angle_deg} deg")
    episodes = ViewpointEpisodes(atlas, spec["model"], settings, "cpu")
    for path, member in zip(paths, members):
        if (member.global_size, member.candidate_size) != (episodes.global_size, episodes.candidate_size):
            raise ValueError(f"The policy {path} reads {member.global_size} + {member.candidate_size} inputs; its "
                             f"settings give {episodes.global_size} + {episodes.candidate_size}")
    tolerance = float(spec["tolerance_deg"]) if spec["tolerance_deg"] is not None else float(cfg.nbv_goal_tolerance_deg)
    capture = spec["image_source"] == "capture"
    if capture and view_reader is None:
        view_reader = capture_reader(spec["checkpoint"], CAPTURE_KEYS[spec["variant"]])
    old = task.planner
    planner = PolicyPlanner(cfg, old.surface_normals, task.num_envs, task.device, task=task, policy=policy,
                            episodes=episodes, seed=int(spec["episode_seed"]), dwell_s=float(spec["dwell_s"]),
                            tolerance_deg=tolerance, decision_log=decision_log,
                            view_reader=view_reader if capture else None, after_end=spec["after_end"],
                            chooser=spec["chooser"])
    planner._lock(torch.zeros(1, dtype=torch.long, device=planner.goal_direction.device))
    task.planner = planner
    images = (f"the flight's own {CAPTURE_KEYS[spec['variant']]} capture at the viewpoint reached, segmented in flight"
              if capture else "atlas renders at the goal pose (prerendered), segmented by the perception model")
    single = isinstance(spec["policy"], str)                 # the record keeps the spec's form: one file or a list
    policy_files = [str(Path(path).resolve()) for path in paths]
    policy_digests = [_sha256(path) for path in paths]
    meta = {"view_planner": "viewpoint_policy", "inspection_controller": "scripted", "policy_consumes_images": True,
            "images": images, "viewpoint_image_source": spec["image_source"],
            "viewpoint_spec": str(Path(spec_path).resolve()), "viewpoint_atlas": str(Path(spec["atlas"]).resolve()),
            "viewpoint_atlas_sha256": _sha256(spec["atlas"]), "viewpoint_model": spec["model"],
            "viewpoint_variant": spec["variant"],
            "viewpoint_policy": policy_files[0] if single else policy_files,
            "viewpoint_policy_sha256": policy_digests[0] if single else policy_digests,
            "viewpoint_episode_seed": int(spec["episode_seed"]),
            "viewpoint_settings": asdict(settings), "viewpoint_dwell_s": float(spec["dwell_s"]),
            "viewpoint_tolerance_deg": tolerance, "viewpoint_after_end": spec["after_end"],
            "viewpoint_candidates": settings.candidates, "viewpoint_travel_budget_m": settings.travel_budget_m,
            "viewpoint_chooser": spec["chooser"],
            "viewpoint_mission_weight": settings.mission_weight,
            "inference": "deterministic"}
    if capture:
        meta.update(viewpoint_checkpoint=str(Path(spec["checkpoint"]).resolve()),
                    viewpoint_checkpoint_sha256=_sha256(spec["checkpoint"]))
        if Path(spec["checkpoint"]).suffix == ".json":         # an ensemble: the manifest names its members
            from autonomous.viewpoint_policy.segmenters import read_manifest

            meta["viewpoint_checkpoint_members"] = [
                {"path": str(Path(member).resolve()), "sha256": _sha256(member)}
                for member in read_manifest(spec["checkpoint"])["members"]]
    return planner, meta
