"""Our viewpoint policy as the chooser of Christian's mission loop (oa/loop_vp.py), so his controller, supervisor,
clearance guard, capture ledger and scoring fly our image-reading policy (NAV_INTEGRATION_PLAN step 4; Gwen,
2026-11-06: our own file, his loop left as it is).

His controller asks its producer for probabilities over 194 actions (his 192 views; 192 captures at the view just
reached; 193 returns home) whenever a decision is due: the first after the acquisition, then after each arrival and
after each committed capture; his ledger dispatches their argmax (first index on ties). VPProducer keeps one episode
of his task (cnav_env.CnavEpisodes, the episodes our policies train on) in step with the mission:
- first decision: the episode starts at the view nearest the inspector's estimated position (training episodes start
  at a view already taken; the acquisition is not modelled), and that view is dispatched;
- at the view last dispatched, reached and not captured yet: the capture (192);
- take_view(view, rgb), which the loop calls with each committed science image: the image is segmented by the
  policy's own segmenter and its 24 features replace that view's, as the policy reads only views it has taken;
- otherwise: the policy's choice among the views the episode admits (time and decisions left, return home included),
  applied to the episode at once (its budget and coverage, as learn.evaluate plays it), or the return (193) when it
  admits none; his loop's return rule still applies on top. A view abandoned before arrival (his skip rule after a
  back-off) stays visited in the episode, and the next decision chooses again.
The probabilities are the policy's softmax over the admitted views (a seed ensemble: the mean of its members'); the
deterministic decisions are one-hot. Each forward's receipt is the sha256 of its decision record.
"""
from __future__ import annotations

from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from autonomous.viewpoint_policy.atlas import CLASSES, mask_features
from autonomous.viewpoint_policy.env import EpisodeSettings, floor_features
from autonomous.viewpoint_policy.policy import PolicyEnsemble, SetPolicy
from cnav_env import CnavEpisodes, cnav_atlas, load_features
from cnav_task import Task

VIEWS = 192                         # his task: actions 0-191 fly to a view, 192 captures, 193 returns home


def episode_settings(trained: dict, variant: str) -> EpisodeSettings:
    """The policy's training settings with the mission's images as the only variant and no training-only noise."""
    known = {field.name for field in fields(EpisodeSettings)}
    values = {key: value for key, value in trained.items() if key in known}
    values.update(variants=(variant,), noise=None, reward="parts")
    return EpisodeSettings(**values)


class VPProducer:
    def __init__(self, task: Task, episodes: CnavEpisodes, policy, segmenter, *, seed: int, position, last_view):
        """position() is the inspector's estimated position (J frame) at the first decision; last_view() the view his
        actor last arrived at (None before the first); segmenter(rgb) -> {"mask": family ids, 0 background}."""
        self.views = int(episodes.atlas.size)              # his task: VIEWS (the loop checks it)
        self.capture, self.go_home, self.actions = self.views, self.views + 1, self.views + 2
        self.task, self.episodes, self.segment = task, episodes, segmenter
        self.policy = policy if isinstance(policy, PolicyEnsemble) else PolicyEnsemble([policy])
        self.seed, self.position, self.last_view = int(seed), position, last_view
        self.state = {"forwards": 0}
        self.started, self.dispatched, self.captured, self.records = False, None, set(), []

    def candidate(self, view: int) -> int:
        """The episode's candidate index of his view."""
        return int(torch.nonzero(self.episodes.subset[0] == int(view))[0, 0])

    def __call__(self, observation_f32_LE, *, control_tick=None, nav_identity=None) -> dict:
        probabilities, action, why = self._decide()
        p = np.asarray(probabilities, dtype=np.float64)
        p32 = (p / p.sum()).astype("<f4")
        if int(np.argmax(p32)) != action:                 # his ledger dispatches the argmax, first index on ties
            raise RuntimeError(f"decision {action} is not the argmax of its probabilities")
        record = {"forward": self.state["forwards"], "control_tick": control_tick, "action": int(action),
                  "why": why, "probability": float(p32[action]), "views_taken": sorted(self.captured)}
        self.records.append(record)
        self.state["forwards"] += 1
        receipt = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8") + p32.tobytes()).hexdigest()
        return {"probabilities_f32_LE": p32.tobytes(), "forward_receipt_sha256": receipt}

    def _decide(self):
        def one_hot(action):
            p = np.zeros(self.actions)
            p[action] = 1.0
            return p
        if not self.started:
            offsets = np.asarray(self.task.positions, dtype=float) - np.asarray(self.position(), dtype=float)
            start = int(np.argmin(np.linalg.norm(offsets, axis=1)))
            self.episodes.reset([self.seed], first=[start])
            self.started, self.dispatched = True, start
            return one_hot(start), start, "start: the view nearest the inspector"
        if self.dispatched is not None and self.last_view() == self.dispatched and self.dispatched not in self.captured:
            return one_hot(self.capture), self.capture, f"capture at view {self.dispatched}"
        if bool(self.episodes.done[0]):
            return one_hot(self.go_home), self.go_home, "the episode admits no view: return"
        glob, cand, mask = self.episodes.observe()
        candidates = self.policy.probabilities(glob, cand, mask)[0].double().cpu().numpy()          # (K,)
        p = np.zeros(self.actions)
        p[self.episodes.subset[0].cpu().numpy()] = candidates
        action = int(np.argmax(p.astype("<f4")))
        self.episodes.step(torch.as_tensor([self.candidate(action)], device=self.episodes.device))
        self.dispatched = action
        return p, action, "policy"

    def take_view(self, view: int, rgb) -> list[float]:
        """The committed science image of the view last dispatched: its features replace the view's own."""
        if int(view) != self.dispatched:
            raise ValueError(f"a capture of view {view}, but view {self.dispatched} was dispatched")
        features = floor_features(mask_features(self.segment(rgb)["mask"])[None],
                                  self.episodes.settings.feature_floor)[0]
        k = self.candidate(view)
        self.episodes.cand_features[0, k] = torch.as_tensor(
            features, dtype=self.episodes.cand_features.dtype, device=self.episodes.cand_features.device)
        self.captured.add(int(view))
        return [round(float(v), 6) for v in features]


def build_producer(atlas_dir: Path, features: Path, model: str, policies, segmenter_checkpoint: Path, *,
                   seed: int, position, last_view, variant: str = "raster", device: str = "cpu",
                   segmenter=None) -> VPProducer:
    """A VPProducer from his atlas folder, the features npz the policy trained on (only views it has not taken read
    them, and the policy reads none of those), its policy checkpoints (several: a seed ensemble) and its segmenter
    (a snapshot or an ensemble manifest, segmenters.load_segmenter)."""
    task = Task(Path(atlas_dir))
    blobs = [torch.load(path, map_location=device, weights_only=False) for path in policies]
    members = [SetPolicy.from_checkpoint(blob).to(device).eval() for blob in blobs]
    trained = [dict(blob.get("provenance", {}).get("settings", {})) for blob in blobs]
    settings = episode_settings(trained[0], variant)
    if any(episode_settings(t, variant) != settings for t in trained[1:]):
        raise ValueError("a seed ensemble's members must read the same episodes")
    episodes = CnavEpisodes(task, cnav_atlas(task, load_features(Path(features))), model, settings, device)
    for path, member in zip(policies, members):
        if (member.global_size, member.candidate_size) != (episodes.global_size, episodes.candidate_size):
            raise ValueError(f"{path} reads {member.global_size} + {member.candidate_size} inputs, these episodes "
                             f"give {episodes.global_size} + {episodes.candidate_size}")
    if segmenter is None:
        from autonomous.viewpoint_policy.segmenters import load_segmenter
        segmenter = load_segmenter(segmenter_checkpoint, device)
        if tuple(segmenter.names[1:len(CLASSES) + 1]) != CLASSES:
            raise ValueError(f"{segmenter_checkpoint}: family ids {segmenter.names} differ from the policy's {CLASSES}")
    policy = members[0] if len(members) == 1 else PolicyEnsemble(members)
    return VPProducer(task, episodes, policy, segmenter, seed=seed, position=position, last_view=last_view)
