"""Train and evaluate viewpoint policies on an atlas: behaviour cloning of the truth-informed expert with DAgger, PPO
fine-tuning from the cloned policy, and paired evaluation under any image variant.

Training episodes use seeds from TRAIN_SEEDS and evaluation episodes from EVAL_SEEDS, disjoint ranges, so no evaluated
episode (subset, rotation, start) was ever trained on. Everything is seeded and deterministic on the CPU; on CUDA the
data and episodes are identical and only floating-point reduction order may differ.

Large tasks (every atlas pose a candidate) hold (episodes, candidates, candidates) arrays in each environment pass;
--chunk plays the same episodes that many at a time, so memory follows the chunk rather than the batch (0, the
default, plays them all at once). --feature-noise (a FeatureNoise JSON) applies to the training commands only.
--inspection (an InspectionEvidence, inspection.py) adds Christian's geometric and accepted coverage, per component
and against his targets, to every evaluated episode (evaluate and expert; it changes no episode). --reward geometric
or christian trains on his ledgers instead of the 8-part coverage (the reward and the expert; it needs --inspection).
--critic truth gives PPO a value function that also reads the truth the policy never sees (policy.TruthCritic: the
true reward coverage so far and each candidate's true new reward), an asymmetric actor-critic; the policy still
chooses from images and state alone, and its checkpoint holds the policy only. The default, shared, keeps the
policy's own value head.
Path efficiency (env.py): --early-weight makes coverage gained early in the travel budget count more (training: the
reward and the expert), --expert-lookahead 2 gives BC a two-view expert, and --near-ratio r (evaluate) flies to the
nearest candidate whose probability is at least r times the most likely one's, a choice made without retraining
(0, the default: the most likely). Every evaluated episode also records its scores at EVAL_CHECKPOINTS shares of the
travel budget (coverage_at_<percent>, and with --inspection the ledgers' geometric_coverage_at_<percent> and
accepted_coverage_at_<percent>), so how fast a policy covers can be compared, not only where it ends.
Shorter paths, second set (Gwen, 2026-11-06): --distance-weight w (evaluate) trades log probability for metres,
--tour-horizon h (evaluate) flies the first view of the shortest path through the h most likely candidates (one of
these or --near-ratio at a time), --backtrack-weight b charges moves that double back (training: the reward and the
expert), and --budget-range LO HI draws each training episode's budget (bc and ppo only).

CLI (from the package root):
    python -m autonomous.viewpoint_policy.learn bc --atlas A --model M --variants raster ... --out RUN
    python -m autonomous.viewpoint_policy.learn ppo --atlas A --model M --variants raster ... --init RUN/bc.pt --out RUN
    python -m autonomous.viewpoint_policy.learn evaluate --atlas A --model M --variants pt --policy RUN/ppo.pt \
        --episodes 1000 --out EVAL.csv
    (evaluate with several --policy files: a seed ensemble, the mean of their action probabilities)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.viewpoint_policy.atlas import CLASSES, Atlas
from autonomous.viewpoint_policy.env import REWARDS, EpisodeSettings, FeatureNoise, ViewpointEpisodes
from autonomous.viewpoint_policy.inspection import InspectionEvidence
from autonomous.viewpoint_policy.policy import PolicyEnsemble, SetPolicy, TruthCritic


TRAIN_SEEDS = 0
EVAL_SEEDS = 10_000_000
BC_DEFAULTS = {"iterations": 6, "episodes": 1024, "epochs": 4, "batch": 512, "lr": 1e-3, "hidden": 128}
PPO_DEFAULTS = {"updates": 150, "episodes": 512, "epochs": 4, "batch": 2048, "lr": 1e-4, "clip": 0.2,
                "value_coef": 0.5, "entropy_coef": 0.003, "gae_lambda": 0.95, "target_kl": 0.02, "critic_warmup": 5,
                "grad_clip": 0.5, "critic": "shared"}
CRITICS = ("shared", "truth")          # the policy's own value head, or TruthCritic (asymmetric, training only)
EVAL_CHECKPOINTS = (0.25, 0.5, 0.75, 0.85)   # shares of the travel budget at which evaluate records the scores


# ========================================================================================================
# ROLLOUTS
# ========================================================================================================
def rollout(env: ViewpointEpisodes, seeds, *, policy: SetPolicy | None = None, beta: float = 1.0,
            sample: bool = False, rng: np.random.Generator | None = None, record: bool = True, chunk: int = 0):
    """Run episodes to the end; return the recorded steps (observations, expert labels, actions) and the episodes.

    Each step acts as the expert with probability beta (per episode and step), otherwise as the policy (greedy, or
    sampled). Every recorded state carries the expert's label, which is what DAgger trains on. chunk > 0 plays the
    episodes that many at a time; the recorded steps then come back on the host.
    """
    seeds = np.asarray(seeds)
    if 0 < chunk < len(seeds):
        rng = rng or np.random.default_rng(0)
        parts = [rollout(env, seeds[start:start + chunk], policy=policy, beta=beta, sample=sample, rng=rng,
                         record=record) for start in range(0, len(seeds), chunk)]
        datas = [{key: value.cpu() for key, value in data.items()} for data, _ in parts if data is not None]
        for start, data in zip(range(0, len(seeds), chunk), datas):
            data["row"] = data["row"] + start                                   # rows of the whole seed list
        data = {key: torch.cat([d[key] for d in datas]) for key in datas[0]} if record and datas else None
        return data, [row for _, results in parts for row in results]
    env.reset(seeds)
    steps = {"glob": [], "cand": [], "mask": [], "expert": [], "action": [], "row": []}
    rng = rng or np.random.default_rng(0)
    while not bool(env.done.all()):
        glob, cand, mask = env.observe()
        expert = env.expert_actions()
        if policy is None or beta >= 1.0:
            action = expert
        else:
            mine = policy.act(glob, cand, mask, greedy=not sample)
            use_expert = torch.as_tensor(rng.random(env.n) < beta, device=env.device)
            action = torch.where(use_expert, expert, mine)
        running = ~env.done
        if record:
            for key, value in (("glob", glob), ("cand", cand), ("mask", mask), ("expert", expert), ("action", action)):
                steps[key].append(value[running])
            steps["row"].append(torch.nonzero(running).flatten())
        env.step(action)
    data = {key: torch.cat(value) for key, value in steps.items()} if record and steps["glob"] else None
    return data, episode_results(env)


def episode_results(env: ViewpointEpisodes) -> list[dict]:
    """One row per episode; poses lists the atlas poses flown, in order (the start pose first)."""
    regions = env.region_coverage().cpu().numpy()
    subset = env.subset.cpu().numpy()
    mission = env.mission_coverage().cpu().numpy() if env.mission_tracked else None
    ledgers = [x.cpu().numpy() for x in env.inspection_coverage()] if env.inspection is not None else None
    return [{"seed": int(env.seeds[n]), "coverage": float(regions[n].mean()), "views": int(env.steps[n]),
             "travel_m": float(env.travel[n]), **{f"coverage_{name}": float(regions[n, r])
                                                    for r, name in enumerate(CLASSES)},
             **({"mission_coverage": float(mission[n])} if mission is not None else {}),
             **(env.inspection.ledger(ledgers[0][n], ledgers[1][n]) if ledgers is not None else {}),
             "poses": " ".join(str(int(subset[n, k])) for k in env.path[n])}
            for n in range(env.n)]


# ========================================================================================================
# BEHAVIOUR CLONING WITH DAGGER
# ========================================================================================================
def train_bc(env: ViewpointEpisodes, *, iterations=BC_DEFAULTS["iterations"], episodes=BC_DEFAULTS["episodes"],
             epochs=BC_DEFAULTS["epochs"], batch=BC_DEFAULTS["batch"], lr=BC_DEFAULTS["lr"],
             hidden=BC_DEFAULTS["hidden"], seed: int = 0, log=print, chunk: int = 0):
    """Iteration 0 records the expert; iteration i records the policy mixed with the expert at beta = 0.5^i."""
    torch.manual_seed(seed)
    policy = SetPolicy(hidden, env.global_size, env.candidate_size).to(env.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.default_rng([seed, 1])
    dataset, history = None, []
    for iteration in range(iterations + 1):
        beta = 0.5 ** iteration
        seeds = TRAIN_SEEDS + seed * 1_000_000 + iteration * episodes + np.arange(episodes)
        data, results = rollout(env, seeds, policy=None if iteration == 0 else policy, beta=beta, rng=rng,
                                chunk=chunk)
        data = {key: value.cpu() for key, value in data.items() if key != "row"}   # host memory; batches move
        dataset = data if dataset is None else {key: torch.cat([dataset[key], data[key]]) for key in data}
        loss = _fit(policy, optimizer, dataset, epochs=epochs, batch=batch, rng=rng)
        agreement = _agreement(policy, dataset)
        history.append({"iteration": iteration, "beta": beta, "samples": int(len(dataset["expert"])), "loss": loss,
                        "train_agreement": agreement,
                        "rollout_coverage": float(np.mean([r["coverage"] for r in results]))})
        log(f"[bc] iteration {iteration} beta {beta:.3f} samples {history[-1]['samples']} loss {loss:.4f} "
            f"agreement {agreement:.3f} rollout coverage {history[-1]['rollout_coverage']:.4f}")
    return policy, history


def _fit(policy, optimizer, data, *, epochs, batch, rng) -> float:
    policy.train()
    device = next(policy.parameters()).device
    count, losses = len(data["expert"]), []
    for _ in range(epochs):
        order = torch.as_tensor(rng.permutation(count), device=data["expert"].device)
        for start in range(0, count, batch):
            index = order[start:start + batch]
            glob, cand, mask, expert = (data[key][index].to(device) for key in ("glob", "cand", "mask", "expert"))
            logits, _ = policy(glob, cand, mask)
            loss = torch.nn.functional.cross_entropy(logits, expert)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    policy.eval()
    return float(np.mean(losses[-max(1, len(losses) // epochs):]))


def _agreement(policy, data, batch=4096) -> float:
    device = next(policy.parameters()).device
    hits = 0
    with torch.no_grad():
        for start in range(0, len(data["expert"]), batch):
            glob, cand, mask, expert = (data[key][start:start + batch].to(device)
                                        for key in ("glob", "cand", "mask", "expert"))
            hits += int((policy.act(glob, cand, mask) == expert).sum())
    return hits / max(1, len(data["expert"]))


# ========================================================================================================
# PPO FINE-TUNING
# ========================================================================================================
def train_ppo(env: ViewpointEpisodes, policy: SetPolicy, *, seed: int = 0, log=print, chunk: int = 0, **overrides):
    """Clipped PPO on the episode reward (new true coverage), from a cloned policy; a critic warm-up comes first."""
    settings = {**PPO_DEFAULTS, **overrides}
    if settings["critic"] not in CRITICS:
        raise ValueError(f"critic must be one of {CRITICS}, not {settings['critic']!r}")
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 2])
    critic = None
    if settings["critic"] == "truth":                    # asymmetric: a value function that also reads the truth
        critic = TruthCritic(policy.hidden, policy.global_size, policy.candidate_size).to(
            next(policy.parameters()).device)
    trained = list(policy.parameters()) + (list(critic.parameters()) if critic is not None else [])
    optimizer = torch.optim.Adam(trained, lr=settings["lr"])
    critic_optimizer = torch.optim.Adam(critic.parameters() if critic is not None else policy.value.parameters(),
                                        lr=1e-3)
    history = []
    for update in range(settings["critic_warmup"] + settings["updates"]):
        warm = update < settings["critic_warmup"]
        seeds = TRAIN_SEEDS + 500_000_000 + seed * 1_000_000 + update * settings["episodes"] + \
            np.arange(settings["episodes"])
        batch = _ppo_rollout(env, policy, seeds, settings["gae_lambda"], chunk=chunk, critic=critic)
        stats = _ppo_update(policy, critic_optimizer if warm else optimizer, batch, settings, rng, critic_only=warm,
                            critic=critic)
        stats.update(update=update, critic_warmup=warm, coverage=float(batch["final_coverage"].mean()))
        history.append(stats)
        log(f"[ppo] update {update}{' (critic)' if warm else ''} coverage {stats['coverage']:.4f} "
            f"kl {stats['kl']:.4f} entropy {stats['entropy']:.3f} value loss {stats['value_loss']:.4f}")
    return policy, history


def _ppo_rollout(env, policy, seeds, gae_lambda, chunk: int = 0, critic=None) -> dict:
    """Sample every episode to its end; advantages by GAE with gamma 1 over (time, episode) arrays. chunk > 0 plays
    the episodes that many at a time (each chunk's advantages are its own episodes', as without chunks). With a
    critic (TruthCritic) the values are its own, from the observation and the truth it reads, which the steps keep."""
    seeds = np.asarray(seeds)
    if 0 < chunk < len(seeds):
        parts = [_ppo_rollout(env, policy, seeds[start:start + chunk], gae_lambda, critic=critic)
                 for start in range(0, len(seeds), chunk)]
        return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
    env.reset(seeds)
    steps = []
    while not bool(env.done.all()):
        glob, cand, mask = env.observe()
        truth = {}
        with torch.no_grad():
            logits, value = policy(glob, cand, mask)
            if critic is not None:
                truth = {"covered": env.reward_coverage(), "gain": env.candidate_gain()}
                value = critic(glob, cand, mask, truth["covered"], truth["gain"])
            safe = torch.where(mask.any(1, keepdim=True), logits, torch.zeros_like(logits))
            dist = torch.distributions.Categorical(logits=safe)
            action = dist.sample()
            logprob = dist.log_prob(action)
        running = ~env.done
        reward, _ = env.step(torch.where(running, action, torch.zeros_like(action)))
        steps.append({"glob": glob, "cand": cand, "mask": mask, "action": action, "logprob": logprob,
                      "value": value, "reward": reward, "running": running, **truth})
    running = torch.stack([s["running"] for s in steps])                                   # (T, N)
    reward = torch.stack([s["reward"] for s in steps])
    value = torch.stack([s["value"] for s in steps])
    advantage = torch.zeros_like(reward)
    last = torch.zeros_like(reward[0])
    for t in range(len(steps) - 1, -1, -1):
        follows = running[t + 1].float() if t + 1 < len(steps) else torch.zeros_like(last)
        next_value = value[t + 1] if t + 1 < len(steps) else torch.zeros_like(last)
        delta = reward[t] + follows * next_value - value[t]
        last = delta + gae_lambda * follows * last
        advantage[t] = last
    keep = running.reshape(-1)
    kept = ("glob", "cand", "mask", "action", "logprob", "value") + (("covered", "gain") if critic is not None else ())
    flat = {key: torch.cat([s[key] for s in steps])[keep] for key in kept}
    flat["advantage"] = advantage.reshape(-1)[keep]
    flat["returns"] = flat["advantage"] + flat["value"]
    flat["final_coverage"] = env.coverage()
    return flat


def _ppo_update(policy, optimizer, data, settings, rng, *, critic_only, critic=None) -> dict:
    count = len(data["action"])
    advantage = (data["advantage"] - data["advantage"].mean()) / (data["advantage"].std() + 1e-8)
    stats = {"kl": 0.0, "entropy": 0.0, "value_loss": 0.0, "policy_loss": 0.0}
    for _ in range(1 if critic_only else settings["epochs"]):
        order = torch.as_tensor(rng.permutation(count), device=data["action"].device)
        kls = []
        for start in range(0, count, settings["batch"]):
            index = order[start:start + settings["batch"]]
            logits, value = policy(data["glob"][index], data["cand"][index], data["mask"][index])
            if critic is not None:                       # the policy's own value head is not trained then
                value = critic(data["glob"][index], data["cand"][index], data["mask"][index],
                               data["covered"][index], data["gain"][index])
            dist = torch.distributions.Categorical(logits=logits)
            logprob = dist.log_prob(data["action"][index])
            ratio = torch.exp(logprob - data["logprob"][index])
            adv = advantage[index]
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - settings["clip"], 1 + settings["clip"]) * adv).mean()
            value_loss = 0.5 * (value - data["returns"][index]).pow(2).mean()
            entropy = dist.entropy().mean()
            loss = value_loss if critic_only else (policy_loss + settings["value_coef"] * value_loss
                                                   - settings["entropy_coef"] * entropy)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + (list(critic.parameters()) if critic is not None
                                                                        else []), settings["grad_clip"])
            optimizer.step()
            with torch.no_grad():
                kls.append(float((data["logprob"][index] - logprob).mean()))
            stats.update(entropy=float(entropy.detach()), value_loss=float(value_loss.detach()),
                         policy_loss=float(policy_loss.detach()))
        stats["kl"] = float(np.mean(kls))
        if not critic_only and stats["kl"] > settings["target_kl"]:
            break
    return stats


# ========================================================================================================
# EVALUATION
# ========================================================================================================
class Checkpoints:
    """Each episode's scores at EVAL_CHECKPOINTS shares of its travel budget: after every move, the episodes whose
    travel is still within a share write their scores over that share's, so each share ends with the scores after
    the last view within it (the start pose's own when no move fits)."""

    def __init__(self, env: ViewpointEpisodes):
        self.env = env
        self.limits = env.start_budget[:, None] * torch.tensor(EVAL_CHECKPOINTS, device=env.device)[None, :]
        self.values = {name: torch.zeros(env.n, len(EVAL_CHECKPOINTS), device=env.device)
                       for name in self.current()}
        self.update()

    def current(self) -> dict:
        scores = {"coverage": self.env.coverage()}
        if self.env.inspection is not None:                  # the ledgers' means over the components, as reported
            geometric, accepted = self.env.inspection_coverage()
            scores.update(geometric_coverage=geometric.mean(1).float(), accepted_coverage=accepted.mean(1).float())
        return scores

    def update(self) -> None:
        within = self.env.travel[:, None] <= self.limits                                     # (N, shares)
        for name, value in self.current().items():
            self.values[name] = torch.where(within, value[:, None], self.values[name])

    def columns(self) -> list[dict]:
        tables = {name: table.cpu().numpy() for name, table in self.values.items()}
        return [{f"{name}_at_{round(100 * share)}": float(table[n, s]) for name, table in tables.items()
                 for s, share in enumerate(EVAL_CHECKPOINTS)} for n in range(self.env.n)]


def near_choice(env: ViewpointEpisodes, probabilities: torch.Tensor, mask: torch.Tensor, ratio: float) -> torch.Tensor:
    """(N,) the nearest candidate whose probability is at least ratio times the most likely one's (ratio 1: the most
    likely, ties to the nearest)."""
    likely = mask & (probabilities >= ratio * probabilities.max(1, keepdim=True).values)
    cost = env.move_cost()
    return torch.where(likely, -cost, torch.full_like(cost, -1e9)).argmax(1)


def distance_choice(env: ViewpointEpisodes, probabilities: torch.Tensor, mask: torch.Tensor, weight: float
                    ) -> torch.Tensor:
    """(N,) the candidate with the most log probability less weight x its move's metres (weight 0: the most likely)."""
    score = torch.log(probabilities.clamp_min(1e-30)) - weight * env.move_cost()
    return torch.where(mask, score, torch.full_like(score, float("-inf"))).argmax(1)


def tour_choice(env: ViewpointEpisodes, probabilities: torch.Tensor, mask: torch.Tensor, horizon: int) -> torch.Tensor:
    """(N,) the first view of the shortest path from the current pose through the horizon most likely candidates
    (fewer when fewer are allowed), each move costing its metres as the episode charges them; the policy chooses again
    after every move, so only the first view is flown before the next images come in."""
    import itertools

    n = mask.shape[0]
    arange = torch.arange(n, device=env.device)
    allowed = mask.sum(1)
    ranked = torch.where(mask, probabilities, torch.full_like(probabilities, -1.0)).argsort(1, descending=True)
    start = env.move_cost()                                                                # (N, K)
    between = env.angle * env.atlas.standoff_m + env.settings.view_cost_m                  # (N, K, K)
    choice = ranked[:, 0].clone()
    for h in range(2, horizon + 1):
        rows = arange[torch.minimum(allowed, torch.tensor(horizon, device=env.device)) == h]
        if not len(rows):
            continue
        top = ranked[rows, :h]                                                             # (R, h)
        orders = torch.as_tensor(list(itertools.permutations(range(h))), device=env.device)   # (P, h)
        path = top[:, orders]                                                              # (R, P, h)
        length = torch.gather(start[rows], 1, path[:, :, 0])                               # (R, P)
        for i in range(h - 1):
            length = length + between[rows[:, None], path[:, :, i], path[:, :, i + 1]]
        choice[rows] = path[torch.arange(len(rows), device=env.device), length.argmin(1), 0]
    return choice


def evaluate(env: ViewpointEpisodes, policy: SetPolicy | PolicyEnsemble | None, episodes: int, *,
             expert: bool = False, chunk: int = 0, near_ratio: float = 0.0, distance_weight: float = 0.0,
             tour_horizon: int = 1) -> list[dict]:
    """Greedy episodes on EVAL_SEEDS (the expert's when expert is true); one result row per episode, with its scores
    at the checkpoints. At most one way of choosing that weighs distance: near_ratio > 0 flies the nearest of the
    likely candidates (near_choice), distance_weight > 0 trades log probability for metres (distance_choice),
    tour_horizon > 1 flies the first view of the shortest path through the most likely ones (tour_choice). chunk > 0
    plays them that many at a time; the rows are the same."""
    if not 0.0 <= near_ratio <= 1.0:
        raise ValueError("near_ratio must be in [0, 1]")
    if not (math.isfinite(distance_weight) and distance_weight >= 0.0) or tour_horizon < 1:
        raise ValueError("distance_weight must be at least 0 and tour_horizon at least 1")
    if (near_ratio > 0.0) + (distance_weight > 0.0) + (tour_horizon > 1) > 1:
        raise ValueError("choose with one of near_ratio, distance_weight and tour_horizon")
    if expert and (near_ratio > 0.0 or distance_weight > 0.0 or tour_horizon > 1):
        raise ValueError("these choose among a policy's likely candidates; the expert has none")
    seeds = EVAL_SEEDS + np.arange(episodes)
    results, step = [], chunk if 0 < chunk < len(seeds) else len(seeds)
    for start in range(0, len(seeds), step):
        env.reset(seeds[start:start + step])
        marks = Checkpoints(env)
        while not bool(env.done.all()):
            if expert:
                action = env.expert_actions()
            else:
                glob, cand, mask = env.observe()
                if near_ratio > 0.0:
                    action = near_choice(env, policy.probabilities(glob, cand, mask), mask, near_ratio)
                elif distance_weight > 0.0:
                    action = distance_choice(env, policy.probabilities(glob, cand, mask), mask, distance_weight)
                elif tour_horizon > 1:
                    action = tour_choice(env, policy.probabilities(glob, cand, mask), mask, tour_horizon)
                else:
                    action = policy.act(glob, cand, mask)
            env.step(action)
            marks.update()
        results += [{**row, **marked} for row, marked in zip(episode_results(env), marks.columns())]
    return results


# ========================================================================================================
# CLI
# ========================================================================================================
def _settings(args) -> EpisodeSettings:
    """The episodes' settings; the feature noise reaches the training commands only."""
    noise = None
    if args.feature_noise is not None and args.command in ("bc", "ppo"):
        noise = FeatureNoise.from_config(json.loads(args.feature_noise.read_text(encoding="utf-8")))
    return EpisodeSettings(candidates=args.candidates, travel_budget_m=args.budget_m, view_cost_m=args.view_cost_m,
                           kernel_deg=args.kernel_deg, rotate=not args.no_rotation, variants=tuple(args.variants),
                           blind=args.blind, feature_floor=args.feature_floor, noise=noise,
                           mission_weight=args.mission_weight, mission_track=args.mission_track,
                           mission_patches=args.mission_patches, mission_half_angle_deg=args.mission_half_angle_deg,
                           reward=args.reward, reward_accepted_variant=args.reward_accepted_variant,
                           early_weight=args.early_weight, expert_lookahead=args.expert_lookahead,
                           backtrack_weight=args.backtrack_weight,
                           budget_range=tuple(args.budget_range) if args.budget_range else None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("bc", "ppo", "evaluate", "expert"))
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--model", required=True, help="perception model whose features the policy reads")
    parser.add_argument("--variants", nargs="+", default=["raster"], help="image variants drawn per candidate")
    parser.add_argument("--candidates", type=int, default=EpisodeSettings.candidates)
    parser.add_argument("--budget-m", type=float, default=EpisodeSettings.travel_budget_m)
    parser.add_argument("--view-cost-m", type=float, default=EpisodeSettings.view_cost_m)
    parser.add_argument("--kernel-deg", type=float, default=EpisodeSettings.kernel_deg)
    parser.add_argument("--no-rotation", action="store_true", help="observe the true frame (an ablation)")
    parser.add_argument("--blind", action="store_true", help="blank every image feature (the state-only control)")
    parser.add_argument("--feature-floor", type=float, default=EpisodeSettings.feature_floor,
                        help="a family below this fraction of an image reads as absent (0, the default: off)")
    parser.add_argument("--mission-weight", type=float, default=EpisodeSettings.mission_weight,
                        help="weight of the mission's own coverage in the reward, the expert and the observation "
                             "(0, the default: off)")
    parser.add_argument("--mission-track", action="store_true",
                        help="report the mission's coverage of every episode without using it (any policy)")
    parser.add_argument("--mission-patches", type=int, default=EpisodeSettings.mission_patches,
                        help="the flight's coverage patches (FreeFlyerConfig.coverage_patches)")
    parser.add_argument("--mission-half-angle-deg", type=float, default=EpisodeSettings.mission_half_angle_deg,
                        help="the flight's coverage half angle (FreeFlyerConfig.coverage_half_angle_deg)")
    parser.add_argument("--feature-noise", type=Path,
                        help="FeatureNoise JSON (per-family drop, extra, centroid_sd, fraction_log_sd and "
                             "extra_fraction); the training commands only")
    parser.add_argument("--inspection", type=Path,
                        help="InspectionEvidence of this atlas (inspection.py): report Christian's geometric and "
                             "accepted coverage of every evaluated episode; with a ledger --reward, its truth")
    parser.add_argument("--reward", choices=REWARDS, default=EpisodeSettings.reward,
                        help="what the reward and the expert count: the 8-part coverage (parts, the default), "
                             "Christian's geometric coverage, or the mean of his geometric and accepted coverage "
                             "(christian); the ledgers need --inspection")
    parser.add_argument("--reward-accepted-variant", default=EpisodeSettings.reward_accepted_variant,
                        help="the images whose accepted masks the christian reward counts (raster, the default)")
    parser.add_argument("--early-weight", type=float, default=EpisodeSettings.early_weight,
                        help="0 to 1: coverage gained early in the travel budget counts more (reward and expert)")
    parser.add_argument("--expert-lookahead", type=int, choices=(1, 2), default=EpisodeSettings.expert_lookahead,
                        help="the expert BC learns from: 1 greedy, 2 the first view of the best two-view sequence")
    parser.add_argument("--near-ratio", type=float, default=0.0,
                        help="evaluate: fly the nearest candidate whose probability is at least this share of the "
                             "most likely one's (0: the most likely)")
    parser.add_argument("--distance-weight", type=float, default=0.0,
                        help="evaluate: choose by log probability less this many nats per metre of the move (0: off)")
    parser.add_argument("--tour-horizon", type=int, default=1,
                        help="evaluate: fly the first view of the shortest path through this many likely candidates")
    parser.add_argument("--backtrack-weight", type=float, default=EpisodeSettings.backtrack_weight,
                        help="reward cost of a move that doubles back (x max(0, -cos turn); the reward and the expert)")
    parser.add_argument("--budget-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                        help="training: each episode's travel budget drawn from [LOW, HIGH] metres")
    parser.add_argument("--init", type=Path, help="policy checkpoint to start PPO from")
    parser.add_argument("--policy", type=Path, nargs="+",
                        help="policy checkpoint to evaluate; several make a seed ensemble (mean action probabilities)")
    parser.add_argument("--episodes", type=int, default=1000, help="evaluation episodes")
    parser.add_argument("--chunk", type=int, default=0,
                        help="episodes per environment pass (0, the default: all at once)")
    parser.add_argument("--bc-iterations", type=int, default=BC_DEFAULTS["iterations"], help="DAgger iterations")
    parser.add_argument("--bc-episodes", type=int, default=BC_DEFAULTS["episodes"], help="episodes per iteration")
    parser.add_argument("--bc-epochs", type=int, default=BC_DEFAULTS["epochs"])
    parser.add_argument("--ppo-updates", type=int, default=PPO_DEFAULTS["updates"])
    parser.add_argument("--ppo-episodes", type=int, default=PPO_DEFAULTS["episodes"], help="episodes per update")
    parser.add_argument("--ppo-batch", type=int, default=PPO_DEFAULTS["batch"], help="steps per PPO minibatch")
    parser.add_argument("--critic-warmup", type=int, default=PPO_DEFAULTS["critic_warmup"], help="critic updates")
    parser.add_argument("--critic", choices=CRITICS, default=PPO_DEFAULTS["critic"],
                        help="PPO's value function: the policy's own (shared) or TruthCritic (truth, training only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.chunk < 0:
        parser.error("--chunk must be 0 (all at once) or a positive number of episodes")
    training = args.command in ("bc", "ppo")
    if args.inspection is not None and training and args.reward == "parts":
        parser.error("--inspection reports evaluated episodes (evaluate and expert); training reads it only for a "
                     "ledger --reward")
    if args.reward != "parts" and args.inspection is None:
        parser.error(f"--reward {args.reward} needs --inspection")
    if args.near_ratio and args.command != "evaluate":
        parser.error("--near-ratio chooses among a policy's likely candidates: evaluate only")
    if not 0.0 <= args.near_ratio <= 1.0:
        parser.error("--near-ratio is a share in [0, 1]")
    if (args.distance_weight or args.tour_horizon != 1) and args.command != "evaluate":
        parser.error("--distance-weight and --tour-horizon choose among a policy's likely candidates: evaluate only")
    if (args.near_ratio > 0) + (args.distance_weight > 0) + (args.tour_horizon > 1) > 1:
        parser.error("choose with one of --near-ratio, --distance-weight and --tour-horizon")
    if args.distance_weight < 0 or args.tour_horizon < 1:
        parser.error("--distance-weight is at least 0 and --tour-horizon at least 1")
    if args.budget_range and args.command not in ("bc", "ppo"):
        parser.error("--budget-range draws training budgets; evaluation keeps --budget-m")
    atlas = Atlas.load(args.atlas)
    settings = _settings(args)
    inspection = InspectionEvidence.load(args.inspection) if args.inspection is not None else None
    env = ViewpointEpisodes(atlas, args.model, settings, args.device, inspection=inspection, report=not training)
    started = time.perf_counter()
    meta = {"atlas": atlas.provenance.get("file"), "atlas_sha256": atlas.provenance.get("sha256"),
            "model": args.model, "settings": asdict(settings), "seed": args.seed, "device": args.device}
    if inspection is not None:
        meta["inspection"] = {"file": inspection.provenance["file"], "sha256": inspection.provenance["sha256"]}
    if settings.noise is not None:
        meta["feature_noise"] = {"file": str(args.feature_noise.resolve()),
                                 "sha256": hashlib.sha256(args.feature_noise.read_bytes()).hexdigest()}
    if args.command in ("bc", "ppo"):
        args.out.mkdir(parents=True, exist_ok=True)
        log_lines = []

        def log(line):
            print(line, flush=True)
            log_lines.append(line)

        if args.command == "bc":
            sizes = {"iterations": args.bc_iterations, "episodes": args.bc_episodes, "epochs": args.bc_epochs}
            policy, history = train_bc(env, seed=args.seed, log=log, chunk=args.chunk, **sizes)
        else:
            blob = torch.load(args.init, map_location=args.device, weights_only=False)
            policy = SetPolicy.from_checkpoint(blob).to(args.device)
            sizes = {"updates": args.ppo_updates, "episodes": args.ppo_episodes, "critic_warmup": args.critic_warmup,
                     "batch": args.ppo_batch, "critic": args.critic}
            policy, history = train_ppo(env, policy, seed=args.seed, log=log, chunk=args.chunk, **sizes)
        meta.update(command=args.command, init=str(args.init) if args.init else None, sizes=sizes, chunk=args.chunk,
                    seconds=round(time.perf_counter() - started, 1), history=history)
        buffer = io.BytesIO()
        torch.save(policy.checkpoint(**meta), buffer)
        _atomic_bytes(args.out / f"{args.command}.pt", buffer.getvalue())
        atomic_json(args.out / f"{args.command}.json", meta, nonfinite="error")
        return 0
    policy = None
    if args.command == "evaluate":
        if not args.policy:
            parser.error("evaluate needs --policy")
        members = [SetPolicy.from_checkpoint(torch.load(path, map_location=args.device, weights_only=False))
                   .to(args.device).eval() for path in args.policy]
        for path, member in zip(args.policy, members):
            if (member.global_size, member.candidate_size) != (env.global_size, env.candidate_size):
                parser.error(f"{path} reads {member.global_size} + {member.candidate_size} inputs, these episodes "
                             f"give {env.global_size} + {env.candidate_size}: match its --mission-weight")
        policy = members[0] if len(members) == 1 else PolicyEnsemble(members)
    meta.update(near_ratio=args.near_ratio, distance_weight=args.distance_weight, tour_horizon=args.tour_horizon)
    results = evaluate(env, policy, args.episodes, expert=args.command == "expert", chunk=args.chunk,
                       near_ratio=args.near_ratio, distance_weight=args.distance_weight,
                       tour_horizon=args.tour_horizon)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    _atomic_bytes(args.out, stream.getvalue().encode("utf-8"))
    label = (str(args.policy[0]) if len(args.policy) == 1 else [str(p) for p in args.policy]) if policy else args.command
    mission = ({"mission_coverage": float(np.mean([r["mission_coverage"] for r in results]))}
               if "mission_coverage" in results[0] else {})
    ledgers = {key: float(np.mean([r[key] for r in results]))
               for key in ("geometric_coverage", "accepted_coverage", "targets_met", "all_targets_met")
               if key in results[0]}
    print(json.dumps({"episodes": len(results), "coverage": float(np.mean([r["coverage"] for r in results])),
                      **mission, **ledgers, "policy": label, **meta}), flush=True)
    return 0


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Publish a complete file or none: a stopped job never leaves a partial checkpoint or result behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
