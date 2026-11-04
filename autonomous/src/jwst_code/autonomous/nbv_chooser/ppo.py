"""PPO for the viewpoint chooser on the survey surrogate: rollouts, cloned starts, validation and resumable runs.

A run root holds config.json, progress.jsonl (every reward term and loss per update), validation.jsonl,
heartbeat.json, checkpoints/ (latest.pt, best.pt, final.pt and every save_interval) and state.json. Each checkpoint
carries the model with its input normalization, the optimizer, and every random stream (surrogate, estimator,
action sampling, minibatch order, Torch), so a killed run resumed from its latest checkpoint continues exactly
as the uninterrupted run would have.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

from autonomous.nbv_chooser.estimated_state import EstimatedStateConfig, PositionEstimator
from autonomous.nbv_chooser.features import FEATURE_VERSION, CandidateGeometry
from autonomous.nbv_chooser.policy import ChooserPolicy
from autonomous.nbv_chooser.surrogate import RewardWeights, SurveySurrogate, SurveyTiming

TRAINING_SCHEMA = "nbv-chooser-training-v1"
CHECKPOINT_SCHEMA = "nbv-chooser-checkpoint-v1"
TRACKS = ("oracle", "estimated")
STARTS = ("cloned", "random")
VALIDATION_SEED = 900_000     # development scenarios; the gate's held-out seeds 50-149 are never used here


@dataclass
class TrainingConfig:
    seed: int = 0
    track: str = "oracle"
    start: str = "cloned"
    iterations: int = 300
    num_envs: int = 256
    learning_rate: float = 3e-4
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 1024
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5
    hidden: tuple = (64, 64)
    bc_episodes: int = 512
    bc_epochs: int = 30
    validation_interval: int = 10
    validation_episodes: int = 256
    save_interval: int = 10
    collapse_patience: int = 5       # predeclared: stop after this many validations missing 0.95 on > half
    estimated: dict = field(default_factory=lambda: asdict(EstimatedStateConfig()))
    timing: dict = field(default_factory=lambda: asdict(SurveyTiming()))
    rewards: dict = field(default_factory=lambda: asdict(RewardWeights()))
    device: str = "cpu"
    threads: int = 4

    def __post_init__(self):
        if self.track not in TRACKS or self.start not in STARTS:
            raise ValueError(f"track must be one of {TRACKS} and start one of {STARTS}")
        self.hidden = tuple(self.hidden)
        for name, kind in (("timing", SurveyTiming), ("rewards", RewardWeights), ("estimated", EstimatedStateConfig)):
            value = getattr(self, name)
            setattr(self, name, asdict(kind(**{k: tuple(v) if isinstance(v, list) else v for k, v in value.items()})))


def mission_geometry(device="cpu"):
    """The runtime defaults the chooser is trained for (FreeFlyerConfig: 256 candidates, 256 patches, 40 deg)."""
    from autonomous.environment.definitions import FreeFlyerConfig

    return CandidateGeometry.from_mission(FreeFlyerConfig(), device)


def make_surrogate(config: TrainingConfig, geometry, num_envs, seed):
    estimator = None
    if config.track == "estimated":
        estimator = PositionEstimator(EstimatedStateConfig(**config.estimated), num_envs, geometry.device,
                                      seed=seed + 7_919)
    timing = SurveyTiming(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.timing.items()})
    return SurveySurrogate(geometry, num_envs, timing=timing, rewards=RewardWeights(**config.rewards),
                           estimator=estimator, seed=seed)


# ---- rollouts ----------------------------------------------------------------------------------------------
def rollout(surrogate: SurveySurrogate, chooser, *, policy=None, generator=None, keep=True):
    """Fly one batch of surveys. chooser: 'policy', 'policy_greedy_argmax', or 'greedy' (Scripted rule).

    Returns (decisions, episodes): decision tensors (features, actions, log-probs, values, per-term rewards,
    discount to the next decision, terminal flags, env row) when keep, and per-episode metrics.
    """
    s = surrogate
    s.reset()
    records, last = [], torch.full((s.n,), -1, dtype=torch.long)
    reward_rows, reward_terms, reward_gamma = [], [], []
    count = 0
    agree = []

    def close(rows, terminal):
        terms, gamma = s.take_reward(rows)
        prev = last[rows.cpu()]
        valid = prev >= 0
        if valid.any():
            reward_rows.append(prev[valid])
            reward_terms.append({k: v[valid.to(v.device)].cpu() for k, v in terms.items()})
            reward_gamma.append(torch.where(torch.tensor(terminal).expand(int(valid.sum())), torch.zeros(()),
                                            gamma[valid.to(gamma.device)].cpu()))

    while True:
        rows = s.pending_rows()
        if len(rows):
            close(rows, False)
            direction, covered, time_left, rate = s.chooser_inputs(rows)
            feats = s.geometry.features(direction, covered, time_left, rate)
            greedy = s.geometry.greedy_choice(direction, covered)
            if chooser == "greedy":
                action = greedy
                logp = value = torch.zeros(len(rows), device=rows.device)
            else:
                action, logp, value = policy.act(feats["candidate"], feats["context"], feats["mask"],
                                                 deterministic=chooser == "policy_greedy_argmax", generator=generator)
            agree.append((action == greedy).float().cpu())
            if keep:
                records.append({"candidate": feats["candidate"].cpu(), "context": feats["context"].cpu(),
                                "mask": feats["mask"].cpu(), "action": action.cpu(), "logp": logp.cpu(),
                                "value": value.cpu(), "greedy": greedy.cpu(), "row": rows.cpu(),
                                "travel": torch.acos((direction * s.geometry.candidates[action]).sum(1)
                                                     .clamp(-1, 1)).cpu()})
            last[rows.cpu()] = torch.arange(count, count + len(rows))
            count += len(rows)
            s.set_goals(rows, action)
        if bool(s.done.all()):
            break
        s.step()
    close(torch.arange(s.n, device=s.device), True)

    episodes = {
        "final_coverage": s.coverage().cpu(),
        "time_to_target_s": s.target_time_s.cpu(),
        "decisions": s.decisions.cpu().float(),
        "greedy_agreement": torch.cat(agree).mean().item() if agree else math.nan,
    }
    if not keep:
        return None, episodes
    decisions = {key: torch.cat([r[key] for r in records]) for key in records[0]}
    total = decisions["action"].shape[0]
    terms = {name: torch.zeros(total) for name in reward_terms[0]}
    gamma = torch.zeros(total)
    index = torch.cat(reward_rows)
    for name in terms:
        terms[name][index] = torch.cat([t[name] for t in reward_terms])
    gamma[index] = torch.cat(reward_gamma)
    decisions["reward_terms"] = terms
    decisions["reward"] = sum(terms.values())
    decisions["gamma"] = gamma
    decisions["next"] = _next_index(decisions["row"], total)
    return decisions, episodes


def _next_index(rows, total):
    """Index of each decision's successor in the same episode (-1 for the last)."""
    nxt = torch.full((total,), -1, dtype=torch.long)
    seen = {}
    for i in range(total - 1, -1, -1):
        r = int(rows[i])
        nxt[i] = seen.get(r, -1)
        seen[r] = i
    return nxt


def advantages(decisions, lam):
    """Semi-Markov GAE: delta = R + gamma_dt V' - V, A = delta + gamma_dt lambda A'."""
    value, reward, gamma, nxt = decisions["value"], decisions["reward"], decisions["gamma"], decisions["next"]
    total = len(value)
    adv = torch.zeros(total)
    for i in range(total - 1, -1, -1):
        j = int(nxt[i])
        v_next, a_next = (value[j], adv[j]) if j >= 0 else (0.0, 0.0)
        g = gamma[i] if j >= 0 else 0.0
        adv[i] = reward[i] + g * v_next - value[i] + g * lam * a_next
    return adv, adv + value


def summarize(episodes, timing: SurveyTiming, target=0.95):
    t = episodes["time_to_target_s"]
    reached = ~torch.isnan(t)
    capped = torch.where(reached, t, torch.full_like(t, timing.episode_s))
    return {"episodes": int(len(t)), "reached_target_fraction": reached.float().mean().item(),
            "mean_time_to_target_s": capped.mean().item(),
            "median_time_to_target_s": capped.median().item(),
            "mean_final_coverage": episodes["final_coverage"].mean().item(),
            "min_final_coverage": episodes["final_coverage"].min().item(),
            "mean_decisions": episodes["decisions"].mean().item(),
            "greedy_agreement": episodes["greedy_agreement"]}


# ---- training run ----------------------------------------------------------------------------------------
class ChooserRun:
    def __init__(self, root, config: TrainingConfig | None = None):
        self.root = Path(root)
        (self.root / "checkpoints").mkdir(parents=True, exist_ok=True)
        stored = self.root / "config.json"
        if stored.exists():
            saved = TrainingConfig(**json.loads(stored.read_text())["config"])
            if config is not None and asdict(config) != asdict(saved):
                raise ValueError(f"{stored} holds a different configuration; use a new root to change it")
            config = saved
        elif config is None:
            raise ValueError("a new run root needs a configuration")
        else:
            _atomic_json(stored, {"schema": TRAINING_SCHEMA, "config": asdict(config),
                                  "feature_version": FEATURE_VERSION})
        self.config = config
        torch.set_num_threads(config.threads)
        torch.manual_seed(config.seed)          # network initialisation; every later draw has its own stream
        self.geometry = mission_geometry(config.device)
        self.timing = SurveyTiming(**{k: tuple(v) if isinstance(v, list) else v for k, v in config.timing.items()})
        self.policy = ChooserPolicy(config.hidden).to(config.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.learning_rate, eps=1e-5)
        self.train_env = make_surrogate(config, self.geometry, config.num_envs, seed=config.seed * 1_000_003 + 11)
        self.sample_rng = torch.Generator(device=config.device)
        self.sample_rng.manual_seed(config.seed * 7 + 3)
        self.batch_rng = torch.Generator()
        self.batch_rng.manual_seed(config.seed * 13 + 5)
        self.iteration, self.transitions, self.demo_transitions = 0, 0, 0
        self.best, self.misses, self.state = None, 0, "starting"

    # ---- checkpoints
    def save(self, name):
        payload = {
            "schema": CHECKPOINT_SCHEMA, "config": asdict(self.config), "feature_version": FEATURE_VERSION,
            "policy_config": self.policy.config, "model": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(), "iteration": self.iteration,
            "transitions": self.transitions, "demo_transitions": self.demo_transitions,
            "best": self.best, "misses": self.misses, "state": self.state,
            "rng": {"torch": torch.get_rng_state(), "sample": self.sample_rng.get_state(),
                    "batch": self.batch_rng.get_state(), "surrogate": self.train_env.generator.get_state(),
                    "estimator": None if self.train_env.estimator is None
                    else self.train_env.estimator.generator.get_state()},
        }
        path = self.root / "checkpoints" / name
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    def load(self, path):
        payload = torch.load(path, map_location=self.config.device, weights_only=False)
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"not a chooser checkpoint: {path}")
        self.policy.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.iteration, self.transitions = payload["iteration"], payload["transitions"]
        self.demo_transitions, self.best = payload["demo_transitions"], payload["best"]
        self.misses, self.state = payload["misses"], payload["state"]
        rng = payload["rng"]
        torch.set_rng_state(rng["torch"])
        self.sample_rng.set_state(rng["sample"])
        self.batch_rng.set_state(rng["batch"])
        self.train_env.generator.set_state(rng["surrogate"])
        if rng["estimator"] is not None:
            self.train_env.estimator.generator.set_state(rng["estimator"])

    # ---- phases
    def clone_start(self):
        """Behaviour cloning of the Scripted choice; the critic regresses the Scripted returns."""
        c = self.config
        demo_env = make_surrogate(c, self.geometry, c.bc_episodes, seed=c.seed * 1_000_003 + 101)
        decisions, episodes = rollout(demo_env, "greedy")
        self.policy.update_normalization(decisions["candidate"], decisions["context"], decisions["mask"])
        decisions["value"] = torch.zeros(len(decisions["action"]))
        _, returns = advantages(decisions, 1.0)
        total = len(decisions["action"])
        log = []
        for epoch in range(c.bc_epochs):
            order = torch.randperm(total, generator=self.batch_rng)
            for start in range(0, total, c.minibatch):
                idx = order[start:start + c.minibatch]
                logits, value = self.policy(decisions["candidate"][idx], decisions["context"][idx],
                                            decisions["mask"][idx])
                loss = torch.nn.functional.cross_entropy(logits, decisions["greedy"][idx]) \
                    + c.value_coef * (value - returns[idx]).pow(2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.optimizer.step()
            with torch.no_grad():
                logits, _ = self.policy(decisions["candidate"], decisions["context"], decisions["mask"])
                log.append({"epoch": epoch, "imitation_accuracy":
                            (logits.argmax(1) == decisions["greedy"]).float().mean().item()})
        self.demo_transitions = total
        _append_jsonl(self.root / "clone.jsonl", {"demo_transitions": total,
                                                  "demo": summarize(episodes, self.timing), "epochs": log})

    def validate(self):
        c = self.config
        env = make_surrogate(c, self.geometry, c.validation_episodes, seed=VALIDATION_SEED)
        _, episodes = rollout(env, "policy_greedy_argmax", policy=self.policy, keep=False)
        return summarize(episodes, self.timing)

    def update(self, decisions):
        c = self.config
        adv, returns = advantages(decisions, c.gae_lambda)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        total = len(adv)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}
        batches = 0
        for _ in range(c.epochs):
            order = torch.randperm(total, generator=self.batch_rng)
            for start in range(0, total, c.minibatch):
                idx = order[start:start + c.minibatch]
                logits, value = self.policy(decisions["candidate"][idx], decisions["context"][idx],
                                            decisions["mask"][idx])
                logp_all = torch.log_softmax(logits, 1)
                logp = logp_all.gather(1, decisions["action"][idx, None]).squeeze(1)
                ratio = (logp - decisions["logp"][idx]).exp()
                a = adv_n[idx]
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                value_loss = (value - returns[idx]).pow(2).mean()
                probs = logp_all.exp()
                entropy = -(probs * logp_all.masked_fill(~decisions["mask"][idx], 0.0)).sum(1).mean()
                loss = policy_loss + c.value_coef * value_loss - c.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    stats["policy_loss"] += policy_loss.item()
                    stats["value_loss"] += value_loss.item()
                    stats["entropy"] += entropy.item()
                    stats["approx_kl"] += (decisions["logp"][idx] - logp).mean().item()
                    stats["clip_fraction"] += ((ratio - 1).abs() > c.clip).float().mean().item()
                batches += 1
        if not all(math.isfinite(v) for v in stats.values()):
            raise FloatingPointError("non-finite PPO statistics")
        return {k: v / max(batches, 1) for k, v in stats.items()}

    def train(self, *, stop_after=None):
        """Train to config.iterations, resuming from checkpoints/latest.pt when present."""
        c = self.config
        latest = self.root / "checkpoints" / "latest.pt"
        if latest.exists():
            self.load(latest)
            _append_jsonl(self.root / "events.jsonl", {"event": "resumed", "iteration": self.iteration,
                                                        "time": time.time(), "job": os.environ.get("SLURM_JOB_ID")})
        else:
            if c.start == "cloned":
                self.clone_start()
            self.state = "running"
            self.save("model_0000.pt")
            self.save("latest.pt")
        greedy = self._greedy_validation()
        done_now = 0
        while self.iteration < c.iterations and self.state == "running":
            started = time.time()
            decisions, episodes = rollout(self.train_env, "policy", policy=self.policy, generator=self.sample_rng)
            self.policy.update_normalization(decisions["candidate"], decisions["context"], decisions["mask"])
            stats = self.update(decisions)
            self.iteration += 1
            self.transitions += len(decisions["action"])
            row = {"iteration": self.iteration, "transitions": self.transitions,
                   "demo_transitions": self.demo_transitions, "wall_s": round(time.time() - started, 3),
                   "reward_terms_per_episode": {k: v.sum().item() / self.train_env.n
                                                for k, v in decisions["reward_terms"].items()},
                   "mean_travel_deg_per_decision": math.degrees(decisions["travel"].mean().item()),
                   "train": summarize(episodes, self.timing), **stats}
            _append_jsonl(self.root / "progress.jsonl", row)
            if self.iteration % c.validation_interval == 0 or self.iteration == c.iterations:
                result = self.validate()
                result.update(iteration=self.iteration, transitions=self.transitions,
                              greedy_mean_time_to_target_s=greedy["mean_time_to_target_s"])
                _append_jsonl(self.root / "validation.jsonl", result)
                score = result["mean_time_to_target_s"]
                if self.best is None or score < self.best["mean_time_to_target_s"]:
                    self.best = result
                    self.save("best.pt")
                self.misses = self.misses + 1 if result["reached_target_fraction"] < 0.5 else 0
                if self.iteration >= c.iterations // 4 and self.misses >= c.collapse_patience:
                    self.state = "collapsed"
            if self.iteration % c.save_interval == 0 or self.iteration == c.iterations or self.state != "running":
                if self.iteration == c.iterations and self.state == "running":
                    self.state = "completed"
                self.save(f"model_{self.iteration:04d}.pt")
                self.save("latest.pt")
            _atomic_json(self.root / "heartbeat.json", {"time": time.time(), "iteration": self.iteration,
                                                          "total": c.iterations, "state": self.state,
                                                          "job": os.environ.get("SLURM_JOB_ID")})
            done_now += 1
            if stop_after is not None and done_now >= stop_after:
                return self.state
        if self.state == "completed" and not (self.root / "checkpoints" / "final.pt").exists():
            self.save("final.pt")
        _atomic_json(self.root / "state.json", {"state": self.state, "iteration": self.iteration,
                                                "transitions": self.transitions,
                                                "demo_transitions": self.demo_transitions, "best": self.best,
                                                "greedy_validation": greedy,
                                                "checkpoints": _hashes(self.root / "checkpoints")})
        return self.state

    def _greedy_validation(self):
        path = self.root / "greedy_validation.json"
        if path.exists():
            return json.loads(path.read_text())
        env = make_surrogate(self.config, self.geometry, self.config.validation_episodes, seed=VALIDATION_SEED)
        _, episodes = rollout(env, "greedy", keep=False)
        result = summarize(episodes, self.timing)
        _atomic_json(path, result)
        return result


# ---- small file helpers -----------------------------------------------------------------------------------
def _atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, default=float) + "\n")


def _hashes(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(directory).glob("*.pt"))}
