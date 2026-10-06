"""We derive scenario digests, pair identifiers and per-pair substream seeds with no dependence on time, process or order."""

from __future__ import annotations

import hashlib
import json
import re

DERIVATION_VERSION = "r2p-seeds-v1"
STREAMS = ("initial_conditions", "faults", "sensing_noise", "policy_sampling")
SEED_RECORD_COLUMNS = ("pair_id", "project_seed", "derivation_version", "stream", "seed", "consumed_by", "note")
# agent3.md section 4.1: Isaac Lab reset() reaches isaaclab/utils/seed.py configure_seed, which calls np.random.seed, and numpy refuses any seed above 2**32 - 1; this is numpy's ceiling, not a harness limit.
SEED_MAX = 0xFFFFFFFF
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_SEED_HEX_CHARS = 8


def canonical_json(obj) -> str:
    """We serialize OBJ with sorted keys and compact separators so equal content always yields equal text."""
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"canonical_json refuses object of type {type(obj).__name__}: {exc}") from exc


def digest16(text: str) -> str:
    """We return the first 16 hex characters of the sha256 of TEXT."""
    if not isinstance(text, str):
        raise ValueError(f"digest16 expects str, detected {type(text).__name__}")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def scenario_digest(settings: dict) -> str:
    """We digest the canonical JSON of the scenario settings, so any changed setting changes the digest."""
    if not isinstance(settings, dict) or not settings:
        raise ValueError(f"scenario_digest expects a non-empty dict, detected {type(settings).__name__} with {len(settings) if hasattr(settings, '__len__') else 'no'} entries")
    return digest16(canonical_json(settings))


def pair_id(scenario_digest: str, policy_id: str, pair_index: int) -> str:
    """We derive the pair identifier from the scenario digest, the policy and the pair index only."""
    if not isinstance(scenario_digest, str) or not _HEX16.match(scenario_digest):
        raise ValueError(f"pair_id expects a 16 hex scenario_digest, detected {scenario_digest!r}")
    if not isinstance(policy_id, str) or not policy_id:
        raise ValueError(f"pair_id expects a non-empty policy_id, detected {policy_id!r}")
    if isinstance(pair_index, bool) or not isinstance(pair_index, int) or pair_index < 0:
        raise ValueError(f"pair_id expects a non-negative int pair_index, detected {pair_index!r}")
    return digest16(f"{scenario_digest}|{policy_id}|{pair_index}")


def substream_seeds(project_seed: int, pair_id: str) -> dict[str, int]:
    """We derive one 32-bit seed per substream from the project seed and the pair identifier."""
    if isinstance(project_seed, bool) or not isinstance(project_seed, int):
        raise ValueError(f"substream_seeds expects an int project_seed, detected {project_seed!r}")
    if not isinstance(pair_id, str) or not _HEX16.match(pair_id):
        raise ValueError(f"substream_seeds expects a 16 hex pair_id, detected {pair_id!r}")
    seeds = {}
    for stream in STREAMS:
        hexdigest = hashlib.sha256(f"{project_seed}|{pair_id}|{stream}".encode("utf-8")).hexdigest()
        seeds[stream] = int(hexdigest[:_SEED_HEX_CHARS], 16)
    return seeds


def episode_seeds(launcher_seed: int, episodes: int) -> list[int]:
    """We list the seed the base code gives each episode, launcher_seed plus episode minus one, refusing a run whose last episode would exceed numpy's ceiling."""
    if isinstance(launcher_seed, bool) or not isinstance(launcher_seed, int) or launcher_seed < 0:
        raise ValueError(f"episode_seeds expects a non-negative int launcher_seed, detected {launcher_seed!r}")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"episode_seeds expects episodes >= 1, detected {episodes!r}")
    # agent3.md section 4.2 verified: inspection_environment.py:707-708 seeds episode e with args.seed + e - 1 and passes it to environment.reset(seed=...).
    seeds = [launcher_seed + episode - 1 for episode in range(1, episodes + 1)]
    if seeds[-1] > SEED_MAX:
        raise ValueError(f"episode_seeds refuses launcher_seed={launcher_seed} with episodes={episodes}: episode {episodes} would reseed with {seeds[-1]}, above numpy's ceiling {SEED_MAX}, so the base code would crash inside that reset after exit 0 with partial outputs; use another pair_index or fewer episodes for this pair")
    return seeds


def abort_schedule_digest(abort_every: int, abort_trigger_step: int) -> str:
    """We digest the abort injection settings, which fix the fault schedule deterministically in the base code."""
    return digest16(canonical_json({"abort_every": int(abort_every), "abort_trigger_step": int(abort_trigger_step)}))


def seed_records(project_seed: int, pair_id: str, abort_every: int, abort_trigger_step: int) -> list[dict]:
    """We return one record per substream stating which seed the base code consumes and which are recorded only."""
    seeds = substream_seeds(project_seed, pair_id)
    schedule = abort_schedule_digest(abort_every, abort_trigger_step)
    # agent3.md section 4 (4.1 to 4.3) verified: the launcher's one --seed drives the reset draws through Isaac Lab reset(seed); abort injection is deterministic from the configuration; the only other draw is per-step sensor noise, live only when sensor_noise_std is above 0.
    consumed = {
        "initial_conditions": ("launcher_seed", "passed to the launcher as --seed; Isaac Lab reset draws initial distance, speed and direction from it, and the base code reseeds episode e with launcher_seed + e - 1"),
        "faults": ("abort_schedule", f"abort schedule is deterministic from configuration, digest {schedule} over abort_every and abort_trigger_step; seed recorded, not consumed"),
        "sensing_noise": ("unused_v1_recorded", "the harness passes no noise seed; the base code draws per-step sensor noise only when the run's manifest.json mission.sensor_noise_std is above 0, so this seed is recorded, not consumed, and a run whose manifest reports a positive sensor_noise_std is outside the configuration this record describes"),
        "policy_sampling": ("unused_v1_recorded", "the scripted controller and the view planner are deterministic so no sampling draw consumes this seed"),
    }
    records = []
    for stream in STREAMS:
        consumed_by, note = consumed[stream]
        records.append({
            "pair_id": pair_id,
            "project_seed": int(project_seed),
            "derivation_version": DERIVATION_VERSION,
            "stream": stream,
            "seed": seeds[stream],
            "consumed_by": consumed_by,
            "note": note,
        })
    print(f"seed_records pair_id={pair_id} project_seed={project_seed} derivation={DERIVATION_VERSION} streams={len(records)} launcher_seed={seeds['initial_conditions']} abort_schedule_digest={schedule}", flush=True)
    return records
