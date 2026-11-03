"""We derive scenario digests, pair identifiers and per-pair substream seeds with no dependence on time, process or order."""

from __future__ import annotations

import hashlib
import json
import re

from r2p_harness import base

DERIVATION_VERSION = "r2p-seeds-v2"
STREAMS = ("initial_conditions", "faults", "sensing_noise", "policy_sampling")
SEED_RECORD_COLUMNS = ("pair_id", "project_seed", "derivation_version", "stream", "seed", "consumed_by", "note")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_SEED_HEX_CHARS = 8
# a modulus of 1 hands every pair launcher seed 0, so distinct pairs need at least two launcher seed values
_MIN_MODULUS = 2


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


def seed_modulus(seed_max: int, episodes: int, seed_min: int = 0) -> int:
    """We return the modulus seed_max - seed_min - episodes + 2, so every launcher seed derived at or above seed_min keeps its last episode seed at or below seed_max; seed_min 0 is the r2p-seeds-v2 modulus unchanged."""
    if isinstance(seed_max, bool) or not isinstance(seed_max, int) or seed_max < 0:
        raise ValueError(f"seed_modulus expects a non-negative int seed_max, detected {seed_max!r}")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"seed_modulus expects episodes >= 1, detected {episodes!r}")
    check_seed_min(seed_min, "seed_modulus")
    if seed_min > seed_max:
        raise ValueError(f"seed_modulus refuses seed_min={seed_min} above seed_max={seed_max}: the derivation draws seeds from [seed_min, seed_max], so R2P_SEED_MIN must lie at or below R2P_SEED_MAX")
    # launcher seeds fall in seed_min..seed_min + modulus - 1, so the last episode resets with at most seed_min + modulus + episodes - 2 = seed_max; with seed_min 0, one episode and seed_max 2**31 - 1 the reduction equals the 31-bit mask
    modulus = seed_max - seed_min - episodes + 2
    if modulus < _MIN_MODULUS:
        floor = "" if seed_min == 0 else f" and seed_min={seed_min}"
        remedy = "raise R2P_SEED_MAX within the base seed range" if seed_min == 0 else "widen [R2P_SEED_MIN, R2P_SEED_MAX] within the base seed range"
        raise ValueError(f"seed_modulus refuses seed_max={seed_max}{floor} with episodes={episodes}: modulus detected {modulus}, required at least {_MIN_MODULUS}; at most one launcher seed keeps the last episode seed at or below seed_max, so pairs could not carry distinct seeds; {remedy} or plan fewer episodes per pair")
    return modulus


def check_seed_min(seed_min: int, caller: str) -> int:
    """We refuse a seed floor that is not a non-negative int."""
    if isinstance(seed_min, bool) or not isinstance(seed_min, int) or seed_min < 0:
        raise ValueError(f"{caller} expects a non-negative int seed_min, detected {seed_min!r}")
    return seed_min


def _check_modulus(modulus: int, caller: str) -> int:
    """We refuse a modulus that seed_modulus could not have returned."""
    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus < _MIN_MODULUS:
        raise ValueError(f"{caller} expects an int modulus of at least {_MIN_MODULUS} from seed_modulus, detected {modulus!r}")
    return modulus


def substream_seeds(project_seed: int, pair_id: str, modulus: int, seed_min: int = 0) -> dict[str, int]:
    """We derive one seed per substream from the project seed and the pair identifier, reducing the first 8 hex of its sha256 modulo MODULUS and adding the seed floor SEED_MIN, 0 by default."""
    if isinstance(project_seed, bool) or not isinstance(project_seed, int):
        raise ValueError(f"substream_seeds expects an int project_seed, detected {project_seed!r}")
    if not isinstance(pair_id, str) or not _HEX16.match(pair_id):
        raise ValueError(f"substream_seeds expects a 16 hex pair_id, detected {pair_id!r}")
    _check_modulus(modulus, "substream_seeds")
    check_seed_min(seed_min, "substream_seeds")
    seeds = {}
    for stream in STREAMS:
        hexdigest = hashlib.sha256(f"{project_seed}|{pair_id}|{stream}".encode("utf-8")).hexdigest()
        seeds[stream] = seed_min + int(hexdigest[:_SEED_HEX_CHARS], 16) % modulus
    return seeds


def episode_seeds(launcher_seed: int, episodes: int, seed_max: int) -> list[int]:
    """We list the seed the base code gives each episode when no flight experiment is loaded, launcher_seed plus episode minus one, refusing a run whose last episode seed exceeds seed_max."""
    if isinstance(launcher_seed, bool) or not isinstance(launcher_seed, int) or launcher_seed < 0:
        raise ValueError(f"episode_seeds expects a non-negative int launcher_seed, detected {launcher_seed!r}")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"episode_seeds expects episodes >= 1, detected {episodes!r}")
    if isinstance(seed_max, bool) or not isinstance(seed_max, int) or seed_max < 0:
        raise ValueError(f"episode_seeds expects a non-negative int seed_max, detected {seed_max!r}")
    # O autonomous/environment/inspection_environment.py:707-709 / N autonomous/environment/flight_loop.py:46-48: when no flight experiment is loaded (O interface/isaac/isaac_simulation_adapter.py:43 / N interface/isaac/isaac_learning.py:18 load one only for a non-empty --flight-experiment, which the harness never passes) episode e resets with args.seed + e - 1, a loaded plan would substitute its per-scenario seed, and only args.seed passes the run-config range check
    seeds = [base.episode_seed(launcher_seed, episode) for episode in range(base.FIRST_EPISODE_ID, base.FIRST_EPISODE_ID + episodes)]
    if seeds[-1] > seed_max:
        raise ValueError(f"episode_seeds refuses launcher_seed={launcher_seed} with episodes={episodes}: episode {episodes} would reset with seed {seeds[-1]}, above seed_max {seed_max}; the base checks --seed against its run-config seed range and turns a refusal into parser.error before Kit starts (O run_autonomous.py:174, N run_autonomous.py:244) but reseeds later episodes unchecked, so we keep every episode seed inside that range; derive the launcher seed modulo seed_modulus(seed_max, episodes)")
    return seeds


def abort_schedule_digest(abort_every: int, abort_trigger_step: int) -> str:
    """We digest the abort injection settings, which fix the fault schedule deterministically in the base code."""
    return digest16(canonical_json({"abort_every": int(abort_every), "abort_trigger_step": int(abort_trigger_step)}))


def seed_records(project_seed: int, pair_id: str, abort_every: int, abort_trigger_step: int, modulus: int, seed_min: int = 0) -> list[dict]:
    """We return one record per substream stating which seed the base code consumes, which are recorded only, and which post-run check holds each claim."""
    seeds = substream_seeds(project_seed, pair_id, modulus, seed_min)
    # the default floor keeps the version 1.1 note text, so seed records of default plans stay byte-identical
    reduction = f"reduction modulo {modulus}" if seed_min == 0 else f"reduction modulo {modulus} plus the seed floor {seed_min}"
    schedule = abort_schedule_digest(abort_every, abort_trigger_step)
    # O interface/isaac/isaac_physx_bridge.py:149-156 / N interface/isaac/isaac_physx_bridge.py:226-234: the episode seed reaches the Isaac Lab reset, which seeds torch before the initial-direction draws (O and N autonomous/environment/flight_math.py:246-248)
    # O autonomous/environment/inspection_environment.py:204-207 / N autonomous/environment/inspection_environment.py:229-232: per-step sensor noise draws from the shared torch generator only when sensor_noise_std is above 0
    # N autonomous/environment/surface_survey.py:130: the regional survey samples its surface points from its own fixed-seed generator, so no harness seed reaches it
    consumed = {
        "initial_conditions": ("launcher_seed", f"passed to the launcher as --seed after {reduction}; the harness passes no --flight-experiment, so the base loads no scenario plan whose per-scenario seeds would replace this rule and reseeds episode e with launcher_seed + e - 1 inside its seed range; Isaac Lab reset draws initial distance, speed and direction from it; after the run matching_start requires the telemetry seed column to equal launcher_seed + e - 1 in both arms and both arms' normalized manifest.json, which records config.seed and arguments.flight_experiment (empty when no plan was loaded), to be equal"),
        "faults": ("abort_schedule", f"abort schedule is deterministic from configuration, digest {schedule} over abort_every and abort_trigger_step; seed recorded, not consumed; after the run matching_start requires both arms' normalized manifest.json, which records arguments.abort_every and arguments.abort_trigger_step, to be equal"),
        "sensing_noise": ("unused_v1_recorded", "the harness passes no noise seed; the base code draws per-step sensor noise from the shared torch generator only when mission.sensor_noise_std is above 0, so this seed is recorded, not consumed; after the run verify_arm rejects an arm whose manifest.json mission.sensor_noise_std is above 0, because such a run is outside the configuration this record describes"),
        "policy_sampling": ("unused_v1_recorded", "the scripted controller and the view planner are deterministic, and the regional survey, when used, draws its sample points from its own fixed-seed generator, so no sampling draw consumes this seed; after the run matching_start requires both arms' normalized manifest.json, which records config.controller, to be equal"),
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
    print(f"seed_records pair_id={pair_id} project_seed={project_seed} derivation={DERIVATION_VERSION} modulus={modulus} seed_min={seed_min} streams={len(records)} launcher_seed={seeds['initial_conditions']} abort_schedule_digest={schedule}", flush=True)
    return records
