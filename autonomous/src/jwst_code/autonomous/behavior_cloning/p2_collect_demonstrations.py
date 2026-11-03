"""Plan and collect weighted teacher demonstrations, replacing only unsafe or incomplete flights.

Native execution and artifact verification are supplied by the workflow services. Scenario scheduling
and physical transitions remain in the shared cases and environment. Per family: nominal flies Total inspection,
maneuvers varies Hover / Abort cycles with one planned special per case, viewpoint flies exported view goals (the
first quarter-share of its cases mixed into Total cruise, the rest pure).
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
import random
import shutil
from pathlib import Path

from autonomous.environment.definitions import MAX_EPISODE_STEPS, MissionPhase
from autonomous.environment.flight_math import compute_camera_pointing
from autonomous.environment.segment_nbv_planner import GOAL_REACHED_DISTANCE_M

from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits, abort_time_met, scenario_family
from autonomous.behavior_cloning.flight_cases import (
    MANEUVER_SPECIALS, SCENARIO_FAMILIES, episode_count_plan, maneuver_commands, maneuver_cycles, max_case_steps,
    mixed_viewpoint_commands, mixed_viewpoint_count, pure_viewpoint_commands, validate_episode_count,
    viewpoint_table_sha256,
)
from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.workflow_checkpoint import StageCheckpoint, raise_if_stopping, scientific_options

COLLECTION_ROUNDS = 3
COLLECTION_FAMILIES = SCENARIO_FAMILIES


RECOVERY_POLICY = {"force_fraction": 0.05, "burst_steps": 20, "inspection_fraction": 0.05,
                   "minimum_clean_steps": 100, "stable_steps": 20}


def goal_finishing(inputs, mission):
    """(N,) rows dwelling at a viewpoint goal: region rows within GOAL_REACHED_DISTANCE_M of navigation_goal.

    Shared by the scalar and batch recovery perturbations, which never push such rows; Total rows are never in it.
    """
    import torch

    observation = inputs["observation"].reshape(-1, inputs["observation"].shape[-1])
    region = inputs.get("region_mode")
    if region is None:
        return torch.zeros(len(observation), dtype=torch.bool, device=observation.device)
    offset = observation[:, :3] * mission.max_range_m - inputs["navigation_goal"].reshape(-1, 3) * mission.standoff_m
    return (torch.as_tensor(region, device=observation.device).reshape(-1).bool()
            & (offset.norm(dim=1) <= GOAL_REACHED_DISTANCE_M))


class RecoveryPerturbation:
    """Apply seeded short force bursts only after stable inspection; keep a committed execution record."""

    def __init__(self, mission, scenario):
        self.mission = mission
        plan = scenario.get("recovery_perturbation", {})
        self.enabled = bool(plan.get("enabled", False))
        self.seed = int(plan.get("seed", scenario.get("seed", 0)))
        self.random = random.Random(self.seed)
        self.inspection_steps = self.perturbed_steps = self.stable_steps = 0
        self.clean_steps = 0
        self.remaining = 0
        self.bursts = []
        self.pending = None
        self.spacing = math.ceil(RECOVERY_POLICY["burst_steps"] / RECOVERY_POLICY["inspection_fraction"])
        self.next_inspection_step = self.spacing + self.random.randint(0, 100)

    def apply(self, episode, seed, step, inputs, action):
        """Return the actual normalized command; original teacher labels remain untouched."""
        # CPU request validation reads collection constants without loading the training/flight runtime.
        import torch

        if self.pending is not None:
            raise RuntimeError("Commit recovery perturbation after each successful physics step")
        phase = int(torch.as_tensor(inputs["flight_phase"]).reshape(-1)[0])
        inspection = phase == int(MissionPhase.INSPECT)
        # No extra device-to-host state reads on clean flights, during bursts or while waiting for spacing.
        stable = False
        if self.enabled and inspection and not self.remaining and self.inspection_steps >= self.next_inspection_step:
            obs = inputs["observation"].reshape(1, -1)
            distance = float(obs[0, :3].norm()) * self.mission.max_range_m
            speed = float(obs[0, 7:10].norm()) * self.mission.velocity_limit_mps
            angular = float(obs[0, 10:13].norm()) * self.mission.angular_velocity_limit_radps
            _, _, aligned = compute_camera_pointing(obs[:, 3:7], inputs["pointing_direction"],
                                                    self.mission.camera_alignment_tolerance_deg)
            stable = (abs(distance - self.mission.standoff_m) <= self.mission.standoff_tolerance_m
                      and speed <= self.mission.velocity_limit_mps and bool(aligned[0])
                      and angular <= self.mission.angular_velocity_limit_radps
                      and not bool(goal_finishing(inputs, self.mission)[0]))
        self.stable_steps = self.stable_steps + 1 if stable else 0
        if not inspection:
            self.remaining = 0
        # Earn a full burst from already completed clean inspection, so even early stops stay below 5%.
        earned = math.floor((self.inspection_steps + int(inspection)) * RECOVERY_POLICY["inspection_fraction"])
        if (self.enabled and not self.remaining and stable
                and self.stable_steps >= RECOVERY_POLICY["stable_steps"]
                and self.clean_steps >= RECOVERY_POLICY["minimum_clean_steps"]
                and self.inspection_steps >= self.next_inspection_step
                and earned - self.perturbed_steps >= RECOVERY_POLICY["burst_steps"]):
            direction = torch.tensor([self.random.gauss(0, 1) for _ in range(3)], device=action.device,
                                     dtype=action.dtype)
            self.direction = direction / direction.norm().clamp_min(1e-8)
            self.remaining = RECOVERY_POLICY["burst_steps"]
            self.bursts.append({"start_step": step, "steps": 0, "direction_world": self.direction.tolist(),
                                "requested_force_n": self.mission.max_thrust_n * RECOVERY_POLICY["force_fraction"]})
        perturb = (inspection and self.enabled and self.remaining > 0
                   and not bool(goal_finishing(inputs, self.mission)[0]))
        executed = action.detach().clone()
        if perturb:
            executed[:, :3] += self.direction * RECOVERY_POLICY["force_fraction"]
        # Keep the command delta small; the existing environment applies the vehicle's actuator envelope.
        # Imposing a force-norm limit here would incorrectly shrink valid ideal per-axis teacher commands.
        executed.clamp_(-1, 1)
        self.pending = (inspection, perturb)
        return executed

    def after_step(self):
        """Count only commands whose physics step succeeded, including interrupted burst lengths."""
        if self.pending is None:
            raise RuntimeError("Recovery perturbation has no pending step")
        inspection, perturb = self.pending
        self.inspection_steps += int(inspection)
        if perturb:
            self.perturbed_steps += 1
            self.remaining -= 1
            self.clean_steps = self.stable_steps = 0
            self.bursts[-1]["steps"] += 1
            if not self.remaining:
                self.next_inspection_step = self.inspection_steps + self.spacing + self.random.randint(0, 100)
        else:
            self.clean_steps += 1
        self.pending = None

    def summary(self):
        """Report planned mode separately from actual perturbations, including zero-burst episodes."""
        bursts = [burst for burst in self.bursts if burst["steps"]]
        return {"enabled": self.enabled, "seed": self.seed, "policy": dict(RECOVERY_POLICY),
                "inspection_steps": self.inspection_steps, "perturbed_steps": self.perturbed_steps,
                "burst_count": len(bursts), "bursts": bursts}


def collect_demonstrations(reference, options, folder, *, services):
    """Fill weighted family quotas using actual maneuver compensation; replace only unsafe or incomplete examples."""
    from autonomous.behavior_cloning.p2_dataset import IDENTITY_KEYS, load_demonstrations

    teacher = services.verify_reference(reference)
    settings = read_json(teacher / "settings.json")
    if settings is None:
        raise ValueError("Teacher directory also needs its frozen settings.json")
    config = read_json(teacher / "teacher_run_config.json")
    parameters = read_json(teacher / "teacher_experiment.json")["parameters"]
    tested = {scenario_family(scenario["name"]) for scenario in settings["scenarios"]}
    validated = {scenario_family(scenario["name"]) for scenario in settings["validation_scenarios"]}
    names = [name for name in COLLECTION_FAMILIES if name in tested & validated]
    if not names:
        raise ValueError("Teacher has no shared search/validation scenario families")
    quotas, mixed_quota, recovery_quotas = collection_quotas(names, options["episodes"])
    table = settings.get("viewpoint_table")
    folder = Path(folder)
    checkpoint = StageCheckpoint(folder, {"stage": "collect", "teacher": reference,
        "options": scientific_options(options)}, resume=options.get("resume", False))
    completed = checkpoint.load("completed")
    if completed is not None:
        services.verify_reference(completed)
        return completed
    dataset = folder / "dataset"
    dataset.mkdir(exist_ok=True)
    counts, manifest, mixed_count = dict.fromkeys(names, 0), None, 0
    recovery_counts = {name: {"clean": 0, "perturbed": 0} for name in names}
    forbidden = {s["seed"] for key in ("scenarios", "validation_scenarios") for s in settings[key]}
    used_seeds = set(forbidden)
    base_steps = config["episode_length_steps"]
    limits = read_json(teacher / "acceptance_limits.json")
    atomic_json(folder / "collection_budget.json", {"mode": "actual_maneuver_time", "base_steps": base_steps,
                "hard_cap_steps": max_case_steps(base_steps)})
    completed_rounds = 0
    for round_index in range(COLLECTION_ROUNDS):
        raise_if_stopping()
        plan_name = f"round_{round_index + 1:02d}_plan"
        scenarios = checkpoint.load(plan_name)
        if scenarios is None:
            missing = {name: {mode: recovery_quotas[name][mode] - recovery_counts[name][mode]
                              for mode in ("clean", "perturbed")} for name in names}
            scenarios = collection_round(options["seed"] + 200000 + round_index * 10000, names, missing,
                                         mixed_quota - mixed_count, base_steps=base_steps, viewpoint_table=table)
            # Save before launching: interruption must not replace an unfinished case with a new seed.
            checkpoint.commit(plan_name, scenarios)
        if not scenarios:
            break
        if used_seeds & {s["seed"] for s in scenarios}:
            raise ValueError("Collection seeds overlap existing development data")
        used_seeds.update(s["seed"] for s in scenarios)
        # All cases share a base budget; actual lengths are determined by completed maneuver cycles.
        batch = folder / f"batch_{round_index + 1:02d}_{base_steps}"
        batch_config = deepcopy(config)
        flight = services.runner_factory({"base_config": batch_config, "limits": limits,
                                "resume": options.get("resume", False),
                                "timeout_seconds": options.get("wall_minutes", 240) * 60},
                               runtime_args=("--bc-dataset-dir", str(batch / "dataset"),))
        atomic_json(folder / "collection_progress.json", {"state": "running", "round": round_index + 1,
                    "quotas": quotas, "qualified": counts, "mixed_viewpoint": {"quota": mixed_quota,
                    "qualified": mixed_count}, "base_steps": base_steps, "episode_steps": base_steps,
                    "active_batch": batch.name, "recorded_before_batch": len(manifest["episodes"]) if manifest else 0,
                    "last_rejections": [e for e in (manifest or {}).get("episodes", []) if not e["qualified"]][-3:]})
        round_name = f"round_{round_index + 1:02d}_cases"
        uncommitted = checkpoint.load(round_name) is None
        if uncommitted:
            flight.run(batch, parameters, scenarios)
        # Rebuild in original round/case order from committed batches. The aggregate manifest is
        # published last, so a crash during copying cannot duplicate a case or increment a quota twice.
        received = read_json(batch / "dataset/manifest.json")
        if (not received or received.get("status") != "completed"
                or received.get("admission_policy") != "safe_demonstrations"):
            raise ValueError("Collection did not produce a complete demonstration recording")
        if uncommitted:
            checkpoint.commit(round_name, {"batch": str(batch)}, artifact_paths=[batch / "dataset"])
        if any(entry["qualified"] for entry in received["episodes"]):
            load_demonstrations(batch / "dataset")
        if manifest is None:
            manifest = {**deepcopy(received), "episodes": [], "status": "recording",
                        "collection": {"base_steps": base_steps, "budget_mode": "actual_maneuver_time", "quotas": quotas,
                                       "mixed_viewpoint_quota": mixed_quota, "recovery_quotas": recovery_quotas,
                                       "recovery_policy": RECOVERY_POLICY}}
        if any(received.get(key) != manifest.get(key) for key in IDENTITY_KEYS):
            raise ValueError("Collection batches have different teacher or state contracts")
        for entry, scenario in zip(received["episodes"], scenarios, strict=True):
            if entry["seed"] != scenario["seed"]:
                raise ValueError("Recorded episode does not match its collection plan")
            if entry.get("samples", 0) < 1:
                raise ValueError("Collection recording is empty; inspect the native worker")
            family = scenario_family(scenario["name"])
            mixed = family == "viewpoint" and scenario.get("coverage_required", True)
            source = (batch / "dataset" / entry["file"]).resolve(strict=True)
            if source.parent != (batch / "dataset").resolve():
                raise ValueError("Collection shard escapes its batch directory")
            if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError("Collection shard hash mismatch")
            episode = len(manifest["episodes"]) + 1
            filename = f"episode_{episode:05d}.npz"
            shutil.copyfile(source, dataset / filename)
            manifest["episodes"].append({**entry, "episode": episode, "file": filename,
                                        "scenario_family": family, "episode_steps": entry["samples"],
                                        "base_steps": base_steps, **({"scenario_variant": "mixed"} if mixed else {}),
                                        "plan": scenario})
            if entry["qualified"] and entry["completed"]:
                counts[family] += 1
                mixed_count += int(mixed)
                mode = "perturbed" if scenario["recovery_perturbation"]["enabled"] else "clean"
                recovery_counts[family][mode] += 1
        atomic_json(dataset / "manifest.json", manifest)
        completed_rounds += 1
    qualified = all(counts[name] >= quotas[name] for name in names) and mixed_count >= mixed_quota
    if manifest is None:
        raise RuntimeError("No demonstrations were recorded")
    manifest["status"] = "verifying" if qualified else "insufficient_qualified_episodes"
    atomic_json(dataset / "manifest.json", manifest)
    # Array/hash errors are infrastructure failures, not a reason to replace the flight with another seed.
    if any(entry["qualified"] for entry in manifest["episodes"]):
        load_demonstrations(dataset)
    manifest["status"] = "completed" if qualified else "insufficient_qualified_episodes"
    atomic_json(dataset / "manifest.json", manifest)
    atomic_json(folder / "collection_progress.json", {"state": manifest["status"], "round": completed_rounds,
                "quotas": quotas, "qualified": counts, "mixed_viewpoint": {"quota": mixed_quota,
                "qualified": mixed_count}, "base_steps": base_steps,
                "last_rejections": [e for e in manifest["episodes"] if not e["qualified"]][-3:]})
    atomic_json(dataset / "learning_context.json", {"teacher": reference, "scenario_types": names,
                                                     "excluded_seeds": sorted(used_seeds)})
    if not qualified:
        raise ValueError("Demonstration quotas were not met after three rounds; excluded episodes are retained")
    result = services.artifact_reference("dataset", dataset)
    checkpoint.commit("completed", result, artifact_paths=[dataset / "manifest.json", dataset / "learning_context.json"])
    return result


def collection_quotas(names, episodes):
    """Weighted per-family quotas of one collection request, its mixed viewpoint share and recovery splits.

    About half of each family's cases are perturbed; odd quotas alternate the extra perturbed case by family.
    """
    validate_episode_count(episodes, names, "collect")
    quotas = dict(episode_count_plan(names, "collect")["allocations"][str(episodes)])
    recovery, extra_perturbed = {}, False
    for name in names:
        perturbed = quotas[name] // 2 + int(quotas[name] % 2 and extra_perturbed)
        recovery[name] = {"clean": quotas[name] - perturbed, "perturbed": perturbed}
        if quotas[name] % 2:
            extra_perturbed = not extra_perturbed
    return quotas, mixed_viewpoint_count(quotas.get("viewpoint", 0)), recovery


def collection_round(seed, names, missing, mixed, *, base_steps, viewpoint_table=None):
    """Plan one round's missing cases in family order: missing[family] = {clean, perturbed} counts to fly.

    mixed is the number of missing mixed viewpoint cases, planned first among the viewpoint cases. They take their
    proportional share (rounded down) of the family's perturbed cases, so mixed and pure cases are both about half
    perturbed; the family's clean/perturbed counts are unchanged.
    """
    scenarios = []
    for family_index, name in enumerate(names):
        clean, perturbed = missing[name]["clean"], missing[name]["perturbed"]
        count, variant = clean + perturbed, mixed if name == "viewpoint" else 0
        if count < 1:
            continue
        mixed_perturbed = variant * perturbed // count
        modes = (["clean"] * (variant - mixed_perturbed) + ["perturbed"] * mixed_perturbed
                 + ["clean"] * (clean - variant + mixed_perturbed) + ["perturbed"] * (perturbed - mixed_perturbed))
        planned = demonstration_scenarios(seed + family_index * 1000, name, count, base_steps=base_steps,
                                          viewpoint_table=viewpoint_table, mixed=variant)
        for case, mode in zip(planned, modes, strict=True):
            case["recovery_perturbation"] = {"enabled": mode == "perturbed", "seed": case["seed"] + 700000}
        scenarios.extend(planned)
    return scenarios


def demonstration_scenarios(seed: int, family: str, count: int, *, base_steps: int, viewpoint_table=None,
                            mixed: int = 0) -> list[dict]:
    """Freeze varied cycles, goals and base-clock trigger points; actual flights supply extra maneuver steps.

    maneuvers cases fly 1-2 Hover and 1-2 Abort cycles and cycle one special per case (MANEUVER_SPECIALS: early
    Continue, interrupted or settled Abort from Hover, outer-orbit stay). viewpoint cases fly the first mixed
    cases inside Total cruise and the rest as pure goal sequences, all naming the scene's viewpoint table.
    """
    if family not in COLLECTION_FAMILIES or type(count) is not int or count < 1:
        raise ValueError('Choose a supported collection family and positive count')
    if type(base_steps) is not int or not 100 <= base_steps <= MAX_EPISODE_STEPS:
        raise ValueError(f'Collection requires a base budget in [100, {MAX_EPISODE_STEPS}]')
    if type(mixed) is not int or not 0 <= mixed <= (count if family == 'viewpoint' else 0):
        raise ValueError('Only viewpoint collections have mixed cases, at most one per case')
    table = viewpoint_table_sha256(viewpoint_table) if family == 'viewpoint' else None
    randomizer = random.Random(seed)
    result = []
    for episode in range(count):
        case = {'name': f'{family}_{episode + 1}', 'seed': seed + episode, 'commands': [], 'collection': True,
                'base_steps': base_steps}
        if family == 'maneuvers':
            cycles = maneuver_cycles(randomizer, MANEUVER_SPECIALS[episode % len(MANEUVER_SPECIALS)])
            case['commands'] = maneuver_commands(randomizer, base_steps, cycles)
        elif family == 'viewpoint':
            if episode < mixed:
                case['commands'] = mixed_viewpoint_commands(randomizer, base_steps)
            else:
                case.update(commands=pure_viewpoint_commands(randomizer), coverage_required=False)
            case['viewpoint_table'] = table
        result.append(case)
    return result


def assess_demonstration(assessment: dict, scenario: dict, limits: AcceptanceLimits) -> dict:
    """Admit safe, complete demonstrations without requiring high coverage.

    New plans must finish the base budget and every planned cycle. Historical fixed-budget plans may
    retain their unissued reserve-cancelled commands. Every issued request must complete or be interrupted by a
    planned later command, and a Hover that was not interrupted must settle and hold. Strict stage 1/4 flight
    qualification remains separate; low coverage alone never causes collection retries.
    """
    schedule, outcomes = assessment.get("schedule") or {}, assessment["outcomes"]
    reasons = [name for name, margin in assessment["constraints"].items()
               if name not in {"coverage", "maneuvers", "abort_time"}
               and (not math.isfinite(margin) or margin > 0)]
    if "base_steps" in scenario and not schedule.get("schedule_complete"):
        reasons.append((schedule.get("budget") or {}).get("failure_reason") or "incomplete_budget_or_schedule")
    issued = {name: sum(item["command"] == name for item in schedule.get("executed", [])) for name in outcomes}
    if any(issued[name] > item["completed"] + item["interrupted"] for name, item in outcomes.items()):
        reasons.append("unfinished_maneuver")
    if any(item["failed"] for item in outcomes.values()):
        reasons.append("failed_maneuver")
    if any(not segment.get("interrupted") and not limits.hover_settled(segment)
           for segment in assessment.get("hover_segments", [])):
        reasons.append("unstable_hover")
    if issued["abort"] and not abort_time_met(assessment["constraints"]):
        reasons.append("abort_time")
    required = {"nominal": (), "maneuvers": ("hover", "abort"), "viewpoint": ("viewpoint",)}
    family = scenario_family(scenario["name"])
    if family not in required:
        raise ValueError("Unsupported demonstration scenario family")
    if any(not issued[name] for name in required[family]):
        reasons.append("missing_scenario_maneuver")
    return {"policy": "safe_demonstrations", "accepted": not reasons, "reasons": sorted(set(reasons)),
            "completed_cycles": {"hover": outcomes["hover"]["completed"],
                                 "abort_return": min(outcomes["abort"]["completed"],
                                                     outcomes["return_to_inspect"]["completed"]),
                                 "viewpoint": outcomes["viewpoint"]["completed"]}}
