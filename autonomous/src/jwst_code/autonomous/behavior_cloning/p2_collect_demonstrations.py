"""Plan and collect balanced teacher demonstrations, replacing only unsafe or incomplete flights.

Native execution and artifact verification are supplied by the workflow services. Scenario scheduling
and physical transitions remain in the shared cases and environment.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
import random
import shutil
from pathlib import Path

from autonomous.environment.definitions import MissionPhase
from autonomous.environment.flight_math import compute_camera_pointing

from autonomous.behavior_cloning.flight_evaluation import AcceptanceLimits
from autonomous.behavior_cloning.flight_cases import SCENARIO_FAMILIES, validate_episode_count
from autonomous.evaluation.artifact_io import atomic_json, read_json
from autonomous.behavior_cloning.workflow_checkpoint import StageCheckpoint, raise_if_stopping, scientific_options

COLLECTION_ROUNDS = 3
COLLECTION_HISTORY_STEPS = 4
COLLECTION_FAMILIES = SCENARIO_FAMILIES


RECOVERY_POLICY = {"force_fraction": 0.05, "burst_steps": 20, "inspection_fraction": 0.05,
                   "minimum_clean_steps": 100, "stable_steps": 20}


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
                      and angular <= self.mission.angular_velocity_limit_radps)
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
        perturb = inspection and self.enabled and self.remaining > 0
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
    """Balance validated families using actual maneuver compensation; replace only unsafe or incomplete examples."""
    from autonomous.behavior_cloning.p2_dataset import load_demonstrations

    teacher = services.verify_reference(reference)
    settings = read_json(teacher / "settings.json")
    if settings is None:
        raise ValueError("Teacher directory also needs its frozen settings.json")
    config = read_json(teacher / "teacher_run_config.json")
    parameters = read_json(teacher / "teacher_experiment.json")["parameters"]
    tested = {scenario["name"].rsplit("_", 1)[0] for scenario in settings["scenarios"]}
    validated = {scenario["name"].rsplit("_", 1)[0] for scenario in settings["validation_scenarios"]}
    names = [name for name in COLLECTION_FAMILIES if name in tested & validated]
    if not names:
        raise ValueError("Teacher has no shared search/validation scenario families")
    validate_episode_count(options["episodes"], names, "collect")
    folder = Path(folder)
    checkpoint = StageCheckpoint(folder, {"stage": "collect", "teacher": reference,
        "options": scientific_options(options)}, resume=options.get("resume", False))
    completed = checkpoint.load("completed")
    if completed is not None:
        services.verify_reference(completed)
        return completed
    dataset = folder / "dataset"
    dataset.mkdir(exist_ok=True)
    quotas = {name: options["episodes"] // len(names) for name in names}
    counts, manifest = dict.fromkeys(names, 0), None
    recovery_quotas = {}
    extra_perturbed = False
    for name in names:
        perturbed = quotas[name] // 2 + int(quotas[name] % 2 and extra_perturbed)
        recovery_quotas[name] = {"clean": quotas[name] - perturbed, "perturbed": perturbed}
        if quotas[name] % 2:
            extra_perturbed = not extra_perturbed
    recovery_counts = {name: {"clean": 0, "perturbed": 0} for name in names}
    forbidden = {s["seed"] for key in ("scenarios", "validation_scenarios") for s in settings[key]}
    used_seeds = set(forbidden)
    base_steps = config["episode_length_steps"]
    limits = read_json(teacher / "acceptance_limits.json")
    atomic_json(folder / "collection_budget.json", {"mode": "actual_maneuver_time", "base_steps": base_steps,
                "hard_cap_steps": min(base_steps * 3, 864000)})
    completed_rounds = 0
    for round_index in range(COLLECTION_ROUNDS):
        raise_if_stopping()
        plan_name = f"round_{round_index + 1:02d}_plan"
        scenarios = checkpoint.load(plan_name)
        if scenarios is None:
            scenarios = []
            for family_index, name in enumerate(names):
                missing = quotas[name] - counts[name]
                if missing:
                    seed = options["seed"] + 200000 + round_index * 10000 + family_index * 1000
                    planned = demonstration_scenarios(seed, name, missing, base_steps=base_steps)
                    modes = [mode for mode in ("clean", "perturbed")
                             for _ in range(recovery_quotas[name][mode] - recovery_counts[name][mode])]
                    for case, mode in zip(planned, modes, strict=True):
                        case["recovery_perturbation"] = {"enabled": mode == "perturbed", "seed": case["seed"] + 700000}
                    scenarios.extend(planned)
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
                               runtime_args=("--bc-dataset-dir", str(batch / "dataset"),
                                             "--bc-history-steps", str(COLLECTION_HISTORY_STEPS)))
        atomic_json(folder / "collection_progress.json", {"state": "running", "round": round_index + 1,
                    "quotas": quotas, "qualified": counts, "base_steps": base_steps, "episode_steps": base_steps,
                    "active_batch": batch.name, "recorded_before_batch": len(manifest["episodes"]) if manifest else 0,
                    "last_rejections": [e for e in (manifest or {}).get("episodes", []) if not e["qualified"]][-3:]})
        round_name = f"round_{round_index + 1:02d}_cases"
        if checkpoint.load(round_name) is None:
            flight.run(batch, parameters, scenarios)
            received = read_json(batch / "dataset/manifest.json")
            if (not received or received.get("status") != "completed"
                    or received.get("admission_policy") != "safe_demonstrations"):
                raise ValueError("Collection did not produce a complete demonstration recording")
            checkpoint.commit(round_name, {"batch": str(batch)}, artifact_paths=[batch / "dataset"])
        # Rebuild in original round/case order from committed batches. The aggregate manifest is
        # published last, so a crash during copying cannot duplicate a case or increment a quota twice.
        received = read_json(batch / "dataset/manifest.json")
        if (not received or received.get("status") != "completed"
                or received.get("admission_policy") != "safe_demonstrations"):
            raise ValueError("Collection did not produce a complete demonstration recording")
        if any(entry["qualified"] for entry in received["episodes"]):
            load_demonstrations(batch / "dataset")
        if manifest is None:
            manifest = {**deepcopy(received), "episodes": [], "status": "recording",
                        "collection": {"base_steps": base_steps, "budget_mode": "actual_maneuver_time", "quotas": quotas,
                                       "recovery_quotas": recovery_quotas, "recovery_policy": RECOVERY_POLICY}}
        if any(received.get(key) != manifest.get(key)
               for key in ("contract_hash", "teacher", "history_steps", "planning_parameters", "admission_policy")):
            raise ValueError("Collection batches have different teacher or state contracts")
        for entry, scenario in zip(received["episodes"], scenarios, strict=True):
            if entry["seed"] != scenario["seed"]:
                raise ValueError("Recorded episode does not match its collection plan")
            if entry.get("samples", 0) < 1:
                raise ValueError("Collection recording is empty; inspect the native worker")
            family = scenario["name"].rsplit("_", 1)[0]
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
                                        "base_steps": base_steps,
                                        "plan": scenario})
            if entry["qualified"] and entry["completed"]:
                counts[family] += 1
                mode = "perturbed" if scenario["recovery_perturbation"]["enabled"] else "clean"
                recovery_counts[family][mode] += 1
        atomic_json(dataset / "manifest.json", manifest)
        completed_rounds += 1
    qualified = all(counts[name] >= quotas[name] for name in names)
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
                "quotas": quotas, "qualified": counts, "base_steps": base_steps,
                "last_rejections": [e for e in manifest["episodes"] if not e["qualified"]][-3:]})
    atomic_json(dataset / "learning_context.json", {"teacher": reference, "scenario_types": names,
                                                     "excluded_seeds": sorted(used_seeds)})
    if not qualified:
        raise ValueError("Demonstration quotas were not met after three rounds; excluded episodes are retained")
    result = services.artifact_reference("dataset", dataset)
    checkpoint.commit("completed", result, artifact_paths=[dataset / "manifest.json", dataset / "learning_context.json"])
    return result


def demonstration_scenarios(seed: int, family: str, count: int, *, base_steps: int) -> list[dict]:
    """Freeze varied cycle counts/order and base-clock trigger points; actual flights supply extra steps."""
    if family not in COLLECTION_FAMILIES or type(count) is not int or count < 1:
        raise ValueError('Choose a supported collection family and positive count')
    if type(base_steps) is not int or not 100 <= base_steps <= 864000:
        raise ValueError('Collection requires a base budget in [100, 864000]')
    randomizer = random.Random(seed)
    result = []
    for episode in range(count):
        cycles = (['hover'] * randomizer.randint(1, 3) if family == 'hover'
                  else ['abort_return'] * randomizer.randint(1, 2) if family == 'abort_return'
                  else ['hover'] * randomizer.randint(1, 2) + ['abort_return'] * randomizer.randint(1, 2)
                  if family == 'combined' else [])
        randomizer.shuffle(cycles)
        # Stratified base-clock positions leave an inspection interval before, between and after cycles.
        commands, prior_event = [], None
        for index, name in enumerate(cycles):
            trigger = int(base_steps * (index + randomizer.uniform(.4, .8)) / (len(cycles) + 1))
            start = {'command': 'hover' if name == 'hover' else 'abort', 'phase': 'inspect',
                     'delay_steps': 0, 'trigger_step': max(1, trigger)}
            if prior_event:
                start['after_event'] = prior_event
            end = ({'command': 'continue_inspection', 'phase': 'hover', 'delay_steps': 0,
                    'after_event': 'hover_completed_event', 'stable_hover': True} if name == 'hover'
                   else {'command': 'return_to_inspect', 'phase': 'outer_orbit', 'delay_steps': 0,
                         'after_event': 'abort_completed_event'})
            prior_event = 'hover_inspect_completed_event' if name == 'hover' else 'return_completed_event'
            commands.extend((start, end))
        result.append({'name': f'{family}_{episode + 1}', 'seed': seed + episode,
                       'commands': commands, 'collection': True, 'base_steps': base_steps})
    return result


def assess_demonstration(assessment: dict, scenario: dict, limits: AcceptanceLimits) -> dict:
    """Admit safe, complete demonstrations without requiring high coverage.

    New plans must finish the base budget and every planned cycle. Historical fixed-budget plans may
    retain their unissued reserve-cancelled commands. Issued cycles must finish and Hover must settle/hold.
    Strict stage 1/4 flight qualification remains separate; low coverage alone never causes collection retries.
    """
    summary, schedule = assessment["summary"], assessment.get("schedule") or {}
    reasons = [name for name, margin in assessment["constraints"].items()
               if name not in {"coverage", "maneuvers", "abort_time"}
               and (not math.isfinite(margin) or margin > 0)]
    if "base_steps" in scenario and not schedule.get("schedule_complete"):
        reasons.append((schedule.get("budget") or {}).get("failure_reason") or "incomplete_budget_or_schedule")
    issued = {name: sum(item["command"] == name for item in schedule.get("executed", []))
              for name in ("hover", "continue_inspection", "abort", "return_to_inspect")}
    actual = {"hover": summary["hover_completed_count"],
              "continue_inspection": summary["hover_inspect_completed_count"],
              "abort": summary["abort_completed_count"], "return_to_inspect": summary["return_to_inspect_count"]}
    if any(actual[name] < count for name, count in issued.items()):
        reasons.append("unfinished_maneuver")
    if issued["hover"] != issued["continue_inspection"] or issued["abort"] != issued["return_to_inspect"]:
        reasons.append("unfinished_cycle")
    if any(summary[name] for name in
           ("hover_failed_count", "hover_inspect_failed_count", "abort_failed_count", "return_failed_count")):
        reasons.append("failed_maneuver")
    if any(segment["stable_s"] + 1e-8 < limits.hover_hold_seconds or segment["settle_s"] is None
           or segment["settle_s"] > limits.maximum_hover_settle_seconds
           for segment in assessment.get("hover_segments", [])):
        reasons.append("unstable_hover")
    if issued["abort"] and assessment["constraints"].get("abort_time", 1) > 0:
        reasons.append("abort_time")
    family = scenario["name"].rsplit("_", 1)[0]
    required = {"nominal": (), "hover": ("hover",), "abort_return": ("abort",),
                "combined": ("hover", "abort")}
    if family not in required:
        raise ValueError("Unsupported demonstration scenario family")
    if any(not issued[name] for name in required[family]):
        reasons.append("missing_scenario_maneuver")
    return {"policy": "safe_demonstrations", "accepted": not reasons, "reasons": sorted(set(reasons)),
            "completed_cycles": {"hover": min(actual["hover"], actual["continue_inspection"]),
                                 "abort_return": min(actual["abort"], actual["return_to_inspect"])}}
