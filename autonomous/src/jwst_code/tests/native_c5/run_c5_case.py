"""Native test-only fault injection; production controller, dynamics and gates remain unchanged.

Run inside a Slurm GPU allocation from the jwst_code checkout. Each case has a fixed reset,
a normal flight prefix and one velocity replacement. No pose change is made at injection.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace


def save(path, value):
    """Write a team-readable evidence receipt without changing existing access policies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def vector(value):
    return value.detach().cpu().tolist()


def install_test_hooks(options):
    """Patch this process only after Isaac startup; keep the application algorithms unmodified."""
    import torch
    from autonomous.environment.definitions import MissionPhase, TargetRelativeState
    from autonomous.environment.inspection_environment import InspectionEnvironment
    from interface.isaac import isaac_simulation_adapter as adapter

    original_reset = InspectionEnvironment.reset

    def fixed_reset(task, *args, **kwargs):
        state = original_reset(task, *args, **kwargs)
        axis = torch.as_tensor(task.mission_cfg.approach_axis_xyz, device=task.device, dtype=state.position_m.dtype)
        axis = axis / torch.linalg.vector_norm(axis)
        direction = axis.expand_as(state.position_m)
        radius = (task.mission_cfg.approach_start_min_m + task.mission_cfg.approach_start_max_m) / 2
        ids = args[0] if args and args[0] is not None else torch.arange(task.num_envs, device=task.device)
        task.planner.select_and_lock_goal(ids, direction, task._covered)
        return TargetRelativeState(direction * radius, state.quaternion_xyzw,
                                   torch.zeros_like(state.linear_velocity_mps),
                                   torch.zeros_like(state.angular_velocity_radps))

    InspectionEnvironment.reset = fixed_reset
    original_loop = adapter.run_inspection

    def instrumented_loop(args, environment, controller, recorder, **kwargs):
        mission = environment.mission_cfg
        original_inputs = environment.get_controller_inputs
        original_end = kwargs.get("on_step_end")
        tick = 0
        inspection_steps = 0
        event = None
        reference = json.loads(options.reference.read_text()) if options.reference else None
        start = time.monotonic()
        save(options.output / "protocol.json", {
            "case": options.phase + "_" + options.outcome, "fixed_reset": True,
            "injection": "one instantaneous inward velocity replacement; pose unchanged",
            "mission": asdict(mission), "controller": asdict(controller.policy_cfg),
            "seed": options.seed, "approach_trigger_offset_m": options.approach_offset,
            "inspection_steps_before_injection": options.inspection_steps,
            "maximum_steps": options.steps, "near_miss_max_clearance_m": options.near_clearance,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "scene": environment.get_scene_metadata(),
        })

        def current_inputs(observation):
            nonlocal inspection_steps, event
            state = environment._read_inspector_state()
            radius = float(torch.linalg.vector_norm(state.position_m[0]).item())
            phase = environment.flight_state()["phase"]
            if phase == "inspect":
                inspection_steps += 1
            trigger = ((options.phase == "approach" and phase == "approach"
                        and radius <= mission.standoff_m + options.approach_offset)
                       or (options.phase == "inspection" and phase == "inspect"
                           and inspection_steps >= options.inspection_steps))
            if event is None and trigger and tick >= options.minimum_prefix:
                position = state.position_m.clone()
                radial = position / torch.linalg.vector_norm(position, dim=1, keepdim=True)
                clearance = radius - mission.keepout_m
                # Per-world-axis independent force limits: this is an upper bound on radial braking.
                max_radial_accel = mission.max_thrust_n / mission.mass_kg * float(radial[0].abs().sum())
                if options.outcome == "termination":
                    speed = math.sqrt(2 * max_radial_accel * clearance * options.breach_factor)
                else:
                    speed = mission.velocity_limit_mps * options.near_speed_fraction
                if options.speed is not None:
                    speed = options.speed
                if reference:
                    delta = max(abs(a - b) for a, b in zip(vector(position[0]), reference["position_m"]))
                    if tick != reference["injection_before_step"] or delta > options.pair_tolerance:
                        raise ValueError(f"Pair prefix differs: step={tick}, position delta={delta}")
                before_velocity = vector(state.linear_velocity_mps[0])
                angular = state.angular_velocity_radps.clone()
                velocity = torch.cat((-radial * speed, angular), dim=1)
                ids = torch.arange(environment.num_envs, device=environment.device)
                environment._inspector.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
                refreshed = environment._read_inspector_state()
                observation = {"policy": environment.task.build_policy_observation(refreshed)}
                event = {
                    "phase": phase, "injection_before_step": tick, "simulation_time_s": tick * mission.dt_s,
                    "position_m": vector(position[0]), "quaternion_xyzw": vector(state.quaternion_xyzw[0]),
                    "range_m": radius, "keepout_m": mission.keepout_m, "clearance_m": clearance,
                    "velocity_before_mps": before_velocity, "velocity_after_mps": vector(refreshed.linear_velocity_mps[0]),
                    "angular_velocity_radps": vector(angular[0]), "inward_speed_mps": speed,
                    "speed_limit_mps": mission.velocity_limit_mps,
                    "radial_braking_upper_bound_mps2": max_radial_accel,
                    "ideal_minimum_stopping_distance_m": speed * speed / (2 * max_radial_accel),
                    "injection_exceeds_speed_limit": speed > mission.velocity_limit_mps,
                    "pose_unchanged": bool(torch.allclose(position, refreshed.position_m, atol=1e-6, rtol=0)),
                    "paired_reference": str(options.reference) if reference else None,
                }
                save(options.output / "injection.json", event)
                print("C5 injection " + json.dumps(event), flush=True)
            return original_inputs(observation)

        def step_end(step, action, row):
            nonlocal tick
            tick = step
            if original_end:
                original_end(step, action, row)
            if step % options.progress_every == 0 or row.get("keepout_violation"):
                progress = {"step": step, "phase": row.get("phase"), "range_m": row.get("range_m"),
                            "speed_mps": row.get("speed_mps"), "injected": event is not None,
                            "wall_s": time.monotonic() - start}
                save(options.output / "test_progress.json", progress)
                print("C5 progress " + json.dumps(progress), flush=True)

        environment.get_controller_inputs = current_inputs
        kwargs["on_step_end"] = step_end
        result = original_loop(args, environment, controller, recorder, **kwargs)
        if event is None:
            raise RuntimeError("The required flight phase/trigger point was never reached")
        evaluate(options, mission, event)
        return result

    adapter.run_inspection = instrumented_loop


def evaluate(options, mission, event):
    """Evaluate actual recorded physics; an expected breach is a test pass but remains a failed flight."""
    with (options.output / "metrics/telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    post = [row for row in rows if int(row["step"]) > event["injection_before_step"]]
    prefix = [row for row in rows if int(row["step"]) <= event["injection_before_step"]]
    flags = ("keepout_violation", "corridor_violation", "velocity_violation", "angular_velocity_violation", "outside_range")
    counts = {key: sum(str(row.get(key, 0)).lower() in ("true", "1", "1.0") for row in rows) for key in flags}
    prefix_safe = not any(str(row.get(key, 0)).lower() in ("true", "1", "1.0")
                          for row in prefix for key in flags)
    minimum = min(float(row["range_m"]) for row in post)
    radial_speeds = [sum(float(row[f"position_{axis}_m"]) * float(row[f"linear_velocity_{axis}_mps"])
                        for axis in "xyz") / float(row["range_m"]) for row in post]
    initial_inward = radial_speeds[0] < 0
    turned_outward = any(speed > options.outward_threshold for speed in radial_speeds)
    terminal = rows[-1]["termination_reason"]
    if options.outcome == "termination":
        passed = (counts["keepout_violation"] > 0 and terminal == "keepout_violation" and initial_inward
                  and minimum < mission.keepout_m < event["range_m"] and prefix_safe)
    else:
        passed = (not any(counts.values()) and initial_inward and turned_outward
                  and 0 < minimum - mission.keepout_m <= options.near_clearance
                  and rows[-1]["phase"] == "inspect" and prefix_safe)
    result = {"passed": passed, "case": options.phase + "_" + options.outcome, "rows": len(rows),
              "prefix_steps": event["injection_before_step"], "post_injection_steps": len(post),
              "simulation_seconds": len(rows) * mission.dt_s, "minimum_range_m": minimum,
              "minimum_clearance_m": minimum - mission.keepout_m, "violation_steps": counts,
              "termination_reason": terminal, "initial_motion_inward": initial_inward,
              "turned_outward": turned_outward, "safe_prefix": prefix_safe,
              "final_phase": rows[-1]["phase"], "injection": event,
              "evidence_scope": "keep-out safety boundary, not contact collision physics"}
    save(options.output / "test_result.json", result)
    print("C5 result " + json.dumps(result), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("approach", "inspection"), required=True)
    parser.add_argument("--outcome", choices=("termination", "near_miss"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--minimum-prefix", type=int, default=100)
    parser.add_argument("--inspection-steps", type=int, default=100)
    parser.add_argument("--approach-offset", type=float, default=1.2)
    parser.add_argument("--breach-factor", type=float, default=1.4)
    parser.add_argument("--near-speed-fraction", type=float, default=.999)
    parser.add_argument("--near-clearance", type=float, default=2.0)
    parser.add_argument("--pair-tolerance", type=float, default=.001)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--outward-threshold", type=float, default=.01)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--evaluate-only", action="store_true", help="Check retained native CSV without launching Isaac")
    options = parser.parse_args()
    options.output = options.output.resolve()
    if options.evaluate_only:
        protocol = json.loads((options.output / "protocol.json").read_text())
        event = json.loads((options.output / "injection.json").read_text())
        options.near_clearance = protocol["near_miss_max_clearance_m"]
        return 0 if evaluate(options, SimpleNamespace(**protocol["mission"]), event) else 1
    if options.output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing test: {options.output}")
    options.output.mkdir(parents=True)
    os.umask(0o007)
    from launchers import run_autonomous
    original_simulate = run_autonomous.run_isaac_simulation

    def simulate(args, *, run_config):
        try:
            install_test_hooks(options)
            return original_simulate(args, run_config=run_config)
        except BaseException:
            traceback.print_exc()
            raise

    run_autonomous.run_isaac_simulation = simulate
    sys.argv = [__file__, "--livestream", "0", "--viz", "none", "--device", "cuda:0",
                "--controller", "scripted", "--episodes", "1", "--seed", str(options.seed),
                "--max-steps", str(options.steps), "--run-id", options.output.name,
                "--out-dir", str(options.output / "metrics")]
    return run_autonomous.main()


if __name__ == "__main__":
    raise SystemExit(main())
