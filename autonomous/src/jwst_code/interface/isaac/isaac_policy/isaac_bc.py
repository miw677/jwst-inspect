"""Validate BC checkpoint paths, restore trained control limits and construct the core BC controller."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from autonomous.environment.parameter_settings import DYNAMICS_PARAMETER_NAMES


def resolve_checkpoint(checkpoint: str, *, check_files=True) -> str:
    """Require a single local model file; model deserialization is deferred to the flight worker."""
    if not checkpoint.strip():
        raise ValueError("BC requires a checkpoint produced by autonomous.behavior_cloning.p3_train")
    if not check_files:
        return checkpoint
    path = Path(checkpoint).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("BC checkpoint must be a file")
    return str(path)


def configure_mission(mission, args):
    """Restore trained force, torque, speed, cruise and planner settings before scene-contract validation."""
    from autonomous.behavior_cloning.bc_model import read_checkpoint

    payload = read_checkpoint(args.checkpoint)
    contract = payload["mission_contract"]
    requested_orbits = getattr(args, "resolved_run_config", {}).get("solar_dynamics", False)
    if bool(contract.get("external_dynamics")) != requested_orbits:
        raise ValueError("BC checkpoint orbital dynamics differs from the selected flight configuration")
    plan = getattr(args, "experiment_plan", None)
    for name in DYNAMICS_PARAMETER_NAMES:
        if plan and name in plan["parameters"] and plan["parameters"][name] != contract[name]:
            raise ValueError(f"BC experiment {name} differs from the trained control-limit contract")
    planning = payload.get("planning_parameters", {})
    for name, value in planning.items():
        if name not in ("coverage_half_angle_deg", "nbv_travel_weight", "nbv_goal_tolerance_deg"):
            raise ValueError("Unknown BC planner parameter")
        if plan and name in plan["parameters"] and plan["parameters"][name] != value:
            raise ValueError("BC experiment differs from the trained planner configuration")
    configured = replace(mission, **planning, survey_mode=contract.get("survey_mode", "directional"),
                         **{name: contract[name] for name in (
        *DYNAMICS_PARAMETER_NAMES, "maneuver_cruise_speed_mps",
    )})
    args._bc_checkpoint = (Path(args.checkpoint).expanduser().resolve(), payload)
    return configured


def create_controller(environment, args):
    """Attach the learned policy to shared PhysX execution with no automatic Scripted maneuver substitution."""
    from autonomous.controllers.bc_controller import BCFlightController

    prepared = getattr(args, "_bc_checkpoint", None)
    if prepared is not None:
        del args._bc_checkpoint
        if prepared[0] != Path(args.checkpoint).expanduser().resolve():
            raise ValueError("BC checkpoint path changed after mission configuration")
    controller = BCFlightController(environment.mission_cfg, args.checkpoint, device=environment.device,
                                    checkpoint_payload=None if prepared is None else prepared[1])
    return controller, controller.metadata
