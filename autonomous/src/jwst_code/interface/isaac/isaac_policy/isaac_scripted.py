"""Construct the core Scripted controller and describe its use of the shared task planner."""
from __future__ import annotations


# ---- Input and model files --------------------------------------------------------------------

def resolve_checkpoint(checkpoint: str, *, check_files: bool = True) -> str:
    """Reject a model path because Scripted uses explicit core parameters, not a saved model."""
    if checkpoint:
        raise ValueError("Scripted does not use a checkpoint")
    return ""


# ---- Controller construction -----------------------------------------------------------------

def create_controller(environment, args):
    """Create Scripted from resolved core parameters and return its runtime description."""
    from autonomous.controllers.scripted_controller import ScriptedFlightController
    from autonomous.environment.definitions import ScriptedControllerConfig
    from autonomous.environment.parameter_settings import build_scripted_config

    config = getattr(args, "resolved_run_config", None)
    if config:
        parameters = ScriptedControllerConfig(**config["scripted"])
    else:
        parameters = ScriptedControllerConfig()
    parameters = build_scripted_config(environment.mission_cfg, parameters, getattr(args, "experiment_plan", None))
    controller = ScriptedFlightController(environment.mission_cfg, parameters)
    metadata = {"view_planner": "fibonacci_sphere_nbv", "attitude_controller": "target_center_minimum_roll"}
    return controller, metadata
