# Autonomous inspection core

Group 3 owns the shared state contract, flight mathematics, task rules, NBV,
task state, policies, evaluation and its Simple test scene here.

- `environment/definitions.py`: state/configuration and the 18-D / 6-D contract.
- `environment/flight_math.py`: geometry, camera transforms and actuator formulas.
- `environment/task_rules.py`: phase, coverage eligibility, safety, reward and termination.
- `environment/nbv_planner.py`: goal scoring, locking and reselection.
- `environment/inspection_environment.py`: one task-state owner and the shared run function.
- `controllers/`: Scripted and saved PPO inference; no placeholder BC implementation.
- `evaluation/`: recording, metrics and gate checks.
- `scenes/`: the Group 3 Simple USD scene.

The core imports no `interface`, Isaac, USD, Dashboard or seat module.
Physics integration and render I/O belong to `../interface/isaac/`.
The engine bridge supplies actual kinematics and applies computed wrenches.
Changing capture settings does not select another observation/decision pipeline.
The runtime remains truth-only; a validated image-to-state model is future work.

See the [package structure and runtime overview](../README.md),
[usage](../HOW_TO_USE.md), and [validation](../../outputs/interface_cleanup_2026-09-14/RESULTS.md).
