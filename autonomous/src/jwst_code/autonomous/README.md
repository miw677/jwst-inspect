# Autonomous Runtime

`run_autonomous.py` is the main entry. It starts the repository-owned Isaac
environment, runs the controller, and sends each flight to evaluation.

- `mission/`: simulator-independent data contract and mission rules.
- `simulator/isaac_scene_loader.py`: mount simple or Group 1 into Isaac Lab's
  existing environment root and return one normalized scene contract.
- `simulator/isaac_environment.py`: PhysX lifecycle, state, mission evaluation,
  force/torque application, reset, and telemetry.
- `simulator/isaac_visualization.py`: display-only trajectory and camera ray.
- `controllers/`: scripted control and PPO checkpoint inference; training and BC are separate future work. PPO ignores explicit NBV/pointing hints.
- `evaluation/`: full telemetry, compact 25-column episode metrics, and gate.

The only launch path is `python -m autonomous.run_autonomous`, normally called
by one of the two scripts under `sbatch/`.

The default `--scene-source simple` uses the repository scene. The same
`isaac_scene_loader.py` path lets `--scene-source group1` mount the published scene,
retains its static collision/material/lighting/semantic layers, adds the same
Group 3 Inspector, and updates the shared mission configuration from the
authored Group 1 safety-zone radii.

The main command keeps scene, observation, and controller choices separate.
Today the runnable combinations use `--observation-source truth` and
`--controller scripted`; Group 2 RT/PT observations remain reserved until a
compatible target-relative state model and checkpoint are published.
